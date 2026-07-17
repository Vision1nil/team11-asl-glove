import asyncio
from dataclasses import FrozenInstanceError

import pytest

from asl_glove.packet_feed import (
    PacketFeed,
    PacketFeedClosed,
    PacketFeedOverrun,
)
from asl_glove.protocol import UINT32_MAX, SensorPacket


def packet(sequence: int, *, boot_id: int = 7) -> SensorPacket:
    return SensorPacket(
        schema_version=1,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=sequence * 20,
        flex=(100, 200, 300, 400, 500),
    )


def test_capacity_must_be_positive() -> None:
    with pytest.raises(ValueError, match="capacity must be positive"):
        PacketFeed(capacity=0)


@pytest.mark.anyio
async def test_publish_creates_immutable_envelopes_and_advances_cursor() -> None:
    feed = PacketFeed()

    first = await feed.publish(packet(10), received_at=1.0)
    second = await feed.publish(packet(11), received_at=1.1)

    assert first is not None and first.cursor == 1
    assert first.key == (7, 10)
    assert first.received_at == 1.0
    assert second is not None and second.cursor == 2
    with pytest.raises(FrozenInstanceError):
        first.cursor = 99  # type: ignore[misc]


@pytest.mark.anyio
async def test_mark_is_zero_before_data_and_latest_cursor_after_data() -> None:
    feed = PacketFeed()

    assert await feed.mark() == 0
    await feed.publish(packet(1), received_at=1.0)
    await feed.publish(packet(2), received_at=1.1)

    assert await feed.mark() == 2


@pytest.mark.anyio
async def test_wait_returns_earliest_packet_at_or_after_deadline() -> None:
    feed = PacketFeed()
    await feed.publish(packet(1), received_at=1.00)
    expected = await feed.publish(packet(2), received_at=1.10)
    await feed.publish(packet(3), received_at=1.20)

    result = await feed.wait_next(after_cursor=0, not_before=1.05)

    assert result == expected


@pytest.mark.anyio
async def test_wait_blocks_until_a_packet_reaches_the_deadline() -> None:
    feed = PacketFeed()
    await feed.publish(packet(1), received_at=1.0)
    waiter = asyncio.create_task(feed.wait_next(after_cursor=0, not_before=2.0))
    await asyncio.sleep(0)

    assert waiter.done() is False
    await feed.publish(packet(2), received_at=1.9)
    await asyncio.sleep(0)
    assert waiter.done() is False

    expected = await feed.publish(packet(3), received_at=2.0)
    assert await asyncio.wait_for(waiter, timeout=0.2) == expected


@pytest.mark.anyio
async def test_duplicate_packet_key_does_not_advance_cursor() -> None:
    feed = PacketFeed()
    first = await feed.publish(packet(1), received_at=1.0)

    duplicate = await feed.publish(packet(1), received_at=1.1)

    assert duplicate is None
    assert await feed.mark() == first.cursor == 1  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_duplicate_packet_stays_rejected_after_buffer_eviction() -> None:
    feed = PacketFeed(capacity=2)
    await feed.publish(packet(1), received_at=1.0)
    await feed.publish(packet(2), received_at=2.0)
    await feed.publish(packet(3), received_at=3.0)
    cursor_before_duplicate = await feed.mark()

    duplicate = await feed.publish(packet(1), received_at=4.0)

    assert duplicate is None
    assert await feed.mark() == cursor_before_duplicate


@pytest.mark.anyio
async def test_same_boot_backward_packet_is_rejected_without_advancing_cursor() -> None:
    feed = PacketFeed()
    await feed.publish(packet(10), received_at=1.0)
    cursor_before_backward_packet = await feed.mark()

    backward = await feed.publish(packet(9), received_at=2.0)

    assert backward is None
    assert await feed.mark() == cursor_before_backward_packet


@pytest.mark.anyio
async def test_uint32_sequence_rollover_is_accepted_as_forward_progress() -> None:
    feed = PacketFeed()
    before_rollover = await feed.publish(packet(UINT32_MAX), received_at=1.0)

    after_rollover = await feed.publish(packet(0), received_at=2.0)

    assert before_rollover is not None and before_rollover.cursor == 1
    assert after_rollover is not None and after_rollover.cursor == 2


@pytest.mark.anyio
async def test_boot_id_change_is_accepted_so_consumers_can_detect_restart() -> None:
    feed = PacketFeed()
    await feed.publish(packet(10, boot_id=7), received_at=1.0)

    restarted = await feed.publish(packet(0, boot_id=8), received_at=2.0)

    assert restarted is not None
    assert restarted.key == (8, 0)
    assert restarted.cursor == 2


@pytest.mark.anyio
async def test_retained_exact_key_is_rejected_even_after_intervening_boot_change() -> None:
    feed = PacketFeed()
    await feed.publish(packet(1, boot_id=7), received_at=1.0)
    await feed.publish(packet(0, boot_id=8), received_at=2.0)
    cursor_before_duplicate = await feed.mark()

    duplicate = await feed.publish(packet(1, boot_id=7), received_at=3.0)

    assert duplicate is None
    assert await feed.mark() == cursor_before_duplicate


@pytest.mark.anyio
async def test_consumers_keep_independent_cursors() -> None:
    feed = PacketFeed()
    first = await feed.publish(packet(1), received_at=1.0)
    second = await feed.publish(packet(2), received_at=2.0)

    assert await feed.wait_next(after_cursor=0, not_before=0.0) == first
    assert await feed.wait_next(after_cursor=0, not_before=0.0) == first
    assert await feed.wait_next(after_cursor=first.cursor, not_before=0.0) == second  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_overrun_is_reported_when_an_eligible_packet_was_dropped() -> None:
    feed = PacketFeed(capacity=2)
    await feed.publish(packet(1), received_at=1.0)
    await feed.publish(packet(2), received_at=2.0)
    await feed.publish(packet(3), received_at=3.0)

    with pytest.raises(PacketFeedOverrun, match="cursor"):
        await feed.wait_next(after_cursor=0, not_before=0.5)


@pytest.mark.anyio
async def test_old_dropped_packets_do_not_cause_a_false_overrun() -> None:
    feed = PacketFeed(capacity=2)
    await feed.publish(packet(1), received_at=1.0)
    second = await feed.publish(packet(2), received_at=2.0)
    await feed.publish(packet(3), received_at=3.0)

    assert await feed.wait_next(after_cursor=0, not_before=1.5) == second
    assert await feed.wait_next(after_cursor=1, not_before=0.0) == second


@pytest.mark.anyio
async def test_publish_rejects_nonfinite_or_decreasing_receive_times() -> None:
    feed = PacketFeed()

    with pytest.raises(ValueError, match="finite"):
        await feed.publish(packet(1), received_at=float("nan"))
    await feed.publish(packet(1), received_at=2.0)
    with pytest.raises(ValueError, match="nondecreasing"):
        await feed.publish(packet(2), received_at=1.0)


@pytest.mark.anyio
async def test_wait_rejects_nonfinite_deadline() -> None:
    feed = PacketFeed()

    with pytest.raises(ValueError, match="finite"):
        await feed.wait_next(after_cursor=0, not_before=float("inf"))


@pytest.mark.anyio
async def test_close_wakes_waiters_and_is_idempotent() -> None:
    feed = PacketFeed()
    await feed.publish(packet(1), received_at=1.0)
    waiter = asyncio.create_task(feed.wait_next(after_cursor=1, not_before=0.0))
    await asyncio.sleep(0)

    await feed.close()
    await feed.close()

    with pytest.raises(PacketFeedClosed, match="closed"):
        await waiter
    with pytest.raises(PacketFeedClosed, match="closed"):
        await feed.wait_next(after_cursor=0, not_before=0.0)
    with pytest.raises(PacketFeedClosed, match="closed"):
        await feed.wait_next(after_cursor=0, not_before=float("nan"))
    with pytest.raises(PacketFeedClosed, match="closed"):
        await feed.publish(packet(2), received_at=2.0)
    with pytest.raises(PacketFeedClosed, match="closed"):
        await feed.mark()
