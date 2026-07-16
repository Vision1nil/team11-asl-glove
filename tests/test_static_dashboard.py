import re

from asl_glove.web import DEFAULT_STATIC_ROOT

STATIC_ROOT = DEFAULT_STATIC_ROOT


def read_asset(name: str) -> str:
    return (STATIC_ROOT / name).read_text(encoding="utf-8")


def test_dashboard_contains_required_operational_regions_and_fingers() -> None:
    html = read_asset("index.html")

    for element_id in (
        "connection-status",
        "source-mode",
        "packet-rate",
        "trace-canvas",
        "calibration-panel",
        "collection-panel",
        "prediction-panel",
        "confirmed-output",
        "demo-warning",
    ):
        assert f'id="{element_id}"' in html

    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        assert f'id="finger-{finger}"' in html

    assert "Not connected" in html
    assert "Generated demo data" in html


def test_dashboard_is_offline_first_and_has_no_gradients_or_react() -> None:
    combined = "\n".join(read_asset(name) for name in ("index.html", "styles.css", "app.js"))

    assert re.search(r"https?://", combined, flags=re.IGNORECASE) is None
    assert "@import" not in combined
    assert "linear-gradient" not in combined
    assert "radial-gradient" not in combined
    assert "React" not in combined


def test_dashboard_has_accessible_responsive_and_reduced_motion_rules() -> None:
    html = read_asset("index.html")
    css = read_asset("styles.css")

    assert "<main" in html
    assert "<aside" in html
    assert "aria-live" in html
    assert ":focus-visible" in css
    assert "@media (max-width:" in css
    assert "prefers-reduced-motion" in css


def test_javascript_uses_websocket_reconnect_and_five_channel_canvas() -> None:
    javascript = read_asset("app.js")

    assert "new WebSocket" in javascript
    assert "scheduleReconnect" in javascript
    assert 'const FINGERS = ["thumb", "index", "middle", "ring", "pinky"]' in javascript
    assert "requestAnimationFrame" in javascript
    assert "source.simulated" in javascript
    assert "lastPacketKey" in javascript
    assert "packetKey === lastPacketKey" in javascript
