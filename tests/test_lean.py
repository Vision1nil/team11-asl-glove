import asl_glove.capture as capture
import asl_glove.dataset as dataset
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES


def test_capture_and_dataset_share_one_lean_contract() -> None:
    assert ALLOWED_LABELS == ("A", "B", "C")
    assert REQUIRED_SAMPLES == 30
    assert capture.ALLOWED_LABELS is ALLOWED_LABELS
    assert dataset.ALLOWED_LABELS is ALLOWED_LABELS
    assert capture.REQUIRED_SAMPLES is REQUIRED_SAMPLES
    assert dataset.REQUIRED_SAMPLES is REQUIRED_SAMPLES
    assert dataset.LEAN_RECORDING_SAMPLE_COUNT is REQUIRED_SAMPLES
