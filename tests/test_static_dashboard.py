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
    assert 'href="/train"' in html
    assert 'href="/predict"' in html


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


def test_training_dashboard_contains_the_complete_lean_workflow() -> None:
    html = read_asset("train.html")

    for element_id in (
        "workflow-nav",
        "train-connection-status",
        "train-source-mode",
        "create-session-button",
        "session-id",
        "gesture-label",
        "record-gesture-button",
        "capture-phase",
        "capture-countdown",
        "capture-progress",
        "count-a",
        "count-b",
        "count-c",
        "dataset-clean-state",
        "train-model-button",
        "model-status",
        "model-accuracy",
        "model-macro-f1",
        "last-operation",
        "operation-error",
    ):
        assert f'id="{element_id}"' in html

    assert '<option value="A">A</option>' in html
    assert '<option value="B">B</option>' in html
    assert '<option value="C">C</option>' in html
    assert 'href="/train"' in html
    assert 'href="/predict"' in html
    assert 'aria-live="' in html


def test_prediction_dashboard_contains_server_driven_result_workflow() -> None:
    html = read_asset("predict.html")

    for element_id in (
        "workflow-nav",
        "predict-connection-status",
        "predict-source-mode",
        "prediction-readiness",
        "prediction-model-status",
        "predict-button",
        "prediction-phase",
        "prediction-progress",
        "prediction-result",
        "prediction-confidence",
        "probability-a",
        "probability-b",
        "probability-c",
        "prediction-error",
    ):
        assert f'id="{element_id}"' in html

    assert "UNCERTAIN" in html
    assert 'href="/train"' in html
    assert 'href="/predict"' in html
    assert 'aria-live="' in html


def test_workflow_javascript_uses_exact_rest_endpoints_and_server_state() -> None:
    shared = read_asset("workflow.js")
    training = read_asset("train.js")
    prediction = read_asset("predict.js")

    assert "new WebSocket(`${protocol}//${window.location.host}/ws`)" in shared
    assert "scheduleReconnect" in shared
    assert "response.ok" in shared
    assert "await response.json()" in shared

    assert 'requestJson("/api/sessions"' in training
    assert 'requestJson("/api/captures/training"' in training
    assert 'requestJson("/api/model/train"' in training
    assert 'requestJson("/api/captures/prediction"' in prediction

    combined = "\n".join((shared, training, prediction))
    assert "setInterval" not in combined
    assert "500 ms" not in combined
    assert "3 second" not in combined.lower()


def test_workflow_javascript_matches_the_backend_broadcast_contract() -> None:
    shared = read_asset("workflow.js")
    training = read_asset("train.js")
    prediction = read_asset("predict.js")

    assert 'workflow.status === "running"' in shared
    assert "workflow.required_count" in shared
    assert "workflow.operation" in shared
    assert '"starting"' in shared
    assert '"classifying"' in shared
    assert "workflow.error_code" in training
    assert "workflow.message" in training
    assert "workflow.error_code" in prediction
    assert "workflow.message" in prediction


def test_training_and_prediction_pages_are_offline_accessible_and_responsive() -> None:
    names = (
        "train.html",
        "predict.html",
        "workflow.js",
        "train.js",
        "predict.js",
        "styles.css",
    )
    combined = "\n".join(read_asset(name) for name in names)
    css = read_asset("styles.css")

    assert re.search(r"https?://", combined, flags=re.IGNORECASE) is None
    assert "@import" not in combined
    assert "linear-gradient" not in combined
    assert "radial-gradient" not in combined
    assert "React" not in combined
    assert ":focus-visible" in css
    assert "@media (max-width:" in css
    assert "prefers-reduced-motion" in css


def test_training_page_exposes_real_dataset_and_saved_model_management() -> None:
    html = read_asset("train.html")
    javascript = read_asset("train.js")

    for element_id in (
        "dataset-selector",
        "active-dataset-name",
        "active-dataset-revision",
        "new-dataset-name",
        "create-dataset-button",
        "use-dataset-button",
        "delete-dataset-button",
        "saved-models-list",
        "model-selector",
        "use-model-button",
        "delete-model-button",
        "model-name-input",
        "rename-model-input",
        "rename-model-button",
        "management-message",
    ):
        assert f'id="{element_id}"' in html

    for endpoint in (
        'requestJson("/api/datasets"',
        'requestJson("/api/models"',
        'requestJson("/api/datasets/active"',
        'requestJson("/api/models/active"',
    ):
        assert endpoint in javascript
    assert 'method: "DELETE"' in javascript
    assert "window.confirm" not in javascript
    assert "confirmation_display_name" in javascript
    assert "confirmation_model_id" in javascript
    assert "requestJson(`/api/models/${encodeURIComponent(model.model_id)}/name`" in javascript
    assert "display_name" in javascript
    assert (
        '<div class="model-training-controls">\n'
        '            <label for="model-name-input">Model name (optional)</label>'
    ) in html
    assert (
        '<div class="model-training-controls">\n'
        '            <p class="field-kicker" id="session-title">'
    ) not in html


def test_prediction_page_can_explicitly_switch_saved_models() -> None:
    html = read_asset("predict.html")
    javascript = read_asset("predict.js")

    for element_id in (
        "prediction-model-selector",
        "prediction-use-model-button",
        "prediction-refresh-models-button",
        "prediction-model-management-message",
    ):
        assert f'id="{element_id}"' in html

    assert 'requestJson("/api/models"' in javascript
    assert 'requestJson("/api/models/active"' in javascript
    assert "model_id" in javascript
    assert "display_name" in javascript
