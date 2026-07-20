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
    assert 'href="/captions"' in html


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
        "count-milk",
        "count-neutral",
        "count-other",
        "dataset-clean-state",
        "train-model-button",
        "model-status",
        "model-accuracy",
        "model-macro-f1",
        "last-operation",
        "operation-error",
    ):
        assert f'id="{element_id}"' in html

    for label in ("A", "B", "C", "MILK", "NEUTRAL", "OTHER"):
        assert f'<option value="{label}">{label}</option>' in html
    assert 'href="/train"' in html
    assert 'href="/predict"' in html
    assert 'href="/captions"' in html
    assert 'aria-live="' in html
    assert "Keep your wrist neutral while the ESP32 resets gyro bias." in html
    assert "perform the selected gesture or motion for 3 seconds" in html
    assert "steady hold" not in html.lower()
    assert "hand shape" not in html.lower()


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
        "probability-milk",
        "probability-neutral",
        "probability-other",
        "prediction-error",
    ):
        assert f'id="{element_id}"' in html

    assert "UNCERTAIN" in html
    for label in ("A", "B", "C", "MILK", "NEUTRAL", "OTHER"):
        assert f"<dt>{label}</dt>" in html
    assert 'href="/train"' in html
    assert 'href="/predict"' in html
    assert 'href="/captions"' in html
    assert 'aria-live="' in html
    assert "Keep your wrist neutral while the ESP32 resets gyro bias." in html
    assert "perform the gesture or motion you want to classify for 3 seconds" in html
    assert "steady hold" not in html.lower()
    assert "hand shape" not in html.lower()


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
    assert "/api/motion/" not in combined
    assert "CAPTURE_START" not in combined
    assert "steady hold" not in combined.lower()
    assert "hand shape" not in combined.lower()


def test_workflow_javascript_requires_real_fresh_schema_v2_and_available_workflow() -> None:
    shared = read_asset("workflow.js")
    training = read_asset("train.js")
    prediction = read_asset("predict.js")

    assert (
        'const UNIFIED_LABELS = Object.freeze(["A", "B", "C", "MILK", "NEUTRAL", "OTHER"])'
        in shared
    )
    assert "source.connected && !source.stale" in shared
    assert "!source.simulated" in shared
    assert "packet.schema_version === 2" in shared
    assert "workflow.available === true" in shared
    assert "captureReadiness" in training
    assert "captureReadiness" in prediction
    assert "render({})" in training
    assert "render({})" in prediction
    assert "publishState({})" in shared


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


def test_wrist_motion_page_is_a_values_only_schema_v2_instrument() -> None:
    html = read_asset("motion.html")
    javascript = read_asset("motion.js")

    for element_id in (
        "motion-connection-status",
        "motion-source-mode",
        "motion-gyro-x",
        "motion-gyro-y",
        "motion-gyro-z",
        "motion-angle-x",
        "motion-angle-y",
        "motion-angle-z",
        "motion-accel-x",
        "motion-accel-y",
        "motion-accel-z",
    ):
        assert f'id="{element_id}"' in html

    assert "<table" in html
    for heading in (
        "Sensor axis",
        "Angular velocity (deg/s)",
        "Relative angle (deg)",
        "Acceleration (g)",
    ):
        assert heading in html
    for removed_id in (
        "motion-session-button",
        "motion-session-id",
        "motion-label",
        "motion-record-button",
        "motion-train-button",
        "motion-predict-button",
        "motion-phase",
        "motion-countdown",
        "motion-progress",
        "motion-sample-count",
        "motion-result",
        "motion-confidence",
        "motion-model-status",
        "motion-count-milk",
        "motion-count-neutral",
        "motion-count-other",
        "motion-error",
    ):
        assert f'id="{removed_id}"' not in html

    combined = html + javascript
    assert re.search(r"https?://", combined, flags=re.IGNORECASE) is None
    assert "window.GloveDashboard" in javascript
    assert "/api/motion/" not in javascript
    assert "CAPTURE_START" not in javascript
    assert "requestJson" not in javascript


def test_caption_dashboard_has_one_explicit_accessible_control_and_live_regions() -> None:
    html = read_asset("captions.html")

    assert len(re.findall(r"<button\b", html)) == 1
    assert re.search(
        r'<button\b[^>]*id="caption-listening-control"[^>]*aria-pressed="false"',
        html,
        flags=re.DOTALL,
    )
    for element_id in (
        "caption-status",
        "caption-transcript",
        "caption-finalized",
        "caption-partial",
        "caption-api-error",
        "caption-display-error",
        "caption-availability",
        "caption-off-message",
    ):
        assert f'id="{element_id}"' in html

    assert re.search(
        r'id="caption-status"[^>]*aria-live="polite"',
        html,
        flags=re.DOTALL,
    )
    assert re.search(
        r'id="caption-transcript"[^>]*aria-live="polite"',
        html,
        flags=re.DOTALL,
    )
    assert 'href="/captions" aria-current="page"' in html
    assert "NOT LISTENING" in html


def test_every_dashboard_page_links_to_captions() -> None:
    for name in ("index.html", "train.html", "predict.html", "captions.html"):
        assert 'href="/captions"' in read_asset(name)


def test_caption_javascript_requests_exact_state_but_renders_websocket_state() -> None:
    javascript = read_asset("captions.js")

    assert 'fetch("/api/captions/listening", {' in javascript
    assert 'method: "PUT"' in javascript
    assert "body: JSON.stringify({ enabled })" in javascript
    assert "new WebSocket(`${protocol}//${window.location.host}/ws`)" in javascript
    assert "renderCaptionState(state.captions)" in javascript
    assert "renderCaptionState(await" not in javascript
    assert "renderCaptionState(payload" not in javascript
    assert 'status === "starting" || status === "stopping"' in javascript
    assert "requestInFlight" in javascript
    assert "latestCaptions.enabled" in javascript
    assert "AbortController" in javascript
    assert "const REQUEST_TIMEOUT_MS = 24000;" in javascript
    assert "const WS_CONFIRM_TIMEOUT_MS = 4000;" in javascript


def test_caption_javascript_declares_lifecycle_copy_and_explains_unavailability() -> None:
    javascript = read_asset("captions.js")

    assert "Caption listening is unavailable on this R4." in javascript
    assert "elements.control.disabled" in javascript
    assert "captions.available" in javascript
    for mirror_text in (
        "NOT LISTENING",
        "STARTING...",
        "STOPPING...",
        "ERROR",
        "WAITING FOR SPEECH",
        "R4 LINK LOST",
    ):
        assert mirror_text in javascript


def test_caption_page_is_offline_first_and_uses_no_browser_audio_or_polling() -> None:
    combined = "\n".join(
        read_asset(name)
        for name in (
            "captions.html",
            "captions.js",
            "styles.css",
        )
    )

    assert re.search(r"https?://", combined, flags=re.IGNORECASE) is None
    assert "@import" not in combined
    assert "linear-gradient" not in combined
    assert "radial-gradient" not in combined
    assert "React" not in combined
    assert "getUserMedia" not in combined
    assert "MediaRecorder" not in combined
    assert "innerHTML" not in combined
    assert "setInterval" not in combined
    assert re.search(r"\bapi[_-]?key\b", combined, flags=re.IGNORECASE) is None


def test_caption_navigation_becomes_a_two_by_two_touch_grid_on_narrow_screens() -> None:
    css = read_asset("styles.css")
    narrow_rules = css.split("@media (max-width: 480px)", maxsplit=1)[1]

    assert ".workflow-nav" in narrow_rules
    assert "grid-template-columns: repeat(2, minmax(0, 1fr))" in narrow_rules
    assert ".workflow-nav a" in narrow_rules
    assert "min-height: 3rem" in narrow_rules
    assert ".workflow-nav a:nth-child(2n)" in narrow_rules
    assert ".workflow-nav a:nth-child(n + 3)" in narrow_rules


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
