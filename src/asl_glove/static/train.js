"use strict";

const dashboard = window.GloveDashboard;
const { objectValue, percent, phaseLabel, requestJson, sourceSummary, text, workflowSummary } = dashboard;

const elements = {
  connectionMarker: document.querySelector("#train-connection-marker"),
  connectionStatus: document.querySelector("#train-connection-status"),
  sourceMode: document.querySelector("#train-source-mode"),
  demoWarning: document.querySelector("#train-demo-warning"),
  createSession: document.querySelector("#create-session-button"),
  sessionId: document.querySelector("#session-id"),
  sessionReadiness: document.querySelector("#session-readiness"),
  label: document.querySelector("#gesture-label"),
  record: document.querySelector("#record-gesture-button"),
  capturePhase: document.querySelector("#capture-phase"),
  captureCountdown: document.querySelector("#capture-countdown"),
  captureProgress: document.querySelector("#capture-progress"),
  captureSamples: document.querySelector("#capture-sample-count"),
  countA: document.querySelector("#count-a"),
  countB: document.querySelector("#count-b"),
  countC: document.querySelector("#count-c"),
  datasetClean: document.querySelector("#dataset-clean-state"),
  datasetReadiness: document.querySelector("#dataset-readiness"),
  sensorReadiness: document.querySelector("#sensor-readiness"),
  trainModel: document.querySelector("#train-model-button"),
  modelStatus: document.querySelector("#model-status"),
  modelAccuracy: document.querySelector("#model-accuracy"),
  modelMacroF1: document.querySelector("#model-macro-f1"),
  modelId: document.querySelector("#model-id"),
  lastOperation: document.querySelector("#last-operation"),
  operationError: document.querySelector("#operation-error"),
  linkStatus: document.querySelector("#train-link-status"),
};

let latestState = {};
let currentSessionId = null;
let requestPending = false;

function setError(message = "") {
  elements.operationError.hidden = !message;
  text(elements.operationError, message, "");
}

function setRequestPending(pending, message = null) {
  requestPending = pending;
  if (message) text(elements.lastOperation, message);
  render(latestState);
}

function countsFrom(state) {
  const dataset = objectValue(state.dataset);
  const counts = objectValue(dataset.counts);
  return {
    A: Math.max(0, Number(counts.A) || 0),
    B: Math.max(0, Number(counts.B) || 0),
    C: Math.max(0, Number(counts.C) || 0),
  };
}

function datasetSummary(state) {
  const dataset = objectValue(state.dataset);
  const counts = countsFrom(state);
  const issues = Array.isArray(dataset.issues) ? dataset.issues : [];
  const reported = Object.keys(dataset).length > 0;
  const cleanValue = dataset.clean ?? dataset.is_clean;
  const clean = reported && (typeof cleanValue === "boolean" ? cleanValue : issues.length === 0);
  return {
    clean,
    counts,
    issueCount: Number(dataset.issue_count) || issues.length,
    ready: clean && [counts.A, counts.B, counts.C].every((count) => count >= 5),
    total: counts.A + counts.B + counts.C,
  };
}

function modelSummary(state) {
  const model = objectValue(state.model);
  const manifest = objectValue(model.manifest);
  const metrics = objectValue(model.metrics || manifest.metrics);
  const status = String(model.status || "missing");
  const ready = ["ready", "model_ready", "active", "trained"].includes(status.toLowerCase());
  return {
    ready,
    status,
    message: model.message || (ready ? "Model ready" : "No model trained"),
    id: model.model_id || manifest.model_id || null,
    accuracy: metrics.accuracy,
    macroF1: metrics.macro_f1,
  };
}

function renderConnection(state) {
  const source = sourceSummary(state);
  elements.connectionMarker.dataset.state = source.live ? "live" : state.source?.connected ? "attention" : "offline";
  text(elements.connectionStatus, source.status);
  text(elements.sourceMode, source.mode);
  elements.demoWarning.hidden = !source.simulated;
  text(elements.sensorReadiness, source.live ? "Ready" : "Waiting");
  return source;
}

function renderCapture(state, workflow) {
  const total = workflow.totalSamples;
  const samples = Math.min(total, workflow.sampleCount);
  text(elements.capturePhase, phaseLabel(workflow.phase));
  text(elements.captureCountdown, dashboard.countdownLabel(workflow));
  elements.captureProgress.max = total;
  elements.captureProgress.value = samples;
  elements.captureProgress.textContent = `${samples} of ${total} samples`;
  text(elements.captureSamples, `${samples} / ${total} samples`);

  const sessionFromState = workflow.session_id || objectValue(state.collection).session_id;
  if (sessionFromState) currentSessionId = sessionFromState;
  text(elements.sessionId, currentSessionId, "No session");
  text(elements.sessionReadiness, currentSessionId ? "Ready" : "Required");
}

function renderDataset(state) {
  const dataset = datasetSummary(state);
  text(elements.countA, dataset.counts.A);
  text(elements.countB, dataset.counts.B);
  text(elements.countC, dataset.counts.C);
  text(elements.datasetReadiness, `${Math.min(dataset.total, 15)} / 15`);
  if (!Object.keys(objectValue(state.dataset)).length) {
    text(elements.datasetClean, "Waiting for dataset status");
  } else if (!dataset.clean) {
    text(elements.datasetClean, `${dataset.issueCount || "Dataset"} issue${dataset.issueCount === 1 ? "" : "s"} need attention`);
  } else if (dataset.ready) {
    text(elements.datasetClean, "Clean · ready to train");
  } else {
    text(elements.datasetClean, "Clean · more recordings needed");
  }
  return dataset;
}

function renderModel(state) {
  const model = modelSummary(state);
  text(elements.modelStatus, model.message);
  text(elements.modelAccuracy, percent(model.accuracy));
  text(elements.modelMacroF1, percent(model.macroF1));
  text(elements.modelId, model.id);
}

function renderOperation(workflow) {
  if (workflow.operationId) {
    const kind = workflow.kind ? String(workflow.kind).replaceAll("_", " ") : "operation";
    text(elements.lastOperation, `${phaseLabel(workflow.phase)} · ${kind} · ${workflow.operationId}`);
  }
  if (workflow.status === "error" || workflow.error_code) {
    setError(workflow.message || "The operation stopped. Check the glove connection and try again.");
  } else if (["running", "success"].includes(workflow.status)) {
    setError();
  }
}

function render(state) {
  latestState = objectValue(state);
  const source = renderConnection(latestState);
  const workflow = workflowSummary(latestState);
  renderCapture(latestState, workflow);
  const dataset = renderDataset(latestState);
  renderModel(latestState);
  renderOperation(workflow);

  const busy = workflow.active || requestPending;
  elements.createSession.disabled = busy;
  elements.label.disabled = busy;
  elements.record.disabled = busy || !source.live || !currentSessionId;
  elements.trainModel.disabled = busy || !dataset.ready;
}

async function createSession() {
  setError();
  setRequestPending(true, "Creating a fresh recording session…");
  try {
    const result = await requestJson("/api/sessions", { method: "POST" });
    currentSessionId = result.session_id || objectValue(result.session).session_id || null;
    if (!currentSessionId) throw new Error("The R4 created a session without returning its ID.");
    text(elements.lastOperation, `Session ${currentSessionId} is ready`);
  } catch (error) {
    setError(error.message || "The session could not be created. Try again.");
    text(elements.lastOperation, "Session creation stopped");
  } finally {
    setRequestPending(false);
  }
}

async function recordGesture() {
  if (!currentSessionId) return;
  setError();
  setRequestPending(true, `Starting ${elements.label.value} recording…`);
  try {
    const result = await requestJson("/api/captures/training", {
      method: "POST",
      body: { session_id: currentSessionId, label: elements.label.value },
    });
    text(elements.lastOperation, `Recording accepted · ${result.operation_id || "operation queued"}`);
  } catch (error) {
    setError(error.message || "The recording could not start. Check the sensor connection and try again.");
    text(elements.lastOperation, "Recording stopped");
  } finally {
    setRequestPending(false);
  }
}

async function trainModel() {
  setError();
  setRequestPending(true, "Starting model training…");
  try {
    const result = await requestJson("/api/model/train", { method: "POST" });
    text(elements.lastOperation, `Training accepted · ${result.operation_id || "operation queued"}`);
  } catch (error) {
    setError(error.message || "Model training could not start. Check the dataset and try again.");
    text(elements.lastOperation, "Model training stopped");
  } finally {
    setRequestPending(false);
  }
}

elements.createSession.addEventListener("click", createSession);
elements.record.addEventListener("click", recordGesture);
elements.trainModel.addEventListener("click", trainModel);

dashboard.subscribe(render, ({ link, message }) => {
  text(elements.linkStatus, message);
  document.body.dataset.dashboardLink = link;
});
render({});
dashboard.connect();
