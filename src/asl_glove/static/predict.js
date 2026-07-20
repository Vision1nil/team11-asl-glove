"use strict";

const dashboard = window.GloveDashboard;
const {
  UNIFIED_LABELS,
  captureReadiness,
  objectValue,
  percent,
  phaseLabel,
  requestJson,
  sourceSummary,
  text,
  workflowSummary,
} = dashboard;

const elements = {
  connectionMarker: document.querySelector("#predict-connection-marker"),
  connectionStatus: document.querySelector("#predict-connection-status"),
  sourceMode: document.querySelector("#predict-source-mode"),
  demoWarning: document.querySelector("#predict-demo-warning"),
  readiness: document.querySelector("#prediction-readiness"),
  modelStatus: document.querySelector("#prediction-model-status"),
  modelDetail: document.querySelector("#prediction-model-detail"),
  button: document.querySelector("#predict-button"),
  phase: document.querySelector("#prediction-phase"),
  countdown: document.querySelector("#prediction-countdown"),
  progress: document.querySelector("#prediction-progress"),
  samples: document.querySelector("#prediction-sample-count"),
  result: document.querySelector("#prediction-result"),
  confidence: document.querySelector("#prediction-confidence"),
  probabilityA: document.querySelector("#probability-a"),
  probabilityB: document.querySelector("#probability-b"),
  probabilityC: document.querySelector("#probability-c"),
  probabilityMilk: document.querySelector("#probability-milk"),
  probabilityNeutral: document.querySelector("#probability-neutral"),
  probabilityOther: document.querySelector("#probability-other"),
  error: document.querySelector("#prediction-error"),
  linkStatus: document.querySelector("#predict-link-status"),
  modelSelector: document.querySelector("#prediction-model-selector"),
  useModel: document.querySelector("#prediction-use-model-button"),
  refreshModels: document.querySelector("#prediction-refresh-models-button"),
  modelManagementMessage: document.querySelector("#prediction-model-management-message"),
};

let latestState = {};
let requestPending = false;
let savedModels = [];

const probabilityElements = {
  A: elements.probabilityA,
  B: elements.probabilityB,
  C: elements.probabilityC,
  MILK: elements.probabilityMilk,
  NEUTRAL: elements.probabilityNeutral,
  OTHER: elements.probabilityOther,
};

function setError(message = "") {
  elements.error.hidden = !message;
  text(elements.error, message, "");
}

function modelSummary(state) {
  const model = objectValue(state.model);
  const status = String(model.status || "missing");
  const ready = ["ready", "model_ready", "active", "trained"].includes(status.toLowerCase());
  return {
    ready,
    message: model.message || (ready ? "Model ready" : "No model trained"),
    id: model.model_id || objectValue(model.manifest).model_id || null,
  };
}

function probabilityMap(prediction) {
  const direct = objectValue(prediction.probability_map || prediction.probabilities);
  if (Object.keys(direct).length) return direct;
  if (Array.isArray(prediction.probabilities)) {
    return Object.fromEntries(
      prediction.probabilities.filter((entry) => Array.isArray(entry) && entry.length === 2),
    );
  }
  return {};
}

function clearPrediction() {
  text(elements.result, null);
  delete elements.result.dataset.result;
  text(elements.confidence, null);
  UNIFIED_LABELS.forEach((label) => {
    text(probabilityElements[label], null);
  });
}

function renderPrediction(state, workflow, ready) {
  clearPrediction();
  if (!ready || workflow.active) {
    return;
  }
  const prediction = objectValue(state.prediction);
  const resultPayload = objectValue(workflow.result);
  const result = prediction.label || prediction.result || prediction.confirmed || resultPayload.label || resultPayload.result;
  const confidence = prediction.confidence ?? prediction.score ?? resultPayload.confidence;
  const probabilities = probabilityMap(Object.keys(prediction).length ? prediction : resultPayload);

  if (result) {
    const normalized = String(result).toUpperCase();
    text(elements.result, normalized);
    elements.result.dataset.result = normalized;
  }
  text(elements.confidence, percent(confidence));
  UNIFIED_LABELS.forEach((label) => {
    text(probabilityElements[label], percent(probabilities[label]));
  });
}

function render(state) {
  latestState = objectValue(state);
  const readiness = captureReadiness(latestState);
  const source = sourceSummary(latestState);
  const workflow = workflowSummary(latestState);
  const model = modelSummary(latestState);

  elements.connectionMarker.dataset.state = readiness.ready
    ? "live"
    : latestState.source?.connected
      ? "attention"
      : "offline";
  text(elements.connectionStatus, source.status);
  text(elements.sourceMode, source.mode);
  elements.demoWarning.hidden = !source.simulated;

  text(elements.modelStatus, model.message);
  text(
    elements.modelDetail,
    model.id ? `Model ${model.id}` : "Train all six labels before predicting.",
  );
  text(
    elements.phase,
    readiness.ready ? phaseLabel(workflow.phase) : "Unavailable",
  );
  text(
    elements.countdown,
    readiness.ready ? dashboard.countdownLabel(workflow) : null,
  );

  const samples = readiness.ready
    ? Math.min(workflow.totalSamples, workflow.sampleCount)
    : 0;
  elements.progress.max = workflow.totalSamples;
  elements.progress.value = samples;
  elements.progress.textContent = `${samples} of ${workflow.totalSamples} samples`;
  text(elements.samples, `${samples} / ${workflow.totalSamples} samples`);
  renderPrediction(latestState, workflow, readiness.ready && model.ready);

  const busy = workflow.active || requestPending;
  elements.button.disabled = busy || !readiness.ready || !model.ready;
  const selected = savedModels.find((item) => item.model_id === elements.modelSelector.value);
  elements.modelSelector.disabled = busy || savedModels.length === 0;
  elements.useModel.disabled =
    busy ||
    !readiness.ready ||
    !selected ||
    selected.active ||
    !selected.activation_allowed;
  elements.refreshModels.disabled = busy;
  if (!readiness.workflowAvailable) text(elements.readiness, "Unified workflow unavailable");
  else if (!readiness.sourceReady) text(elements.readiness, "Connect the real ESP32 sensor stream");
  else if (!readiness.schemaReady) text(elements.readiness, "Schema v2 firmware required");
  else if (busy) text(elements.readiness, phaseLabel(workflow.phase));
  else if (!model.ready) text(elements.readiness, "Train a model before predicting");
  else text(elements.readiness, "Ready to reset and perform a gesture");

  if (workflow.status === "error" || workflow.error_code) {
    setError(workflow.message || "Prediction stopped. Check the glove connection and try again.");
  } else if (["running", "success"].includes(workflow.status)) {
    setError();
  }
}

function renderModelOptions(activeModelId = null) {
  const previous = activeModelId || elements.modelSelector.value;
  elements.modelSelector.replaceChildren(
    ...savedModels.map((model) => {
      const option = document.createElement("option");
      option.value = model.model_id;
      option.textContent = `${model.display_name || model.model_id} · ${model.model_id}${model.active ? " · ACTIVE" : ""}`;
      return option;
    }),
  );
  if (savedModels.some((model) => model.model_id === previous)) {
    elements.modelSelector.value = previous;
  }
  text(
    elements.modelManagementMessage,
    savedModels.length ? `${savedModels.length} saved models available` : "No saved models",
  );
  render(latestState);
}

async function loadSavedModels() {
  try {
    const catalog = await requestJson("/api/models");
    savedModels = Array.isArray(catalog.models) ? catalog.models : [];
    renderModelOptions(catalog.active_model_id);
  } catch (error) {
    text(
      elements.modelManagementMessage,
      error.message || "Saved models could not be loaded",
    );
  }
}

async function activateSelectedModel() {
  if (!captureReadiness(latestState).ready) return;
  const selected = savedModels.find(
    (model) => model.model_id === elements.modelSelector.value,
  );
  if (!selected) return;
  requestPending = true;
  render(latestState);
  try {
    await requestJson("/api/models/active", {
      method: "PUT",
      body: { model_id: selected.model_id },
    });
    await loadSavedModels();
    text(
      elements.modelManagementMessage,
      `${selected.display_name || selected.model_id} is active`,
    );
  } catch (error) {
    setError(error.message || "The saved model could not be activated.");
  } finally {
    requestPending = false;
    render(latestState);
  }
}

async function predictGesture() {
  if (
    !captureReadiness(latestState).ready ||
    !modelSummary(latestState).ready
  ) {
    return;
  }
  setError();
  requestPending = true;
  render(latestState);
  try {
    await requestJson("/api/captures/prediction", { method: "POST" });
  } catch (error) {
    setError(error.message || "Prediction could not start. Check the sensor and model status, then try again.");
  } finally {
    requestPending = false;
    render(latestState);
  }
}

elements.button.addEventListener("click", predictGesture);
elements.modelSelector.addEventListener("change", () => render(latestState));
elements.useModel.addEventListener("click", activateSelectedModel);
elements.refreshModels.addEventListener("click", loadSavedModels);
dashboard.subscribe(render, ({ link, message }) => {
  text(elements.linkStatus, message);
  document.body.dataset.dashboardLink = link;
  if (link !== "connected") render({});
});
render({});
dashboard.connect();
loadSavedModels();
