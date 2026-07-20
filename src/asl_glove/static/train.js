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
  countMilk: document.querySelector("#count-milk"),
  countNeutral: document.querySelector("#count-neutral"),
  countOther: document.querySelector("#count-other"),
  datasetClean: document.querySelector("#dataset-clean-state"),
  datasetReadiness: document.querySelector("#dataset-readiness"),
  sensorReadiness: document.querySelector("#sensor-readiness"),
  trainModel: document.querySelector("#train-model-button"),
  modelName: document.querySelector("#model-name-input"),
  modelStatus: document.querySelector("#model-status"),
  modelAccuracy: document.querySelector("#model-accuracy"),
  modelMacroF1: document.querySelector("#model-macro-f1"),
  modelId: document.querySelector("#model-id"),
  lastOperation: document.querySelector("#last-operation"),
  operationError: document.querySelector("#operation-error"),
  linkStatus: document.querySelector("#train-link-status"),
  datasetSelector: document.querySelector("#dataset-selector"),
  activeDatasetName: document.querySelector("#active-dataset-name"),
  activeDatasetRevision: document.querySelector("#active-dataset-revision"),
  newDatasetName: document.querySelector("#new-dataset-name"),
  createDataset: document.querySelector("#create-dataset-button"),
  useDataset: document.querySelector("#use-dataset-button"),
  deleteDataset: document.querySelector("#delete-dataset-button"),
  modelSelector: document.querySelector("#model-selector"),
  activeModelName: document.querySelector("#active-model-name"),
  useModel: document.querySelector("#use-model-button"),
  renameModelInput: document.querySelector("#rename-model-input"),
  renameModel: document.querySelector("#rename-model-button"),
  deleteModel: document.querySelector("#delete-model-button"),
  savedModelsList: document.querySelector("#saved-models-list"),
  managementMessage: document.querySelector("#management-message"),
  confirmation: document.querySelector("#delete-confirmation"),
  confirmationTitle: document.querySelector("#delete-confirmation-title"),
  confirmationCopy: document.querySelector("#delete-confirmation-copy"),
  confirmationLabel: document.querySelector("#delete-confirmation-label"),
  confirmationInput: document.querySelector("#delete-confirmation-input"),
  confirmDelete: document.querySelector("#confirm-delete-button"),
  cancelDelete: document.querySelector("#cancel-delete-button"),
};

let latestState = {};
let currentSessionId = null;
let requestPending = false;
let datasets = [];
let models = [];
let pendingDeletion = null;
let lastWorkflowStatus = null;

const countElements = {
  A: elements.countA,
  B: elements.countB,
  C: elements.countC,
  MILK: elements.countMilk,
  NEUTRAL: elements.countNeutral,
  OTHER: elements.countOther,
};

function setError(message = "") {
  elements.operationError.hidden = !message;
  text(elements.operationError, message, "");
}

function setRequestPending(pending, message = null) {
  requestPending = pending;
  if (message) text(elements.lastOperation, message);
  render(latestState);
}

function artifactMutationsReady() {
  return captureReadiness(latestState).ready;
}

function countsFrom(state) {
  const dataset = objectValue(state.dataset);
  const counts = objectValue(dataset.counts);
  return Object.fromEntries(
    UNIFIED_LABELS.map((label) => [
      label,
      Math.max(0, Number(counts[label]) || 0),
    ]),
  );
}

function datasetSummary(state) {
  const dataset = objectValue(state.dataset);
  const counts = countsFrom(state);
  const issues = Array.isArray(dataset.issues) ? dataset.issues : [];
  const reported = Object.keys(dataset).length > 0;
  const cleanValue = dataset.clean ?? dataset.is_clean;
  const clean = reported && (typeof cleanValue === "boolean" ? cleanValue : issues.length === 0);
  const minimumPerClass = Math.max(
    1,
    Number(dataset.minimum_per_class) || 5,
  );
  return {
    active: Boolean(dataset.dataset_id),
    clean,
    counts,
    issueCount: Number(dataset.issue_count) || issues.length,
    minimumPerClass,
    ready:
      clean &&
      UNIFIED_LABELS.every((label) => counts[label] >= minimumPerClass),
    total: UNIFIED_LABELS.reduce((sum, label) => sum + counts[label], 0),
    target: UNIFIED_LABELS.length * minimumPerClass,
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

function renderConnection(state, readiness) {
  const source = sourceSummary(state);
  elements.connectionMarker.dataset.state = readiness.ready
    ? "live"
    : state.source?.connected
      ? "attention"
      : "offline";
  text(elements.connectionStatus, source.status);
  text(elements.sourceMode, source.mode);
  elements.demoWarning.hidden = !source.simulated;
  if (readiness.ready) text(elements.sensorReadiness, "Ready");
  else if (!readiness.workflowAvailable) text(elements.sensorReadiness, "Workflow unavailable");
  else if (!readiness.sourceReady) text(elements.sensorReadiness, "Waiting for real sensor");
  else if (!readiness.schemaReady) text(elements.sensorReadiness, "Schema v2 required");
  else text(elements.sensorReadiness, "Waiting");
}

function renderCapture(state, workflow, readiness) {
  const total = workflow.totalSamples;
  const samples = readiness.ready ? Math.min(total, workflow.sampleCount) : 0;
  text(
    elements.capturePhase,
    readiness.ready ? phaseLabel(workflow.phase) : "Unavailable",
  );
  text(
    elements.captureCountdown,
    readiness.ready ? dashboard.countdownLabel(workflow) : null,
  );
  elements.captureProgress.max = total;
  elements.captureProgress.value = samples;
  elements.captureProgress.textContent = `${samples} of ${total} samples`;
  text(elements.captureSamples, `${samples} / ${total} samples`);

  if (!readiness.ready) {
    currentSessionId = null;
  } else {
    const sessionFromState =
      workflow.session_id || objectValue(state.collection).session_id;
    currentSessionId = sessionFromState || null;
  }
  text(
    elements.sessionId,
    readiness.ready ? currentSessionId : null,
    "No session",
  );
  text(
    elements.sessionReadiness,
    readiness.ready && currentSessionId ? "Ready" : "Required",
  );
}

function renderDataset(state) {
  const dataset = datasetSummary(state);
  UNIFIED_LABELS.forEach((label) => {
    text(countElements[label], dataset.counts[label]);
  });
  text(
    elements.datasetReadiness,
    `${Math.min(dataset.total, dataset.target)} / ${dataset.target}`,
  );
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
  const readiness = captureReadiness(latestState);
  renderConnection(latestState, readiness);
  const workflow = workflowSummary(latestState);
  renderCapture(latestState, workflow, readiness);
  const dataset = renderDataset(latestState);
  renderModel(latestState);
  renderOperation(workflow);

  const busy = workflow.active || requestPending;
  elements.createSession.disabled = busy || !readiness.ready || !dataset.active;
  elements.label.disabled = busy || !readiness.ready;
  elements.record.disabled =
    busy || !readiness.ready || !dataset.active || !currentSessionId;
  elements.trainModel.disabled =
    busy || !readiness.ready || !dataset.active || !dataset.ready;
  renderManagement(busy);

  if (lastWorkflowStatus === "running" && workflow.status === "success") {
    loadManagement();
  }
  lastWorkflowStatus = workflow.status;
}

function selectedDataset() {
  return datasets.find((item) => item.dataset_id === elements.datasetSelector.value) || null;
}

function selectedModel() {
  return models.find((item) => item.model_id === elements.modelSelector.value) || null;
}

function replaceOptions(select, items, valueKey, labelFor, preferredValue) {
  const previous = preferredValue || select.value;
  select.replaceChildren(
    ...items.map((item) => {
      const option = document.createElement("option");
      option.value = item[valueKey];
      option.textContent = labelFor(item);
      return option;
    }),
  );
  if (items.some((item) => item[valueKey] === previous)) select.value = previous;
}

function renderManagement(busy = requestPending) {
  const activeDataset = datasets.find((item) => item.active) || null;
  const activeModel = models.find((item) => item.active) || null;
  const dataset = selectedDataset();
  const model = selectedModel();
  const mutationsBlocked = busy || !artifactMutationsReady();

  text(elements.activeDatasetName, activeDataset?.display_name, "No active dataset");
  text(elements.activeDatasetRevision, activeDataset?.revision_id, "—");
  text(elements.activeModelName, activeModel?.display_name, "No active model");
  elements.datasetSelector.disabled = busy || datasets.length === 0;
  elements.modelSelector.disabled = busy || models.length === 0;
  elements.createDataset.disabled =
    mutationsBlocked || !elements.newDatasetName.value.trim();
  elements.useDataset.disabled = mutationsBlocked || !dataset || dataset.active;
  elements.deleteDataset.disabled = mutationsBlocked || !dataset;
  elements.useModel.disabled =
    mutationsBlocked || !model || model.active || !model.activation_allowed;
  elements.renameModel.disabled =
    mutationsBlocked ||
    !model ||
    !elements.renameModelInput.value.trim() ||
    elements.renameModelInput.value.trim() === model.display_name;
  elements.deleteModel.disabled = mutationsBlocked || !model;
  elements.confirmDelete.disabled =
    mutationsBlocked ||
    !pendingDeletion ||
    elements.confirmationInput.value !== pendingDeletion.expected;
  text(
    elements.savedModelsList,
    model
      ? `${model.display_name || model.model_id} · ${model.model_id} · ${model.status} · ${model.dataset_id || "unknown dataset"} · ${model.counts ? Object.values(model.counts).reduce((sum, value) => sum + value, 0) : "?"} recordings`
      : "No saved models found.",
  );
}

async function loadManagement() {
  try {
    const [datasetCatalog, modelCatalog] = await Promise.all([
      requestJson("/api/datasets"),
      requestJson("/api/models"),
    ]);
    datasets = Array.isArray(datasetCatalog.datasets) ? datasetCatalog.datasets : [];
    models = Array.isArray(modelCatalog.models) ? modelCatalog.models : [];
    replaceOptions(
      elements.datasetSelector,
      datasets,
      "dataset_id",
      (item) => `${item.display_name} · ${item.total} recordings${item.active ? " · ACTIVE" : ""}`,
      datasetCatalog.active_dataset_id,
    );
    replaceOptions(
      elements.modelSelector,
      models,
      "model_id",
      (item) => `${item.display_name || item.model_id} · ${item.model_id}${item.active ? " · ACTIVE" : ""}`,
      modelCatalog.active_model_id,
    );
    const selected = selectedModel();
    elements.renameModelInput.value = selected?.display_name || selected?.model_id || "";
    text(elements.managementMessage, `${datasets.length} datasets · ${models.length} saved models`);
    renderManagement();
  } catch (error) {
    text(elements.managementMessage, error.message || "Management catalogs could not load");
  }
}

async function createDataset() {
  if (!artifactMutationsReady()) return;
  const displayName = elements.newDatasetName.value.trim();
  if (!displayName) return;
  setRequestPending(true, "Creating and activating a fresh dataset…");
  try {
    await requestJson("/api/datasets", {
      method: "POST",
      body: { display_name: displayName },
    });
    currentSessionId = null;
    elements.newDatasetName.value = "";
    await loadManagement();
    text(elements.managementMessage, "Fresh dataset is active. Create a new session.");
  } catch (error) {
    setError(error.message || "The dataset could not be created.");
  } finally {
    setRequestPending(false);
  }
}

async function useDataset() {
  if (!artifactMutationsReady()) return;
  const dataset = selectedDataset();
  if (!dataset) return;
  setRequestPending(true, `Activating ${dataset.display_name}…`);
  try {
    await requestJson("/api/datasets/active", {
      method: "PUT",
      body: { dataset_id: dataset.dataset_id },
    });
    currentSessionId = null;
    await loadManagement();
    text(elements.managementMessage, "Dataset activated. Create a new session.");
  } catch (error) {
    setError(error.message || "The dataset could not be activated.");
  } finally {
    setRequestPending(false);
  }
}

async function useModel() {
  if (!artifactMutationsReady()) return;
  const model = selectedModel();
  if (!model) return;
  setRequestPending(true, `Validating and activating ${model.model_id}…`);
  try {
    await requestJson("/api/models/active", {
      method: "PUT",
      body: { model_id: model.model_id },
    });
    await loadManagement();
    text(elements.managementMessage, "Saved model is active for prediction.");
  } catch (error) {
    setError(error.message || "The saved model could not be activated.");
  } finally {
    setRequestPending(false);
  }
}

async function renameModel() {
  if (!artifactMutationsReady()) return;
  const model = selectedModel();
  const displayName = elements.renameModelInput.value.trim();
  if (!model || !displayName) return;
  setRequestPending(true, `Saving the name “${displayName}”…`);
  try {
    await requestJson(`/api/models/${encodeURIComponent(model.model_id)}/name`, {
      method: "PUT",
      body: { display_name: displayName },
    });
    await loadManagement();
    text(elements.managementMessage, `Model renamed to “${displayName}”.`);
  } catch (error) {
    setError(error.message || "The model name could not be saved.");
  } finally {
    setRequestPending(false);
  }
}

function openDeletion(kind) {
  if (!artifactMutationsReady()) return;
  const item = kind === "dataset" ? selectedDataset() : selectedModel();
  if (!item) return;
  const expected = kind === "dataset" ? item.display_name : item.model_id;
  pendingDeletion = { kind, id: item[`${kind}_id`], expected };
  text(elements.confirmationTitle, `Delete ${kind} permanently`);
  text(
    elements.confirmationCopy,
    kind === "dataset"
      ? `This removes every recording owned by “${item.display_name}” and its dependent models.`
      : `This removes saved model ${item.model_id}.`,
  );
  text(elements.confirmationLabel, `Type “${expected}” to continue`);
  elements.confirmationInput.value = "";
  elements.confirmDelete.disabled = true;
  elements.confirmation.hidden = false;
  elements.confirmationInput.focus();
}

function closeDeletion() {
  pendingDeletion = null;
  elements.confirmation.hidden = true;
  elements.confirmationInput.value = "";
}

async function confirmDeletion() {
  if (
    !artifactMutationsReady() ||
    !pendingDeletion ||
    elements.confirmationInput.value !== pendingDeletion.expected
  ) {
    return;
  }
  const { kind, id, expected } = pendingDeletion;
  setRequestPending(true, `Deleting ${kind}…`);
  try {
    await requestJson(`/api/${kind}s/${encodeURIComponent(id)}`, {
      method: "DELETE",
      body:
        kind === "dataset"
          ? { confirmation_display_name: expected }
          : { confirmation_model_id: expected },
    });
    closeDeletion();
    currentSessionId = kind === "dataset" ? null : currentSessionId;
    await loadManagement();
    text(elements.managementMessage, `${kind === "dataset" ? "Dataset" : "Model"} deleted.`);
  } catch (error) {
    setError(error.message || `The ${kind} could not be deleted.`);
  } finally {
    setRequestPending(false);
  }
}

async function createSession() {
  const dataset = datasetSummary(latestState);
  if (!captureReadiness(latestState).ready || !dataset.active) return;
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
  const dataset = datasetSummary(latestState);
  if (
    !currentSessionId ||
    !captureReadiness(latestState).ready ||
    !dataset.active
  ) {
    return;
  }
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
  if (
    !captureReadiness(latestState).ready ||
    !datasetSummary(latestState).active ||
    !datasetSummary(latestState).ready
  ) {
    return;
  }
  setError();
  setRequestPending(true, "Starting model training…");
  try {
    const displayName = elements.modelName.value.trim();
    const result = await requestJson("/api/model/train", {
      method: "POST",
      body: { display_name: displayName || null },
    });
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
elements.newDatasetName.addEventListener("input", () => renderManagement());
elements.datasetSelector.addEventListener("change", () => renderManagement());
elements.modelSelector.addEventListener("change", () => {
  const model = selectedModel();
  elements.renameModelInput.value = model?.display_name || model?.model_id || "";
  renderManagement();
});
elements.renameModelInput.addEventListener("input", () => renderManagement());
elements.createDataset.addEventListener("click", createDataset);
elements.useDataset.addEventListener("click", useDataset);
elements.useModel.addEventListener("click", useModel);
elements.renameModel.addEventListener("click", renameModel);
elements.deleteDataset.addEventListener("click", () => openDeletion("dataset"));
elements.deleteModel.addEventListener("click", () => openDeletion("model"));
elements.cancelDelete.addEventListener("click", closeDeletion);
elements.confirmationInput.addEventListener("input", () => {
  elements.confirmDelete.disabled =
    !artifactMutationsReady() ||
    !pendingDeletion ||
    elements.confirmationInput.value !== pendingDeletion.expected;
});
elements.confirmDelete.addEventListener("click", confirmDeletion);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !elements.confirmation.hidden) closeDeletion();
});

dashboard.subscribe(render, ({ link, message }) => {
  text(elements.linkStatus, message);
  document.body.dataset.dashboardLink = link;
  if (link !== "connected") {
    currentSessionId = null;
    render({});
  }
});
render({});
dashboard.connect();
loadManagement();
