"use strict";

const dashboard = window.GloveDashboard;
const { objectValue, percent, phaseLabel, requestJson, sourceSummary, text, workflowSummary } = dashboard;

const elements = {
  connectionMarker: document.querySelector("#motion-connection-marker"),
  connectionStatus: document.querySelector("#motion-connection-status"),
  sourceMode: document.querySelector("#motion-source-mode"),
  availability: document.querySelector("#motion-availability"),
  sessionButton: document.querySelector("#motion-session-button"),
  sessionId: document.querySelector("#motion-session-id"),
  label: document.querySelector("#motion-label"),
  recordButton: document.querySelector("#motion-record-button"),
  trainButton: document.querySelector("#motion-train-button"),
  predictButton: document.querySelector("#motion-predict-button"),
  phase: document.querySelector("#motion-phase"),
  countdown: document.querySelector("#motion-countdown"),
  progress: document.querySelector("#motion-progress"),
  sampleCount: document.querySelector("#motion-sample-count"),
  result: document.querySelector("#motion-result"),
  confidence: document.querySelector("#motion-confidence"),
  modelStatus: document.querySelector("#motion-model-status"),
  milkCount: document.querySelector("#motion-count-milk"),
  neutralCount: document.querySelector("#motion-count-neutral"),
  otherCount: document.querySelector("#motion-count-other"),
  error: document.querySelector("#motion-error"),
  linkStatus: document.querySelector("#motion-link-status"),
};

let latestState = {};
let currentSessionId = null;
let requestPending = false;

function setError(message = "") {
  elements.error.hidden = !message;
  text(elements.error, message, "");
}

function motionState(state) {
  return objectValue(state.motion);
}

function render(state) {
  latestState = objectValue(state);
  const source = sourceSummary(latestState);
  const motion = motionState(latestState);
  const workflow = workflowSummary({
    workflow: objectValue(motion.workflow),
    collection: { session_id: motion.session_id },
  });
  const dataset = objectValue(motion.dataset);
  const counts = objectValue(dataset.counts);
  const model = objectValue(motion.model);
  const prediction = objectValue(motion.prediction);
  const packet = objectValue(latestState.packet);
  const configured = motion.available === true && !source.simulated;
  const schemaV2Live = source.live && packet.schema_version === 2;
  const available = configured && schemaV2Live;
  const busy = workflow.active || requestPending;
  const total = workflow.totalSamples;
  const samples = Math.min(total, workflow.sampleCount);

  elements.connectionMarker.dataset.state = source.live ? "live" : latestState.source?.connected ? "attention" : "offline";
  text(elements.connectionStatus, source.status);
  text(elements.sourceMode, source.mode);
  let availabilityMessage = "Motion requires explicit real serial configuration";
  if (configured && !source.live) {
    availabilityMessage = "Waiting for a fresh real sensor packet";
  } else if (configured && !schemaV2Live) {
    availabilityMessage = "Load the schema-v2 IMU firmware before motion capture";
  } else if (available) {
    availabilityMessage = "Real schema-v2 motion path enabled";
  }
  text(elements.availability, availabilityMessage);

  currentSessionId =
    typeof motion.session_id === "string" && motion.session_id
      ? motion.session_id
      : null;
  text(elements.sessionId, currentSessionId, "No session");
  text(elements.phase, phaseLabel(workflow.phase));
  text(elements.countdown, dashboard.countdownLabel(workflow));
  elements.progress.max = total;
  elements.progress.value = samples;
  elements.progress.textContent = `${samples} of ${total} samples`;
  text(elements.sampleCount, `${samples} / ${total} samples`);

  text(elements.milkCount, Number(counts.MILK) || 0);
  text(elements.neutralCount, Number(counts.NEUTRAL) || 0);
  text(elements.otherCount, Number(counts.OTHER) || 0);
  text(elements.modelStatus, model.message, "Not trained");
  text(elements.result, prediction.label);
  text(elements.confidence, percent(prediction.confidence));

  if (workflow.status === "error" || workflow.error_code) {
    setError(workflow.message || "The wrist-motion operation stopped.");
  } else if (["running", "success"].includes(workflow.status)) {
    setError();
  }

  elements.sessionButton.disabled = busy || !available;
  elements.label.disabled = busy;
  elements.recordButton.disabled = busy || !available || !source.live || !currentSessionId;
  elements.trainButton.disabled = busy || dataset.ready_for_training !== true;
  elements.predictButton.disabled = busy || !available || !source.live || model.status !== "ready";
}

async function runRequest(message, action) {
  requestPending = true;
  setError();
  text(elements.linkStatus, message);
  render(latestState);
  try {
    return await action();
  } catch (error) {
    setError(error.message || "The R4 could not start this wrist-motion operation.");
    return null;
  } finally {
    requestPending = false;
    render(latestState);
  }
}

elements.sessionButton.addEventListener("click", async () => {
  const payload = await runRequest("Creating wrist-motion session…", () =>
    requestJson("/api/motion/sessions", { method: "POST" }),
  );
  if (payload?.session_id) {
    currentSessionId = payload.session_id;
    text(elements.sessionId, currentSessionId);
  }
});

elements.recordButton.addEventListener("click", async () => {
  if (!currentSessionId) return;
  await runRequest("Starting reset-bound training capture…", () =>
    requestJson("/api/motion/captures/training", {
      method: "POST",
      body: { session_id: currentSessionId, label: elements.label.value },
    }),
  );
});

elements.trainButton.addEventListener("click", async () => {
  await runRequest("Starting wrist-motion model training…", () =>
    requestJson("/api/motion/model/train", { method: "POST" }),
  );
});

elements.predictButton.addEventListener("click", async () => {
  await runRequest("Starting reset-bound wrist-motion prediction…", () =>
    requestJson("/api/motion/captures/prediction", { method: "POST" }),
  );
});

dashboard.subscribe(render, ({ message }) => text(elements.linkStatus, message));
dashboard.connect();
