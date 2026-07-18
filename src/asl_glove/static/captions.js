"use strict";

// Leave margin above sequential 10-second connect and session-readiness waits,
// as well as the backend's 14-second stop cleanup bound.
const REQUEST_TIMEOUT_MS = 24000;
const WS_CONFIRM_TIMEOUT_MS = 4000;
const RECONNECT_INITIAL_MS = 400;
const RECONNECT_MAX_MS = 5000;

const elements = {
  control: document.querySelector("#caption-listening-control"),
  status: document.querySelector("#caption-status"),
  availability: document.querySelector("#caption-availability"),
  finalized: document.querySelector("#caption-finalized"),
  partial: document.querySelector("#caption-partial"),
  offMessage: document.querySelector("#caption-off-message"),
  apiError: document.querySelector("#caption-api-error"),
  displayError: document.querySelector("#caption-display-error"),
  noError: document.querySelector(".caption-no-error"),
  linkMarker: document.querySelector("#caption-link-marker"),
  linkStatus: document.querySelector("#caption-link-status"),
  linkDetail: document.querySelector("#caption-link-detail"),
};

const CAPTION_STATUSES = new Set([
  "not_listening",
  "starting",
  "listening",
  "stopping",
  "error",
]);

let latestCaptions = normalizeCaptions({});
let renderedCaptions = null;
let renderedFinalized = [];
let socket = null;
let socketConnected = false;
let hasServerState = false;
let linkLost = false;
let reconnectTimer = null;
let reconnectDelay = RECONNECT_INITIAL_MS;
let requestInFlight = false;
let requestController = null;
let requestTimeoutTimer = null;
let confirmationTimer = null;
let pendingDesiredState = null;
let requestError = "";
let shuttingDown = false;

function objectValue(value) {
  return value && typeof value === "object" && !Array.isArray(value) ? value : {};
}

function optionalText(value) {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function normalizeCaptions(value) {
  const captions = objectValue(value);
  const status = CAPTION_STATUSES.has(captions.status) ? captions.status : "not_listening";
  return {
    available: captions.available === true,
    enabled: captions.enabled === true,
    status,
    message: optionalText(captions.message) || "Caption state unavailable",
    partial: optionalText(captions.partial) || "",
    finalized: Array.isArray(captions.finalized)
      ? captions.finalized.map(optionalText).filter((text) => text !== null)
      : [],
    lastError: optionalText(captions.last_error),
    displayError: optionalText(captions.display_error),
  };
}

function captionPayloadIsValid(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const optionalStringIsValid = (text) => text === null || typeof text === "string";
  return typeof value.available === "boolean"
    && typeof value.enabled === "boolean"
    && CAPTION_STATUSES.has(value.status)
    && typeof value.message === "string"
    && typeof value.partial === "string"
    && Array.isArray(value.finalized)
    && value.finalized.every((text) => typeof text === "string")
    && optionalStringIsValid(value.last_error)
    && optionalStringIsValid(value.display_error);
}

function arraysEqual(first, second) {
  return first.length === second.length
    && first.every((value, index) => value === second[index]);
}

function captionStatesEqual(first, second) {
  return first !== null
    && first.available === second.available
    && first.enabled === second.enabled
    && first.status === second.status
    && first.message === second.message
    && first.partial === second.partial
    && arraysEqual(first.finalized, second.finalized)
    && first.lastError === second.lastError
    && first.displayError === second.displayError;
}

function setTextIfChanged(element, value) {
  const text = value === null || value === undefined ? "" : String(value);
  if (element.textContent !== text) element.textContent = text;
}

function setAttributeIfChanged(element, name, value) {
  const text = String(value);
  if (element.getAttribute(name) !== text) element.setAttribute(name, text);
}

function setError(element, message) {
  setTextIfChanged(element, message || "");
  const hidden = !message;
  if (element.hidden !== hidden) element.hidden = hidden;
}

function setLinkState(state, status, detail) {
  if (elements.linkMarker.dataset.state !== state) elements.linkMarker.dataset.state = state;
  setTextIfChanged(elements.linkStatus, status);
  setTextIfChanged(elements.linkDetail, detail);
}

function statusLabel(status) {
  const labels = {
    not_listening: "NOT LISTENING",
    starting: "STARTING MICROPHONE",
    listening: "LISTENING",
    stopping: "STOPPING",
    error: "LISTENING ERROR",
  };
  return labels[status] || "NOT LISTENING";
}

function clearFinalized() {
  if (renderedFinalized.length === 0 && elements.finalized.children.length === 0) return;
  elements.finalized.replaceChildren();
  renderedFinalized = [];
}

function syncFinalized(finalized) {
  if (arraysEqual(renderedFinalized, finalized)) return;

  let sharedPrefix = 0;
  while (
    sharedPrefix < renderedFinalized.length
    && sharedPrefix < finalized.length
    && renderedFinalized[sharedPrefix] === finalized[sharedPrefix]
  ) {
    sharedPrefix += 1;
  }
  while (elements.finalized.children.length > sharedPrefix) {
    elements.finalized.removeChild(elements.finalized.lastElementChild);
  }
  for (let index = sharedPrefix; index < finalized.length; index += 1) {
    const line = document.createElement("p");
    line.className = "caption-line";
    line.textContent = finalized[index];
    elements.finalized.append(line);
  }
  renderedFinalized = [...finalized];
}

function showMirrorMessage(message) {
  setTextIfChanged(elements.offMessage, message);
  if (elements.offMessage.hidden) elements.offMessage.hidden = false;
}

function hideMirrorMessage() {
  if (!elements.offMessage.hidden) elements.offMessage.hidden = true;
}

function clearTranscript(message) {
  clearFinalized();
  setTextIfChanged(elements.partial, "");
  showMirrorMessage(message);
}

function renderTranscript(captions) {
  if (captions.status === "not_listening") {
    clearTranscript("NOT LISTENING");
    return;
  }
  if (captions.status === "starting") {
    clearTranscript("STARTING...");
    return;
  }
  if (captions.status === "stopping") {
    clearTranscript("STOPPING...");
    return;
  }
  if (captions.status === "error") {
    clearTranscript("ERROR");
    return;
  }

  syncFinalized(captions.finalized);
  setTextIfChanged(elements.partial, captions.partial);
  const hasTranscript = captions.finalized.length > 0 || Boolean(captions.partial);
  if (hasTranscript) {
    hideMirrorMessage();
  } else {
    showMirrorMessage("WAITING FOR SPEECH");
  }
}

function renderErrors(captions) {
  const stateError = captions.lastError
    || (captions.status === "error" ? captions.message : "");
  setError(elements.apiError, requestError || stateError);
  setError(
    elements.displayError,
    captions.displayError ? `LCD: ${captions.displayError}` : "",
  );
  const hideNoError = Boolean(requestError || stateError || captions.displayError);
  if (elements.noError.hidden !== hideNoError) elements.noError.hidden = hideNoError;
}

function setControlDisabled(disabled) {
  if (elements.control.disabled !== disabled) elements.control.disabled = disabled;
}

function renderControl() {
  if (linkLost) {
    setTextIfChanged(elements.status, "R4 LINK LOST");
    setTextIfChanged(elements.control, "Waiting for R4");
    setAttributeIfChanged(elements.control, "aria-pressed", "mixed");
    setControlDisabled(true);
    setTextIfChanged(
      elements.availability,
      "Dashboard link lost. Controls will return when the R4 reconnects.",
    );
    return;
  }

  const status = latestCaptions.status;
  const transient = status === "starting" || status === "stopping";
  const canRequestOn = latestCaptions.available || latestCaptions.enabled;
  const awaitingServerState = pendingDesiredState !== null;

  setTextIfChanged(elements.status, statusLabel(status));
  setAttributeIfChanged(elements.control, "aria-pressed", latestCaptions.enabled);
  if (status === "starting") {
    setTextIfChanged(elements.control, "Starting microphone");
  } else if (status === "stopping") {
    setTextIfChanged(elements.control, "Stopping microphone");
  } else if (status === "error") {
    setTextIfChanged(elements.control, "Clear error");
  } else {
    setTextIfChanged(
      elements.control,
      latestCaptions.enabled ? "Stop listening" : "Start listening",
    );
  }
  setControlDisabled(Boolean(
    requestInFlight
      || awaitingServerState
      || !socketConnected
      || !hasServerState
      || transient
      || !canRequestOn,
  ));

  if (!socketConnected || !hasServerState) {
    setTextIfChanged(
      elements.availability,
      "Waiting for caption service state from the R4.",
    );
  } else if (!latestCaptions.available) {
    setTextIfChanged(
      elements.availability,
      "Caption listening is unavailable on this R4.",
    );
  } else if (awaitingServerState) {
    setTextIfChanged(
      elements.availability,
      "Waiting for the R4 to confirm the requested state.",
    );
  } else {
    setTextIfChanged(
      elements.availability,
      "The R4 microphone feeds the same words to this page and the LCD.",
    );
  }
}

function clearConfirmationTimer() {
  if (confirmationTimer === null) return;
  window.clearTimeout(confirmationTimer);
  confirmationTimer = null;
}

function renderCaptionState(captions) {
  const normalized = normalizeCaptions(captions);
  latestCaptions = normalized;

  const terminalStateConfirmed = pendingDesiredState === true
    ? normalized.enabled && normalized.status === "listening"
    : pendingDesiredState === false
      && !normalized.enabled
      && normalized.status === "not_listening";
  if (terminalStateConfirmed) {
    pendingDesiredState = null;
    clearConfirmationTimer();
  }
  if (captionStatesEqual(renderedCaptions, normalized)) {
    renderControl();
    return;
  }

  renderedCaptions = normalized;
  renderTranscript(normalized);
  renderErrors(normalized);
  renderControl();
}

function responseErrorMessage(payload, status) {
  const body = objectValue(payload);
  const detail = body.detail;
  if (typeof detail === "string" && detail.trim()) return detail.trim();
  if (detail && typeof detail === "object") {
    const message = optionalText(detail.message);
    if (message) return message;
  }
  return `The R4 caption service returned HTTP ${status}.`;
}

function clearRequestTimeout() {
  if (requestTimeoutTimer === null) return;
  window.clearTimeout(requestTimeoutTimer);
  requestTimeoutTimer = null;
}

function renderDisconnectedMirror() {
  renderedCaptions = null;
  clearTranscript("R4 LINK LOST");
}

function markSocketDisconnected() {
  socketConnected = false;
  hasServerState = false;
  linkLost = true;
  pendingDesiredState = null;
  clearConfirmationTimer();
  renderDisconnectedMirror();
  setLinkState("offline", "R4 dashboard link lost", "WEBSOCKET / RECONNECTING");
  renderErrors(latestCaptions);
  renderControl();
}

function scheduleReconnect() {
  if (shuttingDown || reconnectTimer !== null) return;
  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, reconnectDelay);
  reconnectDelay = Math.min(Math.round(reconnectDelay * 1.8), RECONNECT_MAX_MS);
}

function forceSocketReconnect(message) {
  requestError = message;
  pendingDesiredState = null;
  clearConfirmationTimer();

  const activeSocket = socket;
  socket = null;
  markSocketDisconnected();
  if (activeSocket !== null) activeSocket.close();
  scheduleReconnect();
}

function startConfirmationTimer() {
  clearConfirmationTimer();
  confirmationTimer = window.setTimeout(() => {
    confirmationTimer = null;
    if (shuttingDown || pendingDesiredState === null) return;
    forceSocketReconnect(
      "The R4 did not confirm the caption state. Reconnecting for a fresh status.",
    );
  }, WS_CONFIRM_TIMEOUT_MS);
}

async function requestListening(enabled) {
  if (requestInFlight) return;
  requestInFlight = true;
  pendingDesiredState = enabled;
  requestError = "";
  renderErrors(latestCaptions);
  renderControl();

  const controller = new AbortController();
  requestController = controller;
  let requestTimedOut = false;
  let receivedResponse = false;
  requestTimeoutTimer = window.setTimeout(() => {
    requestTimedOut = true;
    controller.abort();
  }, REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch("/api/captions/listening", {
      method: "PUT",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ enabled }),
      signal: controller.signal,
    });
    receivedResponse = true;
    if (!response.ok) {
      let payload = {};
      try {
        payload = await response.json();
      } catch (_error) {
        payload = {};
      }
      throw new Error(responseErrorMessage(payload, response.status));
    }
    if (pendingDesiredState !== null) startConfirmationTimer();
  } catch (error) {
    pendingDesiredState = null;
    clearConfirmationTimer();
    if (shuttingDown) return;
    if (requestTimedOut) {
      forceSocketReconnect(
        "The caption request timed out. Reconnecting for a fresh R4 status.",
      );
    } else if (!receivedResponse) {
      forceSocketReconnect(
        "The caption request lost its connection. Reconnecting for a fresh R4 status.",
      );
    } else {
      requestError = error instanceof Error
        ? error.message
        : "Unable to reach the R4 caption service.";
      renderErrors(latestCaptions);
    }
  } finally {
    clearRequestTimeout();
    if (requestController === controller) requestController = null;
    requestInFlight = false;
    renderControl();
  }
}

function connect() {
  if (
    socket !== null
    && (socket.readyState === WebSocket.CONNECTING || socket.readyState === WebSocket.OPEN)
  ) {
    return;
  }
  pendingDesiredState = null;
  clearConfirmationTimer();
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const activeSocket = new WebSocket(`${protocol}//${window.location.host}/ws`);
  socket = activeSocket;
  hasServerState = false;
  renderControl();

  activeSocket.addEventListener("open", () => {
    if (socket !== activeSocket) return;
    socketConnected = true;
    reconnectDelay = RECONNECT_INITIAL_MS;
    setLinkState("live", "R4 dashboard linked", "WEBSOCKET / WAITING FOR STATE");
    renderControl();
  });
  activeSocket.addEventListener("message", (event) => {
    if (socket !== activeSocket) return;
    try {
      const state = objectValue(JSON.parse(event.data));
      if (!captionPayloadIsValid(state.captions)) {
        throw new Error("Missing or malformed captions state");
      }
      const restoredAfterLoss = linkLost;
      hasServerState = true;
      socketConnected = true;
      linkLost = false;
      if (restoredAfterLoss) requestError = "";
      setLinkState("live", "R4 dashboard linked", "WEBSOCKET / LIVE");
      renderCaptionState(state.captions);
    } catch (_error) {
      hasServerState = false;
      setLinkState("attention", "Unreadable R4 update", "WEBSOCKET / INVALID STATE");
      renderControl();
    }
  });
  activeSocket.addEventListener("close", () => {
    if (socket !== activeSocket) return;
    socket = null;
    if (requestController !== null) {
      clearRequestTimeout();
      requestController.abort();
    }
    markSocketDisconnected();
    scheduleReconnect();
  });
  activeSocket.addEventListener("error", () => activeSocket.close());
}

elements.control.addEventListener("click", () => {
  if (elements.control.disabled) return;
  const enabled = latestCaptions.status === "error" ? false : !latestCaptions.enabled;
  void requestListening(enabled);
});

window.addEventListener("beforeunload", () => {
  shuttingDown = true;
  if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
  clearRequestTimeout();
  clearConfirmationTimer();
  pendingDesiredState = null;
  if (requestController !== null) requestController.abort();
  const activeSocket = socket;
  socket = null;
  if (activeSocket !== null) activeSocket.close();
});

connect();
