"use strict";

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

let latestCaptions = {
  available: false,
  enabled: false,
  status: "not_listening",
  message: "Not listening",
  partial: "",
  finalized: [],
  lastError: null,
  displayError: null,
};
let socket = null;
let socketConnected = false;
let hasServerState = false;
let reconnectTimer = null;
let reconnectDelay = 400;
let requestInFlight = false;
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

function setError(element, message) {
  element.textContent = message || "";
  element.hidden = !message;
}

function setLinkState(state, status, detail) {
  elements.linkMarker.dataset.state = state;
  elements.linkStatus.textContent = status;
  elements.linkDetail.textContent = detail;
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

function renderTranscript(captions) {
  elements.finalized.replaceChildren();
  if (captions.status === "not_listening") {
    elements.partial.textContent = "";
    elements.offMessage.textContent = "NOT LISTENING";
    elements.offMessage.hidden = false;
    return;
  }

  captions.finalized.forEach((text) => {
    const line = document.createElement("p");
    line.className = "caption-line";
    line.textContent = text;
    elements.finalized.append(line);
  });
  elements.partial.textContent = captions.partial;
  const hasTranscript = captions.finalized.length > 0 || Boolean(captions.partial);
  elements.offMessage.textContent = hasTranscript ? "" : "WAITING FOR SPEECH";
  elements.offMessage.hidden = hasTranscript;
}

function renderErrors(captions) {
  setError(elements.apiError, requestError || captions.lastError);
  setError(
    elements.displayError,
    captions.displayError ? `LCD: ${captions.displayError}` : "",
  );
  elements.noError.hidden = Boolean(
    requestError || captions.lastError || captions.displayError,
  );
}

function renderControl() {
  const status = latestCaptions.status;
  const transient = status === "starting" || status === "stopping";
  const canRequestOn = latestCaptions.available || latestCaptions.enabled;
  const awaitingServerState = pendingDesiredState !== null;

  elements.status.textContent = statusLabel(status);
  elements.control.setAttribute("aria-pressed", String(latestCaptions.enabled));
  if (status === "starting") {
    elements.control.textContent = "Starting microphone";
  } else if (status === "stopping") {
    elements.control.textContent = "Stopping microphone";
  } else {
    elements.control.textContent = latestCaptions.enabled
      ? "Stop listening"
      : "Start listening";
  }
  elements.control.disabled = Boolean(
    requestInFlight
      || awaitingServerState
      || !socketConnected
      || !hasServerState
      || transient
      || !canRequestOn,
  );

  if (!hasServerState) {
    elements.availability.textContent = "Waiting for caption service state from the R4.";
  } else if (!socketConnected) {
    elements.availability.textContent =
      "Dashboard link lost. Controls will return when the R4 reconnects.";
  } else if (!latestCaptions.available) {
    elements.availability.textContent = "Caption listening is unavailable on this R4.";
  } else if (awaitingServerState) {
    elements.availability.textContent = "Waiting for the R4 to confirm the requested state.";
  } else {
    elements.availability.textContent =
      "The R4 microphone feeds the same words to this page and the LCD.";
  }
}

function renderCaptionState(captions) {
  latestCaptions = normalizeCaptions(captions);
  if (
    pendingDesiredState !== null
    && latestCaptions.enabled === pendingDesiredState
  ) {
    pendingDesiredState = null;
  }
  renderTranscript(latestCaptions);
  renderErrors(latestCaptions);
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

async function requestListening(enabled) {
  requestInFlight = true;
  pendingDesiredState = enabled;
  requestError = "";
  renderErrors(latestCaptions);
  renderControl();

  try {
    const response = await fetch("/api/captions/listening", {
      method: "PUT",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ enabled }),
    });
    if (!response.ok) {
      let payload = {};
      try {
        payload = await response.json();
      } catch (_error) {
        payload = {};
      }
      throw new Error(responseErrorMessage(payload, response.status));
    }
  } catch (error) {
    pendingDesiredState = null;
    requestError = error instanceof Error
      ? error.message
      : "Unable to reach the R4 caption service.";
    renderErrors(latestCaptions);
  } finally {
    requestInFlight = false;
    renderControl();
  }
}

function scheduleReconnect() {
  if (shuttingDown || reconnectTimer !== null) return;
  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, reconnectDelay);
  reconnectDelay = Math.min(Math.round(reconnectDelay * 1.8), 5000);
}

function connect() {
  if (
    socket !== null
    && (socket.readyState === WebSocket.CONNECTING || socket.readyState === WebSocket.OPEN)
  ) {
    return;
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const activeSocket = new WebSocket(`${protocol}//${window.location.host}/ws`);
  socket = activeSocket;
  hasServerState = false;
  renderControl();

  activeSocket.addEventListener("open", () => {
    if (socket !== activeSocket) return;
    socketConnected = true;
    reconnectDelay = 400;
    setLinkState("live", "R4 dashboard linked", "WEBSOCKET / WAITING FOR STATE");
    renderControl();
  });
  activeSocket.addEventListener("message", (event) => {
    if (socket !== activeSocket) return;
    try {
      const state = objectValue(JSON.parse(event.data));
      hasServerState = true;
      setLinkState("live", "R4 dashboard linked", "WEBSOCKET / LIVE");
      renderCaptionState(state.captions);
    } catch (_error) {
      setLinkState("attention", "Unreadable R4 update", "WEBSOCKET / INVALID STATE");
    }
  });
  activeSocket.addEventListener("close", () => {
    if (socket !== activeSocket) return;
    socket = null;
    socketConnected = false;
    hasServerState = false;
    pendingDesiredState = null;
    setLinkState("offline", "R4 dashboard link lost", "WEBSOCKET / RECONNECTING");
    renderControl();
    scheduleReconnect();
  });
  activeSocket.addEventListener("error", () => activeSocket.close());
}

elements.control.addEventListener("click", () => {
  if (elements.control.disabled) return;
  const enabled = !latestCaptions.enabled;
  void requestListening(enabled);
});

window.addEventListener("beforeunload", () => {
  shuttingDown = true;
  if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
  if (socket !== null) socket.close();
});

connect();
