"use strict";

const FINGERS = ["thumb", "index", "middle", "ring", "pinky"];
const COLORS = ["#24578f", "#ad6d17", "#39715d", "#8b4765", "#555b63"];
const MAX_HISTORY = 180;

const elements = {
  connectionStatus: document.querySelector("#connection-status"),
  connectionMarker: document.querySelector("#connection-marker"),
  sourceMode: document.querySelector("#source-mode"),
  demoWarning: document.querySelector("#demo-warning"),
  packetRate: document.querySelector("#packet-rate"),
  sequence: document.querySelector("#packet-sequence"),
  missing: document.querySelector("#missing-packets"),
  malformed: document.querySelector("#malformed-packets"),
  restarts: document.querySelector("#restart-count"),
  bootId: document.querySelector("#boot-id"),
  calibrationStatus: document.querySelector("#calibration-status"),
  calibrationId: document.querySelector("#calibration-id"),
  collectionState: document.querySelector("#collection-state"),
  collectionLabel: document.querySelector("#collection-label"),
  collectionSession: document.querySelector("#collection-session"),
  collectionCount: document.querySelector("#collection-count"),
  confirmed: document.querySelector("#confirmed-output"),
  candidate: document.querySelector("#prediction-candidate"),
  score: document.querySelector("#prediction-score"),
  stability: document.querySelector("#prediction-stability"),
  guard: document.querySelector("#prediction-guard"),
  footer: document.querySelector("#footer-message"),
  canvas: document.querySelector("#trace-canvas"),
};

const channels = new Map(
  FINGERS.map((finger) => {
    const root = document.querySelector(`#finger-${finger}`);
    return [
      finger,
      {
        raw: root.querySelector("[data-value]"),
        normalized: root.querySelector("[data-normalized]"),
        history: [],
      },
    ];
  }),
);

let socket = null;
let reconnectTimer = null;
let reconnectDelay = 300;
let receiveTimes = [];
let lastPacketKey = null;
let lastBootId = null;

function setText(element, value, fallback = "—") {
  element.textContent = value === null || value === undefined || value === "" ? fallback : value;
}

function packetRate() {
  const now = performance.now();
  receiveTimes.push(now);
  receiveTimes = receiveTimes.filter((value) => now - value <= 2000);
  if (receiveTimes.length < 2) return null;
  const span = (receiveTimes.at(-1) - receiveTimes[0]) / 1000;
  return span > 0 ? (receiveTimes.length - 1) / span : null;
}

function updateConnection(source) {
  const live = Boolean(source.connected && !source.stale);
  const attention = Boolean(source.connected && source.stale);
  elements.connectionMarker.dataset.state = live ? "live" : attention ? "attention" : "offline";
  setText(
    elements.connectionStatus,
    live ? "Sensor stream live" : attention ? "Sensor stream stale" : "Not connected",
  );
  setText(
    elements.sourceMode,
    source.simulated ? "DEMO / GENERATED" : `${source.name.toUpperCase()} / REAL`,
  );
  elements.demoWarning.hidden = !source.simulated;
  elements.footer.textContent = source.last_error || (live ? "Receiving live sensor packets" : "Waiting for ESP32 serial data");
  if (!live) {
    receiveTimes = [];
    setText(elements.packetRate, null, "— Hz");
  }
}

function updatePacket(packet, transport) {
  setText(elements.missing, transport.missing_packets, "0");
  setText(elements.malformed, transport.malformed_packets, "0");
  setText(elements.restarts, transport.restarts, "0");
  if (!packet) return;

  const packetKey = `${packet.boot_id}:${packet.sequence}`;
  if (packetKey === lastPacketKey) return;
  if (lastBootId !== null && packet.boot_id !== lastBootId) receiveTimes = [];
  lastPacketKey = packetKey;
  lastBootId = packet.boot_id;

  const rate = packetRate();
  setText(elements.packetRate, rate === null ? null : `${rate.toFixed(1)} Hz`);
  setText(elements.sequence, packet.sequence);
  setText(elements.bootId, packet.boot_id);

  FINGERS.forEach((finger, index) => {
    const value = packet.flex[index];
    const channel = channels.get(finger);
    channel.raw.textContent = String(value);
    channel.normalized.textContent = `${(value / 4095).toFixed(3)} raw ratio`;
    channel.history.push(value / 4095);
    if (channel.history.length > MAX_HISTORY) channel.history.shift();
  });
}

function updateOperationalPanels(state) {
  const calibration = state.calibration;
  setText(elements.calibrationStatus, calibration.message || calibration.status);
  setText(elements.calibrationId, calibration.calibration_id ? `ID ${calibration.calibration_id}` : "ID —");

  const collection = state.collection;
  setText(elements.collectionState, collection.active ? "Recording" : "Idle");
  setText(elements.collectionLabel, collection.label);
  setText(elements.collectionSession, collection.session_id);
  setText(elements.collectionCount, collection.sample_count, "0");

  const prediction = state.prediction;
  setText(elements.confirmed, prediction.confirmed);
  setText(elements.candidate, prediction.candidate);
  setText(
    elements.score,
    prediction.score === null ? null : Number(prediction.score).toFixed(3),
  );
  setText(elements.stability, `${prediction.stable_count} / ${prediction.required_count}`);
  const guard = state.model.status === "missing"
    ? "Model unavailable"
    : prediction.neutral_required
      ? "Return to neutral"
      : prediction.cooldown
        ? "Cooldown"
        : "Ready";
  setText(elements.guard, guard);
}

function applyState(state) {
  updateConnection(state.source);
  updatePacket(state.packet, state.transport);
  updateOperationalPanels(state);
}

function scheduleReconnect() {
  if (reconnectTimer !== null) return;
  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, reconnectDelay);
  reconnectDelay = Math.min(reconnectDelay * 1.8, 5000);
}

function connect() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(`${protocol}//${window.location.host}/ws`);
  socket.addEventListener("open", () => {
    reconnectDelay = 300;
  });
  socket.addEventListener("message", (event) => {
    try {
      applyState(JSON.parse(event.data));
    } catch (_error) {
      elements.footer.textContent = "Dashboard received an invalid state payload";
    }
  });
  socket.addEventListener("close", () => {
    elements.connectionMarker.dataset.state = "offline";
    elements.connectionStatus.textContent = "Dashboard link lost";
    elements.footer.textContent = "Reconnecting to the R4 service";
    scheduleReconnect();
  });
  socket.addEventListener("error", () => socket.close());
}

function resizeCanvas() {
  const ratio = window.devicePixelRatio || 1;
  const rect = elements.canvas.getBoundingClientRect();
  const width = Math.max(1, Math.floor(rect.width * ratio));
  const height = Math.max(1, Math.floor(rect.height * ratio));
  if (elements.canvas.width !== width || elements.canvas.height !== height) {
    elements.canvas.width = width;
    elements.canvas.height = height;
  }
}

function drawGrid(context, width, height) {
  context.strokeStyle = "#d8d3c8";
  context.lineWidth = 1;
  context.beginPath();
  for (let index = 1; index < 5; index += 1) {
    const y = (height / 5) * index;
    context.moveTo(0, y);
    context.lineTo(width, y);
  }
  for (let index = 1; index < 8; index += 1) {
    const x = (width / 8) * index;
    context.moveTo(x, 0);
    context.lineTo(x, height);
  }
  context.stroke();
}

function drawTraces() {
  resizeCanvas();
  const context = elements.canvas.getContext("2d");
  const { width, height } = elements.canvas;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#fffdf8";
  context.fillRect(0, 0, width, height);
  drawGrid(context, width, height);

  FINGERS.forEach((finger, channelIndex) => {
    const history = channels.get(finger).history;
    if (history.length < 2) return;
    context.strokeStyle = COLORS[channelIndex];
    context.lineWidth = Math.max(1.5, window.devicePixelRatio || 1);
    context.beginPath();
    history.forEach((value, index) => {
      const x = (index / (MAX_HISTORY - 1)) * width;
      const y = height - value * height;
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
  });

  requestAnimationFrame(drawTraces);
}

connect();
requestAnimationFrame(drawTraces);
