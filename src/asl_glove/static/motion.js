"use strict";

const dashboard = window.GloveDashboard;
const { objectValue, sourceSummary, text } = dashboard;

const elements = {
  connectionMarker: document.querySelector("#motion-connection-marker"),
  connectionStatus: document.querySelector("#motion-connection-status"),
  sourceMode: document.querySelector("#motion-source-mode"),
  linkStatus: document.querySelector("#motion-link-status"),
  gyro: [
    document.querySelector("#motion-gyro-x"),
    document.querySelector("#motion-gyro-y"),
    document.querySelector("#motion-gyro-z"),
  ],
  angle: [
    document.querySelector("#motion-angle-x"),
    document.querySelector("#motion-angle-y"),
    document.querySelector("#motion-angle-z"),
  ],
  accel: [
    document.querySelector("#motion-accel-x"),
    document.querySelector("#motion-accel-y"),
    document.querySelector("#motion-accel-z"),
  ],
};

const vector3 = (value) =>
  Array.isArray(value) &&
  value.length === 3 &&
  value.every((item) => Number.isFinite(item))
    ? value
    : null;

const formatSigned = (value, places) => `${value >= 0 ? "+" : ""}${value.toFixed(places)}`;

let lastPacketKey = null;
let lastVisibleAt = null;

function clearValues() {
  for (const element of [...elements.gyro, ...elements.angle, ...elements.accel]) {
    text(element, "—");
  }
}

function resetValues() {
  clearValues();
  lastPacketKey = null;
  lastVisibleAt = null;
}

function motionVectors(packet) {
  const gyro = vector3(packet.gyro_mdps);
  const angle = vector3(packet.angle_mdeg);
  const accel = vector3(packet.accel_mg);
  return gyro && angle && accel ? { gyro, angle, accel } : null;
}

function renderValues({ gyro, angle, accel }) {
  gyro.forEach((value, index) => text(elements.gyro[index], formatSigned(value / 1000, 2)));
  angle.forEach((value, index) => text(elements.angle[index], formatSigned(value / 1000, 2)));
  accel.forEach((value, index) => text(elements.accel[index], formatSigned(value / 1000, 3)));
}

function render(state) {
  const latestState = objectValue(state);
  const source = sourceSummary(latestState);
  const packet = objectValue(latestState.packet);
  const validSource = source.live && !source.simulated && packet.schema_version === 2;
  const vectors = validSource ? motionVectors(packet) : null;

  elements.connectionMarker.dataset.state = source.live && !source.simulated
    ? "live"
    : latestState.source?.connected
      ? "attention"
      : "offline";
  text(elements.connectionStatus, source.status);
  text(elements.sourceMode, source.mode);

  if (!vectors) {
    resetValues();
    return;
  }

  const packetKey = `${packet.boot_id}:${packet.sequence}`;
  const now = Date.now();
  if (packetKey === lastPacketKey || (lastVisibleAt !== null && now - lastVisibleAt < 100)) return;

  renderValues(vectors);
  lastPacketKey = packetKey;
  lastVisibleAt = now;
}

function renderStatus({ link, message }) {
  text(elements.linkStatus, message);
  if (link !== "connected") resetValues();
}

dashboard.subscribe(render, renderStatus);
dashboard.connect();
