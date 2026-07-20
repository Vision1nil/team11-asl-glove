"use strict";

window.GloveDashboard = (() => {
  const UNIFIED_LABELS = Object.freeze(["A", "B", "C", "MILK", "NEUTRAL", "OTHER"]);
  const listeners = new Set();
  const statusListeners = new Set();
  let socket = null;
  let reconnectTimer = null;
  let reconnectDelay = 400;

  class ApiError extends Error {
    constructor(message, status, code = null) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.code = code;
    }
  }

  function objectValue(value) {
    return value && typeof value === "object" && !Array.isArray(value) ? value : {};
  }

  function finiteNumber(value, fallback = 0) {
    const number = Number(value);
    return Number.isFinite(number) ? number : fallback;
  }

  function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, value));
  }

  function percent(value) {
    if (value === null || value === undefined || value === "") return "—";
    return `${(clamp(finiteNumber(value), 0, 1) * 100).toFixed(1)}%`;
  }

  function text(element, value, fallback = "—") {
    if (!element) return;
    element.textContent = value === null || value === undefined || value === "" ? fallback : String(value);
  }

  function errorMessage(payload, status) {
    const body = objectValue(payload);
    const detail = body.detail;
    if (typeof detail === "string" && detail.trim()) return detail;
    if (detail && typeof detail === "object") {
      if (typeof detail.message === "string" && detail.message.trim()) return detail.message;
      if (typeof detail.error === "string" && detail.error.trim()) return detail.error;
    }
    if (typeof body.message === "string" && body.message.trim()) return body.message;
    if (typeof body.error === "string" && body.error.trim()) return body.error;
    return `The R4 service returned HTTP ${status}.`;
  }

  async function requestJson(path, options = {}) {
    const request = {
      method: options.method || "GET",
      headers: { Accept: "application/json" },
    };
    if (options.body !== undefined) {
      request.headers["Content-Type"] = "application/json";
      request.body = JSON.stringify(options.body);
    }

    let response;
    try {
      response = await fetch(path, request);
    } catch (_error) {
      throw new ApiError("We could not reach the R4 service. Check the dashboard connection and try again.", 0);
    }

    let payload = {};
    try {
      payload = await response.json();
    } catch (_error) {
      if (response.ok) return {};
    }
    if (!response.ok) {
      const body = objectValue(payload);
      const code = body.code || objectValue(body.detail).code || null;
      throw new ApiError(errorMessage(payload, response.status), response.status, code);
    }
    return payload;
  }

  function publishStatus(link, message) {
    statusListeners.forEach((listener) => listener({ link, message }));
  }

  function publishState(state) {
    listeners.forEach((listener) => listener(objectValue(state)));
  }

  function scheduleReconnect() {
    if (reconnectTimer !== null) return;
    publishState({});
    publishStatus("reconnecting", "Dashboard link lost. Reconnecting to the R4 service…");
    reconnectTimer = window.setTimeout(() => {
      reconnectTimer = null;
      connect();
    }, reconnectDelay);
    reconnectDelay = Math.min(Math.round(reconnectDelay * 1.8), 5000);
  }

  function connect() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(`${protocol}//${window.location.host}/ws`);
    socket.addEventListener("open", () => {
      reconnectDelay = 400;
      publishStatus("connected", "Dashboard linked to the R4 service");
    });
    socket.addEventListener("message", (event) => {
      try {
        publishState(JSON.parse(event.data));
      } catch (_error) {
        publishState({});
        publishStatus("invalid", "The R4 sent an unreadable dashboard update.");
      }
    });
    socket.addEventListener("close", scheduleReconnect);
    socket.addEventListener("error", () => socket.close());
  }

  function subscribe(onState, onStatus) {
    listeners.add(onState);
    statusListeners.add(onStatus);
    return () => {
      listeners.delete(onState);
      statusListeners.delete(onStatus);
    };
  }

  function sourceSummary(state) {
    const source = objectValue(state.source);
    const live = Boolean(source.connected && !source.stale);
    return {
      live,
      simulated: Boolean(source.simulated),
      status: live ? "Sensor stream live" : source.connected ? "Sensor stream stale" : "Sensor not connected",
      mode: source.simulated ? "DEMO / GENERATED" : `${String(source.name || "serial").toUpperCase()} / REAL`,
      error: source.last_error || "",
    };
  }

  function captureReadiness(state) {
    const source = objectValue(state.source);
    const packet = objectValue(state.packet);
    const workflow = objectValue(state.workflow);
    const sourceReady = Boolean(
      source.connected && !source.stale && !source.simulated,
    );
    const schemaReady = packet.schema_version === 2;
    const workflowAvailable = workflow.available === true;
    return {
      ready: sourceReady && schemaReady && workflowAvailable,
      sourceReady,
      schemaReady,
      workflowAvailable,
    };
  }

  function workflowSummary(state) {
    const workflow = objectValue(state.workflow);
    const collection = objectValue(state.collection);
    const phase = String(workflow.phase || (collection.active ? "recording" : "idle")).toLowerCase();
    const sampleCount = finiteNumber(workflow.sample_count, finiteNumber(collection.sample_count));
    const totalSamples = Math.max(
      1,
      finiteNumber(workflow.required_count, finiteNumber(workflow.total_samples, 30)),
    );
    const activePhases = [
      "starting",
      "queued",
      "countdown",
      "recording",
      "saving",
      "training",
      "classifying",
      "predicting",
    ];
    const active = Boolean(
      workflow.status === "running" || workflow.active || activePhases.includes(phase),
    );
    return {
      ...workflow,
      active,
      phase,
      sampleCount,
      totalSamples,
      operationId: workflow.operation_id || null,
      kind: workflow.operation || workflow.kind || workflow.operation_type || null,
    };
  }

  function phaseLabel(phase) {
    const labels = {
      idle: "Ready",
      starting: "Starting",
      queued: "Queued",
      countdown: "Reset gyro bias",
      recording: "Perform gesture",
      saving: "Saving recording",
      training: "Training model",
      classifying: "Classifying gesture",
      predicting: "Classifying gesture",
      complete: "Complete",
      completed: "Complete",
      failed: "Stopped",
      error: "Stopped",
    };
    return labels[phase] || phase.replaceAll("_", " ");
  }

  function countdownLabel(workflow) {
    const remaining = workflow.countdown_remaining_ms ?? workflow.remaining_ms;
    if (workflow.phase !== "countdown") {
      return workflow.phase === "recording" ? "PERFORM" : "—";
    }
    if (remaining === null || remaining === undefined) return "READY";
    return `${Math.max(0, Math.ceil(finiteNumber(remaining) / 100) / 10).toFixed(1)} s`;
  }

  return {
    ApiError,
    UNIFIED_LABELS,
    captureReadiness,
    clamp,
    connect,
    countdownLabel,
    finiteNumber,
    objectValue,
    percent,
    phaseLabel,
    requestJson,
    sourceSummary,
    subscribe,
    text,
    workflowSummary,
  };
})();
