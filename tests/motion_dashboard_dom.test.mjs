import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const SCRIPT = fs.readFileSync(
  new URL("../src/asl_glove/static/motion.js", import.meta.url),
  "utf8",
);

class FakeElement {
  constructor() {
    this.dataset = {};
    this.disabled = false;
    this.hidden = false;
    this.listeners = new Map();
    this.max = 0;
    this.textContent = "";
    this.value = "";
  }

  addEventListener(type, listener) {
    this.listeners.set(type, listener);
  }
}

function createEnvironment() {
  const selectors = [
    "motion-connection-marker",
    "motion-connection-status",
    "motion-source-mode",
    "motion-availability",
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
    "motion-link-status",
  ];
  const elements = Object.fromEntries(
    selectors.map((id) => [id, new FakeElement()]),
  );
  elements["motion-label"].value = "MILK";

  let renderState = null;
  const objectValue = (value) =>
    value && typeof value === "object" && !Array.isArray(value) ? value : {};
  const dashboard = {
    connect() {},
    countdownLabel() {
      return "—";
    },
    objectValue,
    percent(value) {
      return value === null || value === undefined
        ? "—"
        : `${(Number(value) * 100).toFixed(1)}%`;
    },
    phaseLabel(value) {
      return value || "Ready";
    },
    async requestJson() {
      return {};
    },
    sourceSummary(state) {
      const source = objectValue(state.source);
      const live = Boolean(source.connected && !source.stale);
      return {
        live,
        simulated: Boolean(source.simulated),
        status: live ? "Sensor stream live" : "Sensor not connected",
        mode: "SERIAL / REAL",
      };
    },
    subscribe(callback) {
      renderState = callback;
    },
    text(element, value, fallback = "—") {
      element.textContent =
        value === null || value === undefined || value === ""
          ? fallback
          : String(value);
    },
    workflowSummary(state) {
      const workflow = objectValue(state.workflow);
      return {
        ...workflow,
        active: workflow.status === "running",
        phase: workflow.phase || "idle",
        sampleCount: Number(workflow.sample_count) || 0,
        totalSamples: Number(workflow.required_count) || 30,
      };
    },
  };
  const document = {
    querySelector(selector) {
      const element = elements[selector.replace("#", "")];
      if (!element) throw new Error(`Missing fake element for ${selector}`);
      return element;
    },
  };
  const window = { GloveDashboard: dashboard };
  vm.runInContext(
    SCRIPT,
    vm.createContext({
      console,
      document,
      Error,
      Math,
      Number,
      Promise,
      String,
      window,
    }),
    { filename: "motion.js" },
  );

  return {
    elements,
    render(state) {
      assert.ok(renderState);
      renderState(state);
    },
  };
}

function state({ schemaVersion, sessionId }) {
  return {
    source: {
      connected: true,
      stale: false,
      simulated: false,
      name: "serial",
    },
    packet: {
      schema_version: schemaVersion,
    },
    motion: {
      available: true,
      session_id: sessionId,
      dataset: {
        counts: { MILK: 5, NEUTRAL: 5, OTHER: 5 },
        ready_for_training: true,
      },
      model: {
        status: "ready",
        message: "Wrist-motion model ready",
      },
      prediction: {
        label: null,
        confidence: null,
      },
      workflow: {
        status: "idle",
        phase: null,
        sample_count: 0,
        required_count: 30,
      },
    },
  };
}

test("live schema-v1 packets cannot enable wrist-motion controls", () => {
  const environment = createEnvironment();

  environment.render(state({ schemaVersion: 1, sessionId: "old-session" }));

  assert.equal(environment.elements["motion-session-button"].disabled, true);
  assert.equal(environment.elements["motion-record-button"].disabled, true);
  assert.equal(environment.elements["motion-predict-button"].disabled, true);
  assert.match(
    environment.elements["motion-availability"].textContent,
    /schema-v2/i,
  );
});

test("authoritative null session clears the browser after an R4 restart", () => {
  const environment = createEnvironment();

  environment.render(state({ schemaVersion: 2, sessionId: "session-before-restart" }));
  assert.equal(environment.elements["motion-record-button"].disabled, false);

  environment.render(state({ schemaVersion: 2, sessionId: null }));

  assert.equal(environment.elements["motion-session-id"].textContent, "No session");
  assert.equal(environment.elements["motion-record-button"].disabled, true);
});
