import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import vm from "node:vm";

const TRAIN_SCRIPT = fs.readFileSync(
  new URL("../src/asl_glove/static/train.js", import.meta.url),
  "utf8",
);
const PREDICT_SCRIPT = fs.readFileSync(
  new URL("../src/asl_glove/static/predict.js", import.meta.url),
  "utf8",
);

const LABELS = ["A", "B", "C", "MILK", "NEUTRAL", "OTHER"];

class FakeElement {
  constructor() {
    this.dataset = {};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.textContent = "";
    this.max = 0;
    this.children = [];
    this.listeners = new Map();
  }

  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) || [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  async dispatch(type, event = {}) {
    for (const listener of this.listeners.get(type) || []) {
      await listener(event);
    }
  }

  replaceChildren(...children) {
    this.children = children;
  }

  focus() {}
}

function objectValue(value) {
  return value && typeof value === "object" && !Array.isArray(value) ? value : {};
}

function createDashboard({ catalogs = false } = {}) {
  let renderState = null;
  let renderStatus = null;
  const requests = [];
  const dashboard = {
    UNIFIED_LABELS: LABELS,
    captureReadiness(state) {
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
    },
    connect() {},
    countdownLabel(workflow) {
      return workflow.phase === "countdown" ? "0.5 s" : "—";
    },
    objectValue,
    percent(value) {
      if (value === null || value === undefined) return "—";
      return `${(Number(value) * 100).toFixed(1)}%`;
    },
    phaseLabel(phase) {
      return phase || "Ready";
    },
    requestJson: async (path, options = {}) => {
      requests.push({ path, options });
      if (path === "/api/datasets") {
        return catalogs
          ? {
            active_dataset_id: "dataset-1",
            datasets: [
              {
                active: true,
                dataset_id: "dataset-1",
                display_name: "Dataset one",
                revision_id: "revision-1",
                total: 30,
              },
              {
                active: false,
                dataset_id: "dataset-2",
                display_name: "Dataset two",
                revision_id: "revision-2",
                total: 30,
              },
            ],
          }
          : { active_dataset_id: null, datasets: [] };
      }
      if (path === "/api/models") {
        return catalogs
          ? {
            active_model_id: "model-1",
            models: [
              {
                active: true,
                activation_allowed: true,
                model_id: "model-1",
                display_name: "Model one",
                status: "ready",
              },
              {
                active: false,
                activation_allowed: true,
                model_id: "model-2",
                display_name: "Model two",
                status: "ready",
              },
            ],
          }
          : { active_model_id: null, models: [] };
      }
      return {};
    },
    sourceSummary(state) {
      const source = objectValue(state.source);
      const live = Boolean(source.connected && !source.stale);
      return {
        live,
        simulated: Boolean(source.simulated),
        status: live
          ? "Sensor stream live"
          : source.connected
            ? "Sensor stream stale"
            : "Sensor not connected",
        mode: source.simulated ? "DEMO / GENERATED" : "SERIAL / REAL",
      };
    },
    subscribe(onState, onStatus) {
      renderState = onState;
      renderStatus = onStatus;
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
        operationId: workflow.operation_id || null,
        kind: workflow.operation || null,
      };
    },
  };
  return {
    dashboard,
    render(state) {
      assert.ok(renderState);
      renderState(state);
    },
    status(link, message = "") {
      assert.ok(renderStatus);
      renderStatus({ link, message });
    },
    mutationRequests() {
      return requests.filter(({ options }) => {
        const method = String(options.method || "GET").toUpperCase();
        return method !== "GET";
      });
    },
  };
}

function createEnvironment(script, selectors, options = {}) {
  const elements = Object.fromEntries(
    selectors.map((selector) => [selector, new FakeElement()]),
  );
  const {
    dashboard,
    mutationRequests,
    render,
    status,
  } = createDashboard(options);
  const document = {
    body: { dataset: {} },
    addEventListener() {},
    createElement() {
      return new FakeElement();
    },
    querySelector(selector) {
      const element = elements[selector];
      if (!element) throw new Error(`Missing fake element for ${selector}`);
      return element;
    },
  };
  vm.runInContext(
    script,
    vm.createContext({
      document,
      encodeURIComponent,
      Math,
      Number,
      Object,
      Promise,
      String,
      window: { GloveDashboard: dashboard },
    }),
    { filename: "workflow-page.js" },
  );
  return { elements, mutationRequests, render, status };
}

const TRAIN_SELECTORS = [
  "#train-connection-marker",
  "#train-connection-status",
  "#train-source-mode",
  "#train-demo-warning",
  "#create-session-button",
  "#session-id",
  "#session-readiness",
  "#gesture-label",
  "#record-gesture-button",
  "#capture-phase",
  "#capture-countdown",
  "#capture-progress",
  "#capture-sample-count",
  "#count-a",
  "#count-b",
  "#count-c",
  "#count-milk",
  "#count-neutral",
  "#count-other",
  "#dataset-clean-state",
  "#dataset-readiness",
  "#sensor-readiness",
  "#train-model-button",
  "#model-name-input",
  "#model-status",
  "#model-accuracy",
  "#model-macro-f1",
  "#model-id",
  "#last-operation",
  "#operation-error",
  "#train-link-status",
  "#dataset-selector",
  "#active-dataset-name",
  "#active-dataset-revision",
  "#new-dataset-name",
  "#create-dataset-button",
  "#use-dataset-button",
  "#delete-dataset-button",
  "#model-selector",
  "#active-model-name",
  "#use-model-button",
  "#rename-model-input",
  "#rename-model-button",
  "#delete-model-button",
  "#saved-models-list",
  "#management-message",
  "#delete-confirmation",
  "#delete-confirmation-title",
  "#delete-confirmation-copy",
  "#delete-confirmation-label",
  "#delete-confirmation-input",
  "#confirm-delete-button",
  "#cancel-delete-button",
];

const PREDICT_SELECTORS = [
  "#predict-connection-marker",
  "#predict-connection-status",
  "#predict-source-mode",
  "#predict-demo-warning",
  "#prediction-readiness",
  "#prediction-model-status",
  "#prediction-model-detail",
  "#predict-button",
  "#prediction-phase",
  "#prediction-countdown",
  "#prediction-progress",
  "#prediction-sample-count",
  "#prediction-result",
  "#prediction-confidence",
  "#probability-a",
  "#probability-b",
  "#probability-c",
  "#probability-milk",
  "#probability-neutral",
  "#probability-other",
  "#prediction-error",
  "#predict-link-status",
  "#prediction-model-selector",
  "#prediction-use-model-button",
  "#prediction-refresh-models-button",
  "#prediction-model-management-message",
];

function validState(overrides = {}) {
  const state = {
    source: {
      connected: true,
      stale: false,
      simulated: false,
      name: "serial",
    },
    packet: { schema_version: 2 },
    workflow: {
      available: true,
      status: "idle",
      phase: "idle",
      sample_count: 0,
      required_count: 30,
    },
    collection: { session_id: "session-1" },
    dataset: {
      dataset_id: "dataset-1",
      clean: true,
      counts: Object.fromEntries(LABELS.map((label) => [label, 5])),
    },
    model: {
      status: "ready",
      model_id: "model-1",
      metrics: { accuracy: 0.8, macro_f1: 0.75 },
    },
    prediction: {
      confirmed: "MILK",
      score: 0.6,
      probabilities: Object.fromEntries(
        LABELS.map((label, index) => [label, (index + 1) / 21]),
      ),
    },
  };
  return {
    ...state,
    ...overrides,
    source: { ...state.source, ...objectValue(overrides.source) },
    packet: { ...state.packet, ...objectValue(overrides.packet) },
    workflow: { ...state.workflow, ...objectValue(overrides.workflow) },
  };
}

async function flushPromises() {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

test("Train renders six counts and requires every real schema-v2 workflow gate", () => {
  const environment = createEnvironment(TRAIN_SCRIPT, TRAIN_SELECTORS);
  environment.render(validState());

  for (const label of LABELS) {
    assert.equal(
      environment.elements[`#count-${label.toLowerCase()}`].textContent,
      "5",
    );
  }
  assert.equal(environment.elements["#dataset-readiness"].textContent, "30 / 30");
  assert.equal(environment.elements["#record-gesture-button"].disabled, false);
  assert.equal(environment.elements["#train-model-button"].disabled, false);

  for (const invalid of [
    { source: { connected: false } },
    { source: { stale: true } },
    { source: { simulated: true } },
    { packet: { schema_version: 1 } },
    { workflow: { available: false } },
  ]) {
    environment.render(validState(invalid));
    assert.equal(environment.elements["#record-gesture-button"].disabled, true);
    assert.equal(environment.elements["#train-model-button"].disabled, true);
  }
  const noSessionEnvironment = createEnvironment(TRAIN_SCRIPT, TRAIN_SELECTORS);
  noSessionEnvironment.render(validState({ collection: { session_id: null } }));
  assert.equal(
    noSessionEnvironment.elements["#record-gesture-button"].disabled,
    true,
  );
});

test("Train permanently retires a session after any connected invalid state", () => {
  const environment = createEnvironment(TRAIN_SCRIPT, TRAIN_SELECTORS);
  environment.render(validState());
  assert.equal(environment.elements["#session-id"].textContent, "session-1");
  assert.equal(environment.elements["#record-gesture-button"].disabled, false);

  environment.render(validState({ packet: { schema_version: 1 } }));
  assert.equal(environment.elements["#session-id"].textContent, "No session");
  assert.equal(environment.elements["#record-gesture-button"].disabled, true);

  environment.render(validState({ collection: { session_id: null } }));
  assert.equal(environment.elements["#session-id"].textContent, "No session");
  assert.equal(environment.elements["#record-gesture-button"].disabled, true);

  environment.render(validState({ collection: { session_id: "session-2" } }));
  assert.equal(environment.elements["#session-id"].textContent, "session-2");
  assert.equal(environment.elements["#record-gesture-button"].disabled, false);
});

test("Train treats a ready snapshot with null session as authoritative", async () => {
  const environment = createEnvironment(TRAIN_SCRIPT, TRAIN_SELECTORS);
  environment.render(validState());
  assert.equal(environment.elements["#session-id"].textContent, "session-1");
  assert.equal(environment.elements["#record-gesture-button"].disabled, false);

  environment.render(validState({ collection: { session_id: null } }));
  assert.equal(environment.elements["#session-id"].textContent, "No session");
  assert.equal(environment.elements["#session-readiness"].textContent, "Required");
  assert.equal(environment.elements["#record-gesture-button"].disabled, true);

  await environment.elements["#record-gesture-button"].dispatch("click");
  assert.deepEqual(environment.mutationRequests(), []);

  environment.render(validState({ collection: { session_id: "session-2" } }));
  assert.equal(environment.elements["#session-id"].textContent, "session-2");
  assert.equal(environment.elements["#session-readiness"].textContent, "Ready");
  assert.equal(environment.elements["#record-gesture-button"].disabled, false);
});

test("Train artifact mutation controls and handlers fail closed under every invalid gate", async () => {
  const invalidStates = [
    { source: { connected: false } },
    { source: { stale: true } },
    { source: { simulated: true } },
    { packet: { schema_version: 1 } },
    { workflow: { available: false } },
  ];

  for (const invalid of invalidStates) {
    const environment = createEnvironment(
      TRAIN_SCRIPT,
      TRAIN_SELECTORS,
      { catalogs: true },
    );
    await flushPromises();
    environment.render(validState());

    environment.elements["#dataset-selector"].value = "dataset-2";
    await environment.elements["#dataset-selector"].dispatch("change");
    environment.elements["#model-selector"].value = "model-2";
    await environment.elements["#model-selector"].dispatch("change");
    environment.elements["#new-dataset-name"].value = "New dataset";
    await environment.elements["#new-dataset-name"].dispatch("input");
    environment.elements["#rename-model-input"].value = "Renamed model";
    await environment.elements["#rename-model-input"].dispatch("input");

    await environment.elements["#delete-dataset-button"].dispatch("click");
    environment.elements["#delete-confirmation-input"].value = "Dataset two";
    await environment.elements["#delete-confirmation-input"].dispatch("input");
    for (const selector of [
      "#create-dataset-button",
      "#use-dataset-button",
      "#delete-dataset-button",
      "#use-model-button",
      "#rename-model-button",
      "#delete-model-button",
      "#confirm-delete-button",
    ]) {
      assert.equal(environment.elements[selector].disabled, false, selector);
    }

    environment.render(validState(invalid));
    for (const selector of [
      "#create-dataset-button",
      "#use-dataset-button",
      "#delete-dataset-button",
      "#use-model-button",
      "#rename-model-button",
      "#delete-model-button",
      "#confirm-delete-button",
    ]) {
      assert.equal(environment.elements[selector].disabled, true, selector);
    }

    for (const selector of [
      "#create-dataset-button",
      "#use-dataset-button",
      "#delete-dataset-button",
      "#use-model-button",
      "#rename-model-button",
      "#delete-model-button",
      "#confirm-delete-button",
    ]) {
      await environment.elements[selector].dispatch("click");
    }
    assert.deepEqual(environment.mutationRequests(), [], JSON.stringify(invalid));
  }
});

test("Predict renders six probabilities and clears volatile values on disconnect", () => {
  const environment = createEnvironment(PREDICT_SCRIPT, PREDICT_SELECTORS);
  environment.render(validState());

  assert.equal(environment.elements["#predict-button"].disabled, false);
  assert.equal(environment.elements["#prediction-result"].textContent, "MILK");
  for (const label of LABELS) {
    assert.notEqual(
      environment.elements[`#probability-${label.toLowerCase()}`].textContent,
      "—",
    );
  }

  environment.status("reconnecting", "Dashboard link lost");
  assert.equal(environment.elements["#predict-button"].disabled, true);
  assert.equal(environment.elements["#prediction-result"].textContent, "—");
  assert.equal(environment.elements["#prediction-confidence"].textContent, "—");
  for (const label of LABELS) {
    assert.equal(
      environment.elements[`#probability-${label.toLowerCase()}`].textContent,
      "—",
    );
  }
  assert.equal(environment.elements["#prediction-progress"].value, 0);
});

test("Predict rejects stale, simulated, schema-v1, unavailable, and missing-model state", () => {
  const environment = createEnvironment(PREDICT_SCRIPT, PREDICT_SELECTORS);
  for (const invalid of [
    { source: { connected: false } },
    { source: { stale: true } },
    { source: { simulated: true } },
    { packet: { schema_version: 1 } },
    { workflow: { available: false } },
    { model: { status: "missing" } },
  ]) {
    environment.render(validState(invalid));
    assert.equal(environment.elements["#predict-button"].disabled, true);
    assert.equal(environment.elements["#prediction-result"].textContent, "—");
  }
});

test("Predict model activation control and handler fail closed under every invalid gate", async () => {
  const invalidStates = [
    { source: { connected: false } },
    { source: { stale: true } },
    { source: { simulated: true } },
    { packet: { schema_version: 1 } },
    { workflow: { available: false } },
  ];

  for (const invalid of invalidStates) {
    const environment = createEnvironment(
      PREDICT_SCRIPT,
      PREDICT_SELECTORS,
      { catalogs: true },
    );
    await flushPromises();
    environment.elements["#prediction-model-selector"].value = "model-2";
    environment.render(validState());
    assert.equal(
      environment.elements["#prediction-use-model-button"].disabled,
      false,
    );
    environment.render(validState(invalid));

    assert.equal(
      environment.elements["#prediction-use-model-button"].disabled,
      true,
    );
    await environment.elements["#prediction-use-model-button"].dispatch("click");
    assert.deepEqual(environment.mutationRequests(), [], JSON.stringify(invalid));
  }
});
