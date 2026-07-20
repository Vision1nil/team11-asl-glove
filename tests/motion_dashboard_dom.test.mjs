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
    this.textContent = "";
  }
}

function createEnvironment() {
  const selectors = [
    "motion-connection-marker",
    "motion-connection-status",
    "motion-source-mode",
    "motion-link-status",
    "motion-gyro-x",
    "motion-gyro-y",
    "motion-gyro-z",
    "motion-angle-x",
    "motion-angle-y",
    "motion-angle-z",
    "motion-accel-x",
    "motion-accel-y",
    "motion-accel-z",
  ];
  const elements = Object.fromEntries(
    selectors.map((id) => [id, new FakeElement()]),
  );
  let renderState = null;
  let renderStatus = null;
  let now = 0;
  const objectValue = (value) =>
    value && typeof value === "object" && !Array.isArray(value) ? value : {};
  const dashboard = {
    connect() {},
    objectValue,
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
  };
  const document = {
    querySelector(selector) {
      const element = elements[selector.replace("#", "")];
      if (!element) throw new Error(`Missing fake element for ${selector}`);
      return element;
    },
  };
  vm.runInContext(
    SCRIPT,
    vm.createContext({
      Date: { now: () => now },
      document,
      Math,
      Number,
      String,
      window: { GloveDashboard: dashboard },
    }),
    { filename: "motion.js" },
  );

  return {
    elements,
    render(state) {
      assert.ok(renderState);
      renderState(state);
    },
    setNow(value) {
      now = value;
    },
    status(link, message = "") {
      assert.ok(renderStatus);
      renderStatus({ link, message });
    },
  };
}

function state({
  connected = true,
  stale = false,
  simulated = false,
  schemaVersion = 2,
  bootId = "boot-1",
  sequence = 1,
  gyro = [1250, -2500, 0],
  angle = [-1500, 0, 3750],
  accel = [980, -1000, 25],
} = {}) {
  return {
    source: { connected, stale, simulated, name: "serial" },
    packet: {
      schema_version: schemaVersion,
      boot_id: bootId,
      sequence,
      gyro_mdps: gyro,
      angle_mdeg: angle,
      accel_mg: accel,
    },
  };
}

test("renders signed schema-v2 motion vectors in the X/Y/Z table", () => {
  const environment = createEnvironment();

  environment.render(state());

  assert.equal(environment.elements["motion-gyro-x"].textContent, "+1.25");
  assert.equal(environment.elements["motion-gyro-y"].textContent, "-2.50");
  assert.equal(environment.elements["motion-gyro-z"].textContent, "+0.00");
  assert.equal(environment.elements["motion-angle-x"].textContent, "-1.50");
  assert.equal(environment.elements["motion-angle-y"].textContent, "+0.00");
  assert.equal(environment.elements["motion-angle-z"].textContent, "+3.75");
  assert.equal(environment.elements["motion-accel-x"].textContent, "+0.980");
  assert.equal(environment.elements["motion-accel-y"].textContent, "-1.000");
  assert.equal(environment.elements["motion-accel-z"].textContent, "+0.025");
});

test("ignores duplicate and sub-100ms packet updates", () => {
  const environment = createEnvironment();

  environment.render(state({ gyro: [1000, 0, 0] }));
  environment.setNow(50);
  environment.render(state({ sequence: 2, gyro: [2000, 0, 0] }));
  assert.equal(environment.elements["motion-gyro-x"].textContent, "+1.00");

  environment.setNow(100);
  environment.render(state({ sequence: 3, gyro: [3000, 0, 0] }));
  assert.equal(environment.elements["motion-gyro-x"].textContent, "+3.00");

  environment.setNow(200);
  environment.render(state({ sequence: 3, gyro: [4000, 0, 0] }));
  assert.equal(environment.elements["motion-gyro-x"].textContent, "+3.00");
});

test("clears all values whenever the packet is not real, fresh, schema-v2 vector data", () => {
  const environment = createEnvironment();
  environment.render(state());

  for (const invalidState of [
    state({ connected: false }),
    state({ stale: true }),
    state({ simulated: true }),
    state({ schemaVersion: 1 }),
    state({ gyro: [1, 2] }),
    state({ angle: [1, 2, Number.NaN] }),
    state({ accel: [1, 2, Infinity] }),
  ]) {
    environment.render(invalidState);
    for (const id of [
      "motion-gyro-x", "motion-gyro-y", "motion-gyro-z",
      "motion-angle-x", "motion-angle-y", "motion-angle-z",
      "motion-accel-x", "motion-accel-y", "motion-accel-z",
    ]) {
      assert.equal(environment.elements[id].textContent, "—");
    }
    environment.render(state());
  }
});

test("non-connected link status clears values and resets packet suppression", () => {
  const environment = createEnvironment();
  environment.render(state({ gyro: [1000, 0, 0] }));

  environment.setNow(50);
  environment.status("reconnecting", "Dashboard link lost");

  for (const id of [
    "motion-gyro-x", "motion-gyro-y", "motion-gyro-z",
    "motion-angle-x", "motion-angle-y", "motion-angle-z",
    "motion-accel-x", "motion-accel-y", "motion-accel-z",
  ]) {
    assert.equal(environment.elements[id].textContent, "—");
  }

  environment.render(state({ gyro: [2000, 0, 0] }));
  assert.equal(environment.elements["motion-gyro-x"].textContent, "+2.00");
});
