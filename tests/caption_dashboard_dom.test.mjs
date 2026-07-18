import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const SCRIPT = fs.readFileSync(
  new URL("../src/asl_glove/static/captions.js", import.meta.url),
  "utf8",
);

class FakeElement {
  constructor(text = "") {
    this._textContent = text;
    this.textWriteCount = 0;
    this.childMutationCount = 0;
    this.children = [];
    this.dataset = {};
    this.hidden = false;
    this.disabled = false;
    this.className = "";
    this.attributes = new Map();
    this.listeners = new Map();
  }

  get textContent() {
    return this._textContent;
  }

  set textContent(value) {
    this.textWriteCount += 1;
    this._textContent = String(value);
    if (this.children.length > 0) {
      this.children = [];
      this.childMutationCount += 1;
    }
  }

  get lastElementChild() {
    return this.children.at(-1) || null;
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  getAttribute(name) {
    return this.attributes.get(name) ?? null;
  }

  addEventListener(type, listener) {
    const listeners = this.listeners.get(type) || [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  dispatch(type, event = {}) {
    for (const listener of this.listeners.get(type) || []) listener(event);
  }

  replaceChildren(...children) {
    this.childMutationCount += 1;
    this.children = [...children];
  }

  append(child) {
    this.childMutationCount += 1;
    this.children.push(child);
  }

  removeChild(child) {
    const index = this.children.indexOf(child);
    if (index === -1) throw new Error("child not found");
    this.childMutationCount += 1;
    this.children.splice(index, 1);
    return child;
  }
}

function createEnvironment() {
  const elements = {
    control: new FakeElement("Start listening"),
    status: new FakeElement("NOT LISTENING"),
    availability: new FakeElement("Waiting for caption service state from the R4."),
    finalized: new FakeElement(),
    partial: new FakeElement(),
    offMessage: new FakeElement("NOT LISTENING"),
    apiError: new FakeElement(),
    displayError: new FakeElement(),
    noError: new FakeElement("No API or LCD errors reported."),
    linkMarker: new FakeElement(),
    linkStatus: new FakeElement("Connecting to R4"),
    linkDetail: new FakeElement("DASHBOARD / WAITING"),
  };
  elements.control.disabled = true;
  elements.control.setAttribute("aria-pressed", "false");
  elements.apiError.hidden = true;
  elements.displayError.hidden = true;

  const selectors = new Map([
    ["#caption-listening-control", elements.control],
    ["#caption-status", elements.status],
    ["#caption-availability", elements.availability],
    ["#caption-finalized", elements.finalized],
    ["#caption-partial", elements.partial],
    ["#caption-off-message", elements.offMessage],
    ["#caption-api-error", elements.apiError],
    ["#caption-display-error", elements.displayError],
    [".caption-no-error", elements.noError],
    ["#caption-link-marker", elements.linkMarker],
    ["#caption-link-status", elements.linkStatus],
    ["#caption-link-detail", elements.linkDetail],
  ]);

  const timers = new Map();
  let nextTimerId = 1;
  const windowListeners = new Map();
  const window = {
    location: { protocol: "http:", host: "r4.local" },
    setTimeout(callback, delay) {
      const timerId = nextTimerId;
      nextTimerId += 1;
      timers.set(timerId, { callback, delay });
      return timerId;
    },
    clearTimeout(timerId) {
      timers.delete(timerId);
    },
    addEventListener(type, listener) {
      const listeners = windowListeners.get(type) || [];
      listeners.push(listener);
      windowListeners.set(type, listeners);
    },
  };

  class FakeWebSocket {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSED = 3;
    static instances = [];

    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.CONNECTING;
      this.listeners = new Map();
      FakeWebSocket.instances.push(this);
    }

    addEventListener(type, listener) {
      const listeners = this.listeners.get(type) || [];
      listeners.push(listener);
      this.listeners.set(type, listeners);
    }

    emit(type, event = {}) {
      if (type === "open") this.readyState = FakeWebSocket.OPEN;
      if (type === "close") this.readyState = FakeWebSocket.CLOSED;
      for (const listener of this.listeners.get(type) || []) listener(event);
    }

    close() {
      if (this.readyState === FakeWebSocket.CLOSED) return;
      this.emit("close");
    }
  }

  let fetchImpl = async () => ({ ok: true, status: 200 });
  const document = {
    querySelector(selector) {
      const element = selectors.get(selector);
      if (!element) throw new Error(`Missing fake element for ${selector}`);
      return element;
    },
    createElement() {
      return new FakeElement();
    },
  };
  const context = vm.createContext({
    AbortController,
    console,
    document,
    Error,
    fetch: (...args) => fetchImpl(...args),
    JSON,
    Math,
    Promise,
    Set,
    String,
    WebSocket: FakeWebSocket,
    window,
  });
  vm.runInContext(SCRIPT, context, { filename: "captions.js" });

  return {
    elements,
    sockets: FakeWebSocket.instances,
    setFetch(implementation) {
      fetchImpl = implementation;
    },
    timerDelays() {
      return [...timers.values()].map(({ delay }) => delay);
    },
    runTimer(delay) {
      const entry = [...timers.entries()].find(([, timer]) => timer.delay === delay);
      assert.ok(entry, `expected a ${delay} ms timer; found ${this.timerDelays().join(", ")}`);
      const [timerId, timer] = entry;
      timers.delete(timerId);
      timer.callback();
    },
    unload() {
      for (const listener of windowListeners.get("beforeunload") || []) listener();
    },
  };
}

function captionState(overrides = {}) {
  return {
    available: true,
    enabled: true,
    status: "listening",
    message: "Listening",
    partial: "",
    finalized: [],
    last_error: null,
    display_error: null,
    ...overrides,
  };
}

function sendCaptionState(socket, captions, sequence = 1) {
  socket.emit("message", {
    data: JSON.stringify({
      packet: { sequence },
      captions,
    }),
  });
}

async function flushPromises() {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

async function testHighRateSnapshotsDoNotRewriteUnchangedTranscript() {
  const environment = createEnvironment();
  const socket = environment.sockets[0];
  socket.emit("open");
  const state = captionState({ finalized: ["hello"], partial: "world" });
  sendCaptionState(socket, state, 1);

  const finalizedNode = environment.elements.finalized.children[0];
  const finalizedMutations = environment.elements.finalized.childMutationCount;
  const partialWrites = environment.elements.partial.textWriteCount;
  const statusWrites = environment.elements.status.textWriteCount;

  for (let sequence = 2; sequence <= 12; sequence += 1) {
    sendCaptionState(socket, state, sequence);
  }

  assert.equal(environment.elements.finalized.children[0], finalizedNode);
  assert.equal(environment.elements.finalized.childMutationCount, finalizedMutations);
  assert.equal(environment.elements.partial.textWriteCount, partialWrites);
  assert.equal(environment.elements.status.textWriteCount, statusWrites);

  sendCaptionState(socket, { ...state, partial: "world again" }, 13);
  assert.equal(environment.elements.finalized.children[0], finalizedNode);
  assert.equal(environment.elements.finalized.childMutationCount, finalizedMutations);
  assert.equal(environment.elements.partial.textContent, "world again");
  environment.unload();
}

async function testMirrorMatchesEveryCaptionLifecycleState() {
  const environment = createEnvironment();
  const socket = environment.sockets[0];
  socket.emit("open");
  const oldSpeech = { finalized: ["old speech"], partial: "old partial" };
  sendCaptionState(socket, captionState(oldSpeech));

  const expectations = [
    ["starting", "STARTING..."],
    ["stopping", "STOPPING..."],
    ["error", "ERROR"],
    ["not_listening", "NOT LISTENING"],
  ];
  for (const [status, mirrorText] of expectations) {
    sendCaptionState(
      socket,
      captionState({
        ...oldSpeech,
        enabled: status === "starting",
        status,
        message: status === "error" ? "Safe service failure." : status,
      }),
    );
    assert.equal(environment.elements.finalized.children.length, 0, status);
    assert.equal(environment.elements.partial.textContent, "", status);
    assert.equal(environment.elements.offMessage.textContent, mirrorText, status);
    assert.equal(environment.elements.offMessage.hidden, false, status);
    if (status === "error") {
      assert.equal(environment.elements.apiError.textContent, "Safe service failure.");
    }
  }

  sendCaptionState(socket, captionState());
  assert.equal(environment.elements.offMessage.textContent, "WAITING FOR SPEECH");
  assert.equal(environment.elements.offMessage.hidden, false);
  environment.unload();
}

async function testDisconnectClearsMirrorUntilFreshSnapshotArrives() {
  const environment = createEnvironment();
  const firstSocket = environment.sockets[0];
  firstSocket.emit("open");
  sendCaptionState(firstSocket, captionState({ finalized: ["live words"] }));
  firstSocket.close();

  assert.equal(environment.elements.finalized.children.length, 0);
  assert.equal(environment.elements.partial.textContent, "");
  assert.equal(environment.elements.offMessage.textContent, "R4 LINK LOST");
  assert.equal(environment.elements.status.textContent, "R4 LINK LOST");
  assert.match(environment.elements.availability.textContent, /Dashboard link lost/);
  assert.equal(environment.elements.control.disabled, true);

  environment.runTimer(400);
  const secondSocket = environment.sockets[1];
  secondSocket.emit("open");
  sendCaptionState(secondSocket, captionState({ finalized: ["restored words"] }));

  assert.equal(environment.elements.finalized.children[0].textContent, "restored words");
  assert.equal(environment.elements.offMessage.hidden, true);
  assert.equal(environment.elements.status.textContent, "LISTENING");
  environment.unload();
}

async function testMissingWebSocketConfirmationForcesFreshReconciliation() {
  const environment = createEnvironment();
  const firstSocket = environment.sockets[0];
  firstSocket.emit("open");
  sendCaptionState(
    firstSocket,
    captionState({
      enabled: false,
      status: "not_listening",
      message: "Not listening",
    }),
  );

  environment.elements.control.dispatch("click");
  await flushPromises();
  assert.equal(environment.elements.control.disabled, true);
  environment.runTimer(4000);
  assert.equal(firstSocket.readyState, firstSocket.constructor.CLOSED);
  assert.equal(environment.elements.offMessage.textContent, "R4 LINK LOST");

  environment.runTimer(400);
  const secondSocket = environment.sockets[1];
  secondSocket.emit("open");
  sendCaptionState(
    secondSocket,
    captionState({
      enabled: false,
      status: "not_listening",
      message: "Not listening",
    }),
  );
  assert.equal(environment.elements.control.disabled, false);
  environment.unload();
}

async function testPutTimeoutAbortsAndAlsoReconcilesFromWebSocket() {
  const environment = createEnvironment();
  const firstSocket = environment.sockets[0];
  firstSocket.emit("open");
  sendCaptionState(
    firstSocket,
    captionState({
      enabled: false,
      status: "not_listening",
      message: "Not listening",
    }),
  );
  let aborted = false;
  environment.setFetch((_url, options) => new Promise((_resolve, reject) => {
    options.signal.addEventListener("abort", () => {
      aborted = true;
      const error = new Error("aborted");
      error.name = "AbortError";
      reject(error);
    });
  }));

  environment.elements.control.dispatch("click");
  environment.runTimer(8000);
  await flushPromises();
  assert.equal(aborted, true);
  assert.equal(firstSocket.readyState, firstSocket.constructor.CLOSED);

  environment.runTimer(400);
  const secondSocket = environment.sockets[1];
  secondSocket.emit("open");
  sendCaptionState(
    secondSocket,
    captionState({
      enabled: false,
      status: "not_listening",
      message: "Not listening",
    }),
  );
  assert.equal(environment.elements.control.disabled, false);
  environment.unload();
}

async function testUnloadClearsTimersAndAbortsAnActivePut() {
  const environment = createEnvironment();
  const socket = environment.sockets[0];
  socket.emit("open");
  sendCaptionState(
    socket,
    captionState({
      enabled: false,
      status: "not_listening",
      message: "Not listening",
    }),
  );
  let aborted = false;
  environment.setFetch((_url, options) => new Promise((_resolve, reject) => {
    options.signal.addEventListener("abort", () => {
      aborted = true;
      const error = new Error("aborted");
      error.name = "AbortError";
      reject(error);
    });
  }));

  environment.elements.control.dispatch("click");
  assert.ok(environment.timerDelays().includes(8000));
  environment.unload();
  await flushPromises();

  assert.equal(aborted, true);
  assert.deepEqual(environment.timerDelays(), []);
  assert.equal(socket.readyState, socket.constructor.CLOSED);
}

const tests = [
  testHighRateSnapshotsDoNotRewriteUnchangedTranscript,
  testMirrorMatchesEveryCaptionLifecycleState,
  testDisconnectClearsMirrorUntilFreshSnapshotArrives,
  testMissingWebSocketConfirmationForcesFreshReconciliation,
  testPutTimeoutAbortsAndAlsoReconcilesFromWebSocket,
  testUnloadClearsTimersAndAbortsAnActivePut,
];

for (const test of tests) {
  await test();
}
console.log(`${tests.length} caption dashboard DOM tests passed`);
