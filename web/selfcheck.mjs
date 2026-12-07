// Self-check for the dashboard: loads web/app.js in a fake DOM several times, feeds it the model info and token
// frames, runs the pending animation frames, and fails on any exception or on a grid that never draws.
//
//     node web/selfcheck.mjs
//
// This is the check that catches a dashboard which loads but shows nothing (a missing element handle, a typo in a
// state field, a draw path that throws on the first cell), a streamed error the page swallows, and the two key
// and colour rules that are easy to break silently.

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const here = dirname(fileURLToPath(import.meta.url));
const source = readFileSync(join(here, 'app.js'), 'utf8');
const KEY_STORAGE = 'tensorlens.key';

const failures = [];
function check(condition, message) {
  if (!condition) failures.push(message);
}

// ---------------------------------------------------------------------------------------------
// Fake canvas and elements
// ---------------------------------------------------------------------------------------------

function makeContext() {
  const calls = { clearRect: 0, fillRect: 0, strokeRect: 0, fillText: 0, save: 0, restore: 0 };
  return {
    calls,
    fillStyle: '',
    strokeStyle: '',
    font: '',
    textAlign: '',
    textBaseline: '',
    lineWidth: 1,
    globalAlpha: 1,
    clearRect() {
      calls.clearRect += 1;
    },
    fillRect() {
      calls.fillRect += 1;
    },
    strokeRect() {
      calls.strokeRect += 1;
    },
    fillText() {
      calls.fillText += 1;
    },
    save() {
      calls.save += 1;
    },
    restore() {
      calls.restore += 1;
    },
    beginPath() {},
    closePath() {},
    rect() {},
    clip() {},
    translate() {},
    rotate() {},
    setTransform() {},
    measureText(text) {
      return { width: String(text).length * 6 };
    },
  };
}

function makeElement(id) {
  const context = makeContext();
  return {
    id,
    value: '',
    textContent: '',
    title: '',
    hidden: false,
    className: '',
    checked: false,
    disabled: false,
    width: 300,
    height: 200,
    style: {},
    context,
    classList: { add() {}, remove() {}, contains() { return false; } },
    addEventListener() {},
    removeEventListener() {},
    append() {},
    appendChild() {},
    remove() {},
    setAttribute() {},
    focus() {},
    getContext() {
      return context;
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, right: 300, bottom: 200, width: 300, height: 200 };
    },
    querySelector() {
      return makeElement(`${id}-child`);
    },
    querySelectorAll() {
      return [];
    },
  };
}

// ---------------------------------------------------------------------------------------------
// One fresh page
// ---------------------------------------------------------------------------------------------

function schedule(passes) {
  const visits = [];
  const push = (layer, pass, stage) => {
    visits.push({ visit: visits.length, layer, pass, stage, local_attention: layer % 4 === 3 });
  };
  for (let layer = 0; layer < 6; layer += 1) push(layer, 0, 'prelude');
  for (let pass = 0; pass < passes; pass += 1) {
    for (let layer = 6; layer < 18; layer += 1) push(layer, pass, 'core');
  }
  for (let layer = 18; layer < 24; layer += 1) push(layer, 0, 'coda');
  return visits;
}

const info = {
  name: 'inkling-2-mini-mock',
  architecture: 'inkling2-mock',
  backend: 'mock',
  hidden_size: 2304,
  vocab_size: 200058,
  num_layers: 24,
  visits: schedule(3),
  num_experts: 128,
  experts_per_token: 8,
  attention_heads: 24,
  max_context: 8192,
};

const responses = {
  '/lens/info': info,
  '/lens/interventions': [],
  '/lens/kernels': [],
  '/lens/tensors': [],
};

function traces(count) {
  const out = [];
  for (let visit = 0; visit < count; visit += 1) {
    out.push({
      visit,
      resid_norm: 1 + visit,
      attn_norm: 0.5 + visit * 0.5,
      mlp_norm: 2 + visit * 0.25,
      experts: [
        { expert: visit % 128, weight: 0.6 },
        { expert: (visit * 7 + 3) % 128, weight: 0.4 },
      ],
      lens: [
        { token: { id: 1000 + visit, text: `tok${visit}` }, prob: 0.5 },
        { token: { id: 2000 + visit, text: `decoy${visit}` }, prob: 0.1 },
      ],
      intervened: visit % 7 === 0,
    });
  }
  return out;
}

function tokenEvent(position, count, phase) {
  return {
    type: 'token',
    request_id: 'req-1',
    position,
    phase,
    token: { id: 100 + position, text: position === 0 ? ' Hello' : ' world' },
    visits: traces(count),
    next: [{ token: { id: 900 + position, text: ' next' }, prob: 0.8 }],
  };
}

function createApp(options = {}) {
  const settings = Object.assign({ search: '', storedKey: null }, options);
  const elements = new Map();
  const frames = [];

  function elementFor(id) {
    if (!elements.has(id)) elements.set(id, makeElement(id));
    return elements.get(id);
  }
  elementFor('max-tokens').value = '24';
  elementFor('colour-mode').value = 'resid';
  elementFor('norm-scale').value = 'auto';
  elementFor('loop-passes').value = '3';

  const documentObject = {
    getElementById(id) {
      return elementFor(id);
    },
    createElement(tag) {
      return makeElement(tag);
    },
    querySelector() {
      return null;
    },
    querySelectorAll() {
      return [];
    },
    addEventListener() {},
  };

  const storage = {
    values: {},
    getItem(name) {
      if (name === KEY_STORAGE && settings.storedKey !== null) return settings.storedKey;
      return storage.values[name] === undefined ? null : storage.values[name];
    },
    setItem(name, value) {
      storage.values[name] = value;
    },
    removeItem(name) {
      delete storage.values[name];
    },
  };

  const history = {
    calls: [],
    replaceState(state, title, url) {
      history.calls.push(url);
    },
  };

  async function fakeFetch(path) {
    const key = String(path).split('?')[0];
    const body = responses[key] === undefined ? {} : responses[key];
    return {
      ok: true,
      status: 200,
      statusText: 'OK',
      json: async () => JSON.parse(JSON.stringify(body)),
      text: async () => JSON.stringify(body),
    };
  }

  class FakeWebSocket {
    constructor(url) {
      this.url = url;
      this.readyState = 0;
    }
    close() {
      this.readyState = 3;
    }
    send() {}
  }

  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    TextDecoder,
    AbortController,
    URL,
    URLSearchParams,
    fetch: fakeFetch,
    WebSocket: FakeWebSocket,
    requestAnimationFrame(callback) {
      frames.push(callback);
      return frames.length;
    },
    cancelAnimationFrame() {},
    devicePixelRatio: 1,
    location: {
      protocol: 'http:',
      host: '127.0.0.1:8090',
      search: settings.search,
      href: `http://127.0.0.1:8090/${settings.search}`,
    },
    localStorage: storage,
    history,
    prompt() {
      return undefined;
    },
    addEventListener() {},
    document: documentObject,
  };

  const context = vm.createContext(sandbox);
  context.window = context;

  function runFrames() {
    let guard = 0;
    while (frames.length > 0 && guard < 200) {
      const callback = frames.shift();
      callback(16);
      guard += 1;
    }
  }

  vm.runInContext(source, context, { filename: 'app.js' });
  return { api: context.window.tensorlens, elementFor, runFrames, storage, history };
}

// ---------------------------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------------------------

async function checkGridDraws() {
  const app = createApp();
  const api = app.api;
  check(api, 'app.js does not expose window.tensorlens');
  if (!api) return;

  await api.init();
  app.runFrames();
  check(api.state.info && api.state.info.name === info.name, 'init did not load /lens/info');
  check(api.state.visits.length === 48, `the initial schedule has ${api.state.visits.length} rows, not 48`);

  const flow = app.elementFor('flow');
  const before = flow.context.calls.fillRect;

  api.onLensEvent({ type: 'request_start', request_id: 'req-1', prompt: [] });
  api.onLensEvent(tokenEvent(0, 48, 'prompt'));
  api.onLensEvent(tokenEvent(1, 48, 'generated'));
  api.onLensEvent(tokenEvent(2, 48, 'generated'));
  app.runFrames();
  await Promise.resolve();
  app.runFrames();

  check(api.state.columns.length === 3, `expected 3 columns, got ${api.state.columns.length}`);
  check(
    flow.context.calls.fillRect > before,
    'the token flow drew nothing: no fillRect reached the canvas'
  );
  check(api.state.columns[1] && api.state.columns[1].schedule, 'a column was drawn without a schedule');

  // Every colour mode is a path a typo hides in.
  for (const mode of ['resid', 'attn', 'mlp', 'agreement', 'intervened']) {
    api.state.colour = mode;
    api.state.fullRedraw = true;
    api.draw();
  }
  app.runFrames();

  // LoopPasses: a 24-visit request must map visit 18 to coda layer 18, not to core layer 6.
  const fitted = api.scheduleFor(24);
  check(fitted && fitted.length === 24, 'the 24-visit schedule could not be fitted');
  if (fitted) {
    check(fitted[17].stage === 'core' && fitted[17].layer === 17, 'the 24-visit core is wrong');
    check(fitted[18].stage === 'coda' && fitted[18].layer === 18, 'the 24-visit coda maps to layer 18');
    check(fitted[23].layer === 23, 'the 24-visit schedule does not end at layer 23');
  }

  api.onLensEvent({ type: 'request_start', request_id: 'req-2', prompt: [] });
  api.onLensEvent(tokenEvent(0, 24, 'prompt'));
  app.runFrames();
  await Promise.resolve();
  app.runFrames();
  const reshaped = api.state.columns[0];
  check(
    reshaped && reshaped.schedule && reshaped.schedule.length === 24,
    'a 24-visit request kept the 48-row schedule'
  );
  check(api.state.visits.length === 24, `the grid still has ${api.state.visits.length} rows`);
}

async function checkStreamPayloads() {
  const app = createApp();
  const api = app.api;
  await api.init();

  check(
    api.readStreamPayload(JSON.stringify({ choices: [{ delta: { content: 'hi' } }] }), false) === 'hi',
    'a chat delta was not parsed'
  );
  check(
    api.readStreamPayload(JSON.stringify({ choices: [{ text: 'xy' }] }), true) === 'xy',
    'a raw delta was not parsed'
  );
  check(api.readStreamPayload('[DONE]', false) === null, '[DONE] produced text');

  // F2: the server's streamed error frame must reach the status line, not be skipped.
  let thrown = null;
  try {
    api.readStreamPayload(JSON.stringify({ error: { message: 'the model fell over' } }), false);
  } catch (error) {
    thrown = error;
  }
  check(thrown !== null, 'a streamed error frame was ignored');
  check(
    thrown && thrown.message === 'the model fell over',
    `the streamed error message was lost: ${thrown && thrown.message}`
  );
}

async function checkChosenToken() {
  const app = createApp();
  const api = app.api;
  await api.init();
  api.onLensEvent({ type: 'request_start', request_id: 'req-1', prompt: [] });
  api.onLensEvent(tokenEvent(0, 48, 'prompt'));
  api.onLensEvent(tokenEvent(1, 48, 'generated'));
  api.onLensEvent(tokenEvent(2, 48, 'generated'));

  // R9c: the token the model actually produced is the next column's token, not column 0's argmax (900).
  check(
    api.chosenTokenId(0) === api.state.columns[1].token.id,
    'agreement used the argmax instead of the next token'
  );
  check(api.chosenTokenId(0) !== api.state.columns[0].next[0].token.id, 'agreement still uses the argmax');
  // The last column has no next token, so the top candidate is the fallback.
  check(
    api.chosenTokenId(2) === api.state.columns[2].next[0].token.id,
    'the last column did not fall back to the top candidate'
  );
  check(api.chosenTokenId(9) === null, 'a missing column produced a token');
}

async function checkKeyHandling() {
  // R9d: a key in the URL is adopted, stored and stripped so it does not sit in history.
  const fromUrl = createApp({ search: '?key=from-url' });
  check(fromUrl.api.apiKey === 'from-url', 'the URL key was not adopted');
  check(
    fromUrl.storage.values[KEY_STORAGE] === 'from-url',
    'the URL key was not stored for later visits'
  );
  check(
    fromUrl.history.calls.length === 1 && fromUrl.history.calls[0].indexOf('key=') === -1,
    'the key stayed in the address bar'
  );

  // A key entered in the dashboard (stored) beats a stale one from a bookmark.
  const stale = createApp({ search: '?key=stale', storedKey: 'fresh' });
  check(stale.api.apiKey === 'fresh', 'a stale URL key overrode the stored key');
  check(
    stale.storage.values[KEY_STORAGE] === undefined,
    'a stale URL key overwrote the stored key'
  );

  // No key anywhere is still fine: the page talks to the server unauthenticated.
  const none = createApp();
  check(none.api.apiKey === '', 'a key appeared from nowhere');
}

async function main() {
  try {
    await checkGridDraws();
    await checkStreamPayloads();
    await checkChosenToken();
    await checkKeyHandling();
  } catch (error) {
    failures.push(`the dashboard threw: ${error && error.stack ? error.stack : error}`);
  }
}

await main();

if (failures.length) {
  console.error('dashboard self-check FAILED');
  for (const failure of failures) console.error(` - ${failure}`);
  process.exit(1);
}
console.log('dashboard self-check passed');
