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
const subtitlesSource = readFileSync(join(here, 'subtitles.js'), 'utf8');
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
    moveTo() {},
    lineTo() {},
    arc() {},
    stroke() {},
    fill() {},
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
    style: { setProperty() {} },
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
      // The write lens: attention's strongest token is no word, so "words only" must fall back on the second;
      // the MLP's is the token the model goes on to produce from the middle of the model on.
      attn_writes: [
        { token: { id: 3000 + visit, text: '\n\n' }, logit: 4, standout: 6 + visit * 0.1 },
        { token: { id: 4000, text: ' France' }, logit: 3, standout: 5 + visit * 0.1 },
      ],
      mlp_writes: [
        { token: { id: visit >= count / 2 ? 900 : 5000 + visit, text: visit >= count / 2 ? ' next' : `w${visit}` }, logit: 2, standout: 1 + visit },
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
  if (settings.subtitles) vm.runInContext(subtitlesSource, context, { filename: 'subtitles.js' });
  return {
    api: context.window.tensorlens,
    subtitles: context.window.tensorlensSubtitles,
    elementFor,
    runFrames,
    storage,
    history,
  };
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

// ---------------------------------------------------------------------------------------------
// The pure parts of web/atlas.js and web/model3d.js: they export them before touching the page, so they load
// here with no document at all.
// ---------------------------------------------------------------------------------------------

function loadPure(file, handle) {
  const context = vm.createContext({
    Math,
    Number,
    String,
    Array,
    Map,
    Object,
    Float32Array,
    JSON,
    isFinite,
    parseInt,
    document: { getElementById: () => null },
  });
  context.window = context;
  vm.runInContext(readFileSync(join(here, file), 'utf8'), context, { filename: file });
  return context.window[handle];
}

function checkParameters() {
  const atlas = loadPure('atlas.js', 'tensorlensAtlas');
  check(atlas, 'atlas.js did not export its helpers');
  if (!atlas) return;
  const cases = [
    ['gpt_neox.embed_in.weight', [50304, 512], 'embed', null],
    ['gpt_neox.layers.3.attention.query_key_value.weight', [1536, 512], 'attention', 3],
    ['gpt_neox.layers.3.attention.bias', [1, 1, 2048, 2048], 'buffer', 3],
    ['gpt_neox.layers.3.attention.rotary_emb.inv_freq', [16], 'buffer', 3],
    ['gpt_neox.layers.3.mlp.dense_h_to_4h.weight', [2048, 512], 'mlp', 3],
    ['gpt_neox.layers.3.input_layernorm.weight', [512], 'norm', 3],
    ['gpt_neox.final_layer_norm.weight', [512], 'norm', null],
    ['embed_out.weight', [50304, 512], 'unembed', null],
    ['h.11.attn.c_attn.weight', [768, 2304], 'attention', 11],
    ['h.11.attn.bias', [1, 1, 1024, 1024], 'buffer', 11],
    ['h.11.mlp.c_fc.weight', [768, 3072], 'mlp', 11],
    ['h.11.ln_1.weight', [768], 'norm', 11],
    ['ln_f.weight', [768], 'norm', null],
    ['wte.weight', [50257, 768], 'embed', null],
    ['wpe.weight', [1024, 768], 'embed', null],
    ['model.llm.embed.weight', [1, 1], 'embed', null],
    ['model.llm.embed_norm.weight', [1], 'norm', null],
    ['model.llm.layers.7.mlp.experts.w13_weight', [128, 1, 1], 'experts', 7],
    ['model.llm.layers.7.mlp.experts.w13_weight_scale', [128, 1, 1], 'scale', 7],
    ['model.llm.layers.7.mlp.gate.weight', [128, 2048], 'router', 7],
    ['model.llm.unembed.weight', [1, 1], 'unembed', null],
    ['lm_head.weight', [1, 1], 'unembed', null],
  ];
  for (const [name, shape, group, layer] of cases) {
    check(atlas.groupOf(name, shape) === group, `${name} is grouped as ${atlas.groupOf(name, shape)}, not ${group}`);
    check(atlas.layerOf(name) === layer, `${name} is in layer ${atlas.layerOf(name)}, not ${layer}`);
  }
  check(atlas.elementsOf({ shape: [4, 8], format: 'nvfp4' }) === 64, 'a four-bit tensor should hold two numbers a byte');
  check(atlas.elementsOf({ shape: [4, 8], format: 'bf16' }) === 32, 'a bf16 tensor holds one number an element');
  const summary = atlas.summarise(
    [
      { name: 'wte.weight', shape: [10, 4], format: 'f32', bytes: 160 },
      { name: 'model.layers.0.mlp.experts.w13_weight', shape: [8, 4, 4], format: 'bf16', bytes: 256 },
      { name: 'model.layers.0.mlp.experts.w13_weight_scale', shape: [8, 4], format: 'u8', bytes: 32 },
      { name: 'model.layers.0.self_attn.q_proj.weight', shape: [4, 4], format: 'bf16', bytes: 32 },
    ],
    { num_experts: 8, experts_per_token: 2 }
  );
  check(summary.params === 40 + 128 + 16, `the total counts ${summary.params} parameters, not 184`);
  check(summary.bytes === 480, 'block scales still take bytes');
  check(summary.active === 40 + 16 + 128 / 4, `active per token is ${summary.active}, not 88`);
  check(summary.layers.length === 1 && summary.layers[0].params === 144, 'layer 0 holds the experts and attention');
  check(atlas.count(70412288) === '70.4M' && atlas.count(1.4e9) === '1.40B', 'parameter counts read wrong');
}

function checkThreeD() {
  const m3 = loadPure('model3d.js', 'tensorlens3d');
  check(m3, 'model3d.js did not export its helpers');
  if (!m3) return;
  // The point the camera looks at lands in the middle of the view.
  const target = [0, 2, 0];
  const eye = m3.orbitEye(target, -0.6, 0.3, 12);
  const matrix = m3.multiply(m3.perspective(0.66, 2, 0.1, 400), m3.lookAt(eye, target, [0, 1, 0]));
  const centre = m3.project(matrix, target, 800, 400);
  check(centre && Math.abs(centre[0] - 400) < 0.01 && Math.abs(centre[1] - 200) < 0.01, `the target projects to ${centre}`);
  const above = m3.project(matrix, [0, 3, 0], 800, 400);
  check(above && above[1] < 200, 'up in the world is not up on screen');
  const behind = m3.project(matrix, [eye[0] * 2, eye[1] * 2, eye[2] * 2], 800, 400);
  check(behind === null, 'a point behind the camera was drawn');
  // The model runs left to right. A ray along it from before the token meets the embedding first.
  const lay = m3.layout(6, 128);
  check(lay.x(-1) < lay.x(0) && lay.x(5) < lay.x(6) && lay.input < lay.x(-1) && lay.output > lay.x(6), 'the plates are not in order');
  const along = m3.rayThrough([lay.input - 3, 0.2, 0.01], [lay.x(3), 0, 0], 400, 200, 800, 400);
  const first = m3.pickPlate(along, lay);
  check(first && first.index === -1, `looking along the model should meet the embedding first, met ${first && first.index}`);
  // A look from the side at plate 2 meets plate 2, not its neighbours.
  const side = m3.rayThrough([lay.x(2) - 1, 0.3, 8], [lay.x(2), 0, 0], 400, 200, 800, 400);
  const sideHit = m3.pickPlate(side, lay);
  check(sideHit && sideHit.index === 2, `a look from the side at plate 2 met ${sideHit && sideHit.index}`);
  // The cursor moves through the plates in order, and stops at the ends.
  check(Math.abs(lay.at(2) - lay.x(2)) < 1e-9 && lay.at(2.5) > lay.x(2) && lay.at(2.5) < lay.x(3), 'the cursor is not between its plates');
  check(lay.at(-5) === lay.x(-1) && lay.at(99) === lay.x(6), 'the cursor leaves the model');
  // Every expert has its own cell, and a cell maps back to its expert.
  for (const expert of [0, 7, 63, 127]) {
    const [z, y] = lay.grid.centre(expert);
    check(lay.grid.at(z, y) === expert, `expert ${expert} does not map back to itself`);
    check(y < lay.split, `expert ${expert} is in the attention band`);
  }
  check(m3.layout(48, 0).gap >= 0.3 && m3.layout(48, 0).grid === null, 'a dense model has no expert grid');
}

async function checkSubtitles() {
  // A model with a write lens: the panel's script runs on the same page and follows the same events.
  responses['/lens/info'] = Object.assign({}, info, { features: ['writes'] });
  let app;
  try {
    app = createApp({ subtitles: true });
    app.elementFor('subtitles-words').checked = true;
    app.elementFor('subtitles-count').value = '4';
    await app.api.init();
  } finally {
    responses['/lens/info'] = info;
  }
  const api = app.api;
  const subtitles = app.subtitles;
  check(subtitles && subtitles.pick, 'subtitles.js does not expose window.tensorlensSubtitles');
  if (!subtitles) return;
  check(api.hasFeature('writes') && !api.hasFeature('patch'), 'the model\'s features are not read');

  api.onLensEvent({ type: 'request_start', request_id: 'req-1', prompt: [] });
  api.onLensEvent(tokenEvent(0, 48, 'prompt'));
  api.onLensEvent(tokenEvent(1, 48, 'generated'));
  app.runFrames();
  api.onLensEvent({ type: 'request_end', request_id: 'req-1', generated_tokens: 1, generation_seconds: 0.1, finish_reason: 'length' });
  api.selectCell(0, 3);
  app.runFrames();

  const column = api.state.columns[0];
  const words = subtitles.pick(column, { count: 4, part: 'both', wordsOnly: true });
  check(words.length === 4, `expected 4 writes, got ${words.length}`);
  check(words.every((write) => subtitles.wordLike(write.token.text)), 'a write that is no word was kept');
  check(
    words.every((write, index) => index === 0 || words[index - 1].visit <= write.visit),
    'the writes are not in the order they were made'
  );
  // The same word written by every layer is one entry, at the layer where it stood out most.
  const france = subtitles.pick(column, { count: 4, part: 'attn', wordsOnly: true });
  check(france.length === 1 && france[0].visits.length === 48, 'a word written by 48 layers is not one entry');
  check(
    france.length === 1 && france[0].token.text === ' France' && france[0].visit === 47,
    'the entry is not the word behind the strongest write'
  );
  const next = words.filter((write) => write.token.text === ' next');
  check(next.length === 1 && next[0].visit === 47 && next[0].visits.length === 24, 'the token that came next is not one entry');
  // Without the filter the strongest token of a write is shown whatever it is; one sublayer can be left out.
  const all = subtitles.pick(column, { count: 2, part: 'attn', wordsOnly: false });
  check(all.length === 1 && all[0].token.text === '\n\n' && all[0].part === 'attn', 'the raw attention writes are wrong');
  const mlp = subtitles.pick(column, { count: 8, part: 'mlp', wordsOnly: true });
  check(mlp.length === 8 && mlp.every((write) => write.part === 'mlp'), 'the MLP filter let attention through');
  check(subtitles.pick({ visits: traces(4).map((trace) => Object.assign(trace, { attn_writes: [], mlp_writes: [] })) }, {}).length === 0,
    'a request without the write lens produced words');

  // The write that named the token that came next is shown too, even where a write raised other tokens more
  // and even if it is no word; not twice when it is already one of the words.
  const named = subtitles.pick(column, { count: 2, part: 'both', wordsOnly: true, next: 3005 });
  const gold = named.filter((write) => write.next);
  check(named.length === 3 && gold.length === 1, `expected two words and the token that came next, got ${named.length}`);
  check(
    gold.length === 1 && gold[0].token.id === 3005 && gold[0].visit === 5 && gold[0].part === 'attn',
    'the write that named the token that came next is not the one shown'
  );
  const already = subtitles.pick(column, { count: 4, part: 'both', wordsOnly: true, next: 900 });
  check(already.length === 4 && !already.some((write) => write.next), 'the token that came next is shown twice');
  check(
    subtitles.pick(column, { count: 2, part: 'mlp', wordsOnly: true, next: 3005 }).length === 2,
    'a write of a sublayer that is left out was shown'
  );

  // Digging: every layer of a token, with all the tokens of each of its writes.
  const dug = subtitles.layers(column, { part: 'both', wordsOnly: true });
  check(dug.length === 48, `expected 48 layers of the token, got ${dug.length}`);
  check(
    dug.every((row, visit) => row.visit === visit && row.attn.length === 1 && row.attn[0].token.text === ' France' && row.mlp.length === 1),
    'the layers of a token do not hold the words of each write'
  );
  const raw = subtitles.layers(column, { part: 'attn', wordsOnly: false });
  check(
    raw.every((row) => row.attn.length === 2 && row.attn[0].token.text === '\n\n' && row.mlp.length === 0),
    'the layers of a token, unfiltered and for attention only, are wrong'
  );
  check(subtitles.layers(null).length === 0, 'a token that was not traced has layers');
  // The layers stay shut until a click in the panel opens them; then they follow the pinned token.
  const pane = app.elementFor('subtitles-dig');
  const body = app.elementFor('subtitles-body');
  check(subtitles.state.dig === false && pane.hidden === true, 'the layers of a token are open before anything was chosen');
  subtitles.state.dig = true;
  subtitles.update('select');
  check(pane.hidden === false && body.className === 'sub-body dig', 'the layers of the pinned token did not open');
  api.onLensEvent({ type: 'request_start', request_id: 'req-2', prompt: [] });
  app.runFrames();
  check(pane.hidden === true && body.className === 'sub-body', 'the layers stayed open with no token pinned');

  for (const [text, expected] of [[' Paris', true], ['42', true], ['\n\n', false], ['<|endoftext|>', false], ['\uFFFD', false], [')?', false], ['ça', true]]) {
    check(subtitles.wordLike(text) === expected, `wordLike(${JSON.stringify(text)}) is not ${expected}`);
  }
}

async function main() {
  try {
    await checkGridDraws();
    await checkSubtitles();
    await checkStreamPayloads();
    await checkChosenToken();
    await checkKeyHandling();
    checkParameters();
    checkThreeD();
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
