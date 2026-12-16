// Records the dashboard GIFs in docs/ from a running engine, by driving a headless Chromium over the
// DevTools protocol. Needs Node 22+, ffmpeg, and a Chromium binary; nothing is installed.
//
//     CHROME=/path/to/chrome-headless-shell node tools/demos/record_dashboard.mjs [lens|interventions] ...
//
// TENSORLENS_URL (default http://127.0.0.1:8090) is the engine to record. The recording changes the
// engine's interventions and clears them when it ends.

import { spawn, execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const URL_BASE = process.env.TENSORLENS_URL || 'http://127.0.0.1:8090';
const CHROME = process.env.CHROME;
const PORT = 9377;
const WIDTH = 1500;
const HEIGHT = 1400;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

if (!CHROME) {
  console.error('set CHROME to a Chromium binary');
  process.exit(2);
}

class Browser {
  async start() {
    this.profile = mkdtempSync(join(tmpdir(), 'tl-demo-'));
    this.process = spawn(CHROME, [
      `--remote-debugging-port=${PORT}`, `--user-data-dir=${this.profile}`, '--headless=new',
      '--hide-scrollbars', '--force-color-profile=srgb', `--window-size=${WIDTH},${HEIGHT}`,
      // The 3D view needs WebGL: on a Mac the GPU draws it (Metal); elsewhere the browser draws it in software,
      // which is about ten times slower and gives fewer frames.
      ...(process.platform === 'darwin' ? ['--use-angle=metal', '--enable-gpu'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']),
      'about:blank',
    ], { stdio: 'ignore' });
    let target;
    for (let attempt = 0; attempt < 100 && !target; attempt++) {
      await sleep(100);
      try {
        const targets = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
        target = targets.find((entry) => entry.type === 'page');
      } catch { /* not up yet */ }
    }
    if (!target) throw new Error('the browser did not start');
    this.socket = new WebSocket(target.webSocketDebuggerUrl);
    this.pending = new Map();
    this.next = 1;
    await new Promise((resolve, reject) => {
      this.socket.onopen = resolve;
      this.socket.onerror = reject;
    });
    this.socket.onmessage = (message) => {
      const reply = JSON.parse(message.data);
      const waiter = this.pending.get(reply.id);
      if (!waiter) return;
      this.pending.delete(reply.id);
      if (reply.error) waiter.reject(new Error(reply.error.message));
      else waiter.resolve(reply.result);
    };
    await this.send('Page.enable');
    await this.send('Runtime.enable');
    await this.send('Emulation.setDeviceMetricsOverride', {
      width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false,
    });
  }

  send(method, params = {}) {
    const id = this.next++;
    this.socket.send(JSON.stringify({ id, method, params }));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject }));
  }

  /** Run an expression in the page and return its value. */
  async run(expression) {
    const reply = await this.send('Runtime.evaluate', {
      expression, awaitPromise: true, returnByValue: true,
    });
    if (reply.exceptionDetails) {
      throw new Error(reply.exceptionDetails.exception?.description || reply.exceptionDetails.text);
    }
    return reply.result.value;
  }

  async stop() {
    this.socket?.close();
    this.process?.kill();
    await sleep(200);
    rmSync(this.profile, { recursive: true, force: true });
  }
}

/** A recording of one region of the page. */
class Recording {
  constructor(browser, name, width = WIDTH) {
    this.browser = browser;
    this.name = name;
    this.width = width;
    this.frames = [];
    this.folder = mkdtempSync(join(tmpdir(), `tl-${name}-`));
    this.running = false;
    this.skipped = 0;
  }

  /** Stop taking frames, for a wait nobody wants to watch; `resume` goes on as if no time had passed. */
  async pause() {
    this.running = false;
    await this.loop;
    this.pausedAt = Date.now();
  }

  resume() {
    this.skipped += Date.now() - this.pausedAt;
    this.start();
  }

  /** Record the page from the top of `first` to the bottom of `last` (CSS selectors). */
  async region(first, last, extra = 0) {
    this.clip = await this.browser.run(`(() => {
      const a = document.querySelector(${JSON.stringify(first)}).getBoundingClientRect();
      const b = document.querySelector(${JSON.stringify(last)}).getBoundingClientRect();
      const top = Math.floor(a.top + scrollY) - 8;
      return { x: 0, y: top, width: ${this.width}, height: Math.ceil(b.bottom + scrollY) + 10 + ${extra} - top, scale: 1 };
    })()`);
  }

  /** What the recording shows from here on: printed, not drawn on the page, so a run can be followed. */
  async caption(text) {
    console.log(`  ${this.name}: ${text}`);
  }

  start() {
    this.running = true;
    this.loop = (async () => {
      while (this.running) {
        const began = Date.now();
        const shot = await this.browser.send('Page.captureScreenshot', {
          format: 'png', clip: this.clip, captureBeyondViewport: true,
        });
        const file = join(this.folder, `${String(this.frames.length).padStart(5, '0')}.png`);
        writeFileSync(file, Buffer.from(shot.data, 'base64'));
        this.frames.push({ file, at: began - this.skipped });
        await sleep(Math.max(0, 100 - (Date.now() - began)));
      }
    })();
  }

  async finish(width) {
    this.running = false;
    await this.loop;
    const end = Date.now() - this.skipped;
    let list = '';
    this.frames.forEach((frame, index) => {
      const until = index + 1 < this.frames.length ? this.frames[index + 1].at : end;
      list += `file '${frame.file}'\nduration ${Math.max(0.02, (until - frame.at) / 1000).toFixed(3)}\n`;
    });
    list += `file '${this.frames[this.frames.length - 1].file}'\n`;
    const concat = join(this.folder, 'frames.txt');
    writeFileSync(concat, list);
    mkdirSync(join(ROOT, 'docs'), { recursive: true });
    const out = join(ROOT, 'docs', `${this.name}.gif`);
    execFileSync('ffmpeg', [
      '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', concat, '-vf',
      `fps=10,scale=${width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];` +
        '[b][p]paletteuse=dither=none:diff_mode=rectangle',
      out,
    ]);
    rmSync(this.folder, { recursive: true, force: true });
    console.log(`${out}: ${this.frames.length} frames`);
  }
}

// ---------------------------------------------------------------------------------------------------
// Driving the dashboard
// ---------------------------------------------------------------------------------------------------

const set = (id, value) => `(() => {
  const element = document.getElementById(${JSON.stringify(id)});
  if (element.type === 'checkbox') { if (element.checked !== ${JSON.stringify(value)}) element.click(); return; }
  element.value = ${JSON.stringify(value)};
  element.dispatchEvent(new Event('input', { bubbles: true }));
  element.dispatchEvent(new Event('change', { bubbles: true }));
})()`;

async function typeInto(browser, id, text) {
  await browser.run(set(id, ''));
  for (let end = 1; end <= text.length; end += 2) {
    await browser.run(set(id, text.slice(0, end + 1)));
    await sleep(25);
  }
  await browser.run(set(id, text));
}

async function generate(browser) {
  await browser.run(`document.getElementById('generate').click()`);
  await sleep(200);
  for (let waited = 0; waited < 120000; waited += 100) {
    if (await browser.run(`document.getElementById('generate').disabled === false`)) return;
    await sleep(100);
  }
  throw new Error('the request did not finish');
}

const submit = (form) => `document.getElementById(${JSON.stringify(form)}).requestSubmit()`;
const hide = (selector, hidden) =>
  `document.querySelectorAll(${JSON.stringify(selector)}).forEach((e) => { e.style.display = ${hidden ? "'none'" : "''"}; })`;

/** Move the pointer over the cell of `position` and `visit` in the token flow. */
async function hover(browser, position, visit) {
  const point = await browser.run(`(() => {
    const flow = document.getElementById('flow');
    const box = flow.getBoundingClientRect();
    const grid = flow.dataset;
    return {
      x: box.left + Number(grid.left) + (${position} + 0.5) * Number(grid.cellW),
      y: box.top + Number(grid.header) + (${visit} + 0.5) * Number(grid.cellH),
    };
  })()`);
  await browser.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: point.x, y: point.y });
}

async function open(browser) {
  await browser.send('Page.navigate', { url: URL_BASE + '/' });
  await sleep(300);
  // Room for the whole grid from the first frame, so the recorded region never changes size.
  await browser.run(`document.getElementById('flow-wrap').style.minHeight = '826px'`);
  for (let waited = 0; waited < 20000; waited += 100) {
    await sleep(100);
    const ready = await browser.run(
      `document.getElementById('conn')?.textContent === 'live' && document.querySelectorAll('#ss-layer option').length > 0`,
    ).catch(() => false);
    if (ready) return;
  }
  throw new Error('the dashboard did not connect');
}

const scenes = {
  // Tokens flowing through the visits, then the lens of single cells.
  async lens(browser) {
    await open(browser);
    const recording = new Recording(browser, 'lens');
    await browser.run(set('max-tokens', '40'));
    await browser.run(set('colour-mode', 'agreement'));
    await browser.run(set('prompt', ''));
    await browser.run(`(() => {
      window.demoTokens = [];
      const feed = new WebSocket(location.origin.replace('http', 'ws') + '/lens/ws');
      feed.onmessage = (message) => {
        const event = JSON.parse(message.data);
        if (event.type === 'request_start') window.demoTokens = [];
        if (event.type === 'token') {
          window.demoTokens.push({
            position: event.position, text: event.token.text, generated: event.phase === 'generated',
          });
        }
      };
    })()`);
    await browser.run(hide('#model3d-panel', true));
    await recording.region('.panel', '#flow-wrap');
    await recording.caption('Ask something. Every token is traced through all 48 layer visits while it is generated.');
    recording.start();
    await sleep(600);
    await typeInto(browser, 'prompt', 'What is the capital of France?');
    await sleep(500);
    await generate(browser);
    await sleep(900);
    await recording.caption('Columns are tokens, rows are layer visits. Colour: the lens already agrees with the final answer.');
    await sleep(2600);
    await recording.caption('Point at a cell: what the model would say if it stopped at that visit, and which experts ran.');
    // The position just before the answer's first " Paris": the cell column where the model decides.
    const position = await browser.run(`(() => {
      const index = window.demoTokens.findIndex((t, i) => t.generated && t.text.trim() === 'Paris' && i > 0);
      return index > 0 ? window.demoTokens[index - 1].position : window.demoTokens.length - 2;
    })()`);
    for (const visit of [5, 17, 24, 29, 36, 41, 44, 47]) {
      await hover(browser, position, visit);
      await sleep(1100);
    }
    await sleep(900);
    await recording.finish(1000);
  },

  // Steering, then fewer loop passes, then back.
  async interventions(browser) {
    await open(browser);
    await browser.run(`fetch('/lens/interventions', { method: 'DELETE' })`);
    await browser.run(hide('main > .stack', true));
    await browser.run(hide('#stream-panel', true));
    await browser.run(hide('#neuron-panel', true));
    await browser.run(set('raw-mode', true));
    await browser.run(set('max-tokens', '14'));
    await browser.run(set('prompt', 'The capital of France is'));
    await browser.run(set('colour-mode', 'intervened'));
    const recording = new Recording(browser, 'interventions');
    await browser.run(hide('#model3d-panel', true));
    await recording.region('.panel', '#form-loop');
    await recording.caption('The model as published.');
    recording.start();
    await sleep(500);
    await generate(browser);
    await sleep(1800);

    await recording.caption('Steer the residual stream entering layer 20 towards the token " London".');
    await browser.run(set('st-layer', '20'));
    await typeInto(browser, 'st-text', ' London');
    await browser.run(set('st-scale', '16'));
    await sleep(700);
    await browser.run(submit('form-steer'));
    await sleep(900);
    await generate(browser);
    await recording.caption('Same weights, same prompt. The lit row is where the intervention acts.');
    await sleep(3000);

    await recording.caption('Remove it, and run the looped core once instead of three times.');
    await browser.run(`document.getElementById('clear-interventions').click()`);
    await sleep(700);
    await browser.run(set('loop-passes', '1'));
    await browser.run(submit('form-loop'));
    await sleep(900);
    await generate(browser);
    await recording.caption('24 layer visits instead of 48, and it still answers.');
    await sleep(3000);

    await recording.caption('Clear everything: the original tokens come back.');
    await browser.run(`document.getElementById('clear-interventions').click()`);
    await sleep(800);
    await generate(browser);
    await sleep(2200);
    await recording.finish(1000);
  },
};

// The Pythia recordings need the engine serving pythia-1.4b (CPU): `--model pythia-1.4b`.

// The other two views of one request: the stream, then the neurons of one cell and one neuron followed.
scenes.views = async (browser) => {
  await open(browser);
  await browser.run(`fetch('/lens/interventions', { method: 'DELETE' })`);
  await browser.run(`document.getElementById('flow-wrap').style.minHeight = ''`);
  await browser.run(set('max-tokens', '6'));
  await browser.run(set('prompt', 'The capital of France is'));
  // The grid and the 3D view have their own recordings; without them the stream sits right under the prompt.
  await browser.run(hide('section.panel[data-guide="flow"]', true));
  await browser.run(hide('#model3d-panel', true));
  await browser.run(hide('#neuron-panel', true));
  for (const panel of ['#attention-panel', '#features-panel', '#attribution-panel', '#patch-panel', '#path-panel', '#capture-panel', '#params-panel']) {
    await browser.run(hide(panel, true));
  }
  await browser.run(hide('main > .grid-2', true));
  // Events are made in the page: a real pointer event sent while a frame is being captured can land elsewhere.
  const point = (selector, x, y, click) => browser.run(`(() => {
    const target = document.querySelector(${JSON.stringify(selector)});
    const box = target.getBoundingClientRect();
    const at = { clientX: box.left + ${x}, clientY: box.top + ${y}, bubbles: true };
    target.dispatchEvent(new MouseEvent('mousemove', at));
    if (${click}) target.dispatchEvent(new MouseEvent('click', at));
  })()`);
  const recording = new Recording(browser, 'views');
  await recording.region('.panel', '#stream-panel', 560);
  await browser.run(`document.getElementById('neuron-wrap').style.maxHeight = '420px'`);
  await recording.caption('The stream: one token flowing through the 24 layers. Attention above, the MLP below.');
  recording.start();
  await generate(browser);
  await pin(browser, 4, 23);
  await sleep(3200);
  await recording.caption('Circles grow where a layer writes more. The stream lights up once the answer is decided.');
  const node = (visit) => browser.run(`(() => {
    const canvas = document.getElementById('stream-canvas');
    const count = window.tensorlens.state.columns[4].visits.length;
    const step = Math.max(26, (canvas.parentElement.clientWidth - 124) / count);
    return { x: 96 + (${visit} + 0.5) * step, y: 216 };
  })()`);
  for (const visit of [22, 15, 8]) {
    const at = await node(visit);
    await point('#stream-canvas', at.x, at.y, false);
    await sleep(1500);
  }
  await recording.caption('The neurons: each column is one neuron, each row a layer, for that token. Teal positive, pink negative.');
  await browser.run(hide('#stream-panel', true));
  await browser.run(hide('#neuron-panel', false));
  await sleep(3200);
  await recording.caption('Click a neuron to follow it through all 24 layers. It can be ablated, doubled or flipped.');
  await point('#neuron-canvas', 215 + 7 * 14 + 7, 18 + 6 * 17 + 10, true);
  await sleep(4200);
  await recording.caption('Or look at one layer: every dimension of its activation is a circle.');
  await browser.run(set('neuron-order', 'strength'));
  await sleep(3000);
  await browser.run(`fetch('/lens/interventions', { method: 'DELETE' })`);
  await recording.finish(1000);
};

// The model in 3D: a token travelling through the layers, a plate pointed at, the camera turned, the inspector.
scenes.model3d = async (browser) => {
  await open(browser);
  await browser.run(`fetch('/lens/interventions', { method: 'DELETE' })`);
  await browser.run(`document.getElementById('flow-wrap').style.minHeight = ''`);
  await browser.run(hide('section.panel[data-guide="flow"]', true));
  await browser.run(hide('main > :not(:first-child):not(#model3d-panel)', true));
  await browser.run(set('max-tokens', '6'));
  await browser.run(set('prompt', ''));
  const recording = new Recording(browser, 'model3d');
  // Room for the answer and the row of token chips, which only fill in once the tokens arrive.
  await recording.region('.panel', '#model3d-panel', 100);
  await recording.caption('Pythia-1.4b in 3D: each token travels left to right, through its embedding and 24 layers to the output head.');
  recording.start();
  await sleep(500);
  await typeInto(browser, 'prompt', 'The capital of France is');
  await sleep(300);
  await generate(browser);
  // Follow " is", the token where the model decides what comes next.
  await browser.run(`document.querySelectorAll('#m3-tokens .chip')[4].click()`);
  await recording.caption('A plate lights up as the token reaches it: the more a layer wrote, the more of its dots are lit.');
  await sleep(2800);
  // Stop on the output head of " is".
  await browser.run(`(() => {
    const scrub = document.getElementById('m3-scrub');
    const steps = window.tensorlens.state.columns[4].visits.length + 2;
    scrub.value = String(4 * steps + steps - 1);
    scrub.dispatchEvent(new Event('input', { bubbles: true }));
    scrub.dispatchEvent(new Event('change', { bubbles: true }));
  })()`);
  await recording.caption('Under each plate, the lens: what the model would say if it stopped there. At the end, the next token.');
  await sleep(3800);
  await recording.caption('Point at a plate: what its attention (top) or MLP (bottom) wrote, and its lens.');
  const plate = (visit, y) => browser.run(`(() => {
    const canvas = document.getElementById('m3-canvas');
    const box = canvas.getBoundingClientRect();
    const at = window.tensorlens3d.screenPoint(${visit}, ${y}, 0);
    return { x: box.left + at[0], y: box.top + at[1] };
  })()`);
  const pointer = (type, at, buttons) => browser.run(`document.getElementById('m3-canvas').dispatchEvent(new PointerEvent(${JSON.stringify(type)}, {
    clientX: ${at.x}, clientY: ${at.y}, button: 0, buttons: ${buttons}, pointerId: 7, bubbles: true }))`);
  await pointer('pointermove', await plate(15, 0.9), 0);
  await sleep(2600);
  await pointer('pointermove', await plate(19, -0.7), 0);
  await sleep(2600);
  await recording.caption('Drag to turn it, scroll to come closer, double-click a plate to fly to it.');
  const start = await plate(11, -2.4);
  await pointer('pointerdown', start, 1);
  for (let step = 1; step <= 24; step += 1) {
    await pointer('pointermove', { x: start.x + step * 9, y: start.y - step * 3 }, 1);
    await sleep(60);
  }
  await pointer('pointerup', { x: start.x + 216, y: start.y - 72 }, 0);
  await sleep(1400);
  await browser.run(`document.querySelector('[data-m3="reset"]').click()`);
  await sleep(1600);
  await recording.caption('The inspector: what each layer wrote for this token, the lens where it is, and the next-token odds.');
  for (const visit of [8, 15, 21]) {
    await browser.run(`(() => {
      const wave = document.getElementById('ins-wave');
      const box = wave.getBoundingClientRect();
      const count = window.tensorlens.state.columns[4].visits.length;
      wave.dispatchEvent(new MouseEvent('click', { clientX: box.left + ((${visit} + 0.5) / count) * box.width, clientY: box.top + 10, bubbles: true }));
    })()`);
    await sleep(1700);
  }
  await recording.caption('Play on: " Paris" goes through the same way.');
  await browser.run(`document.getElementById('m3-play').click()`);
  await sleep(5200);
  await recording.finish(1200);
};

// Subtitles: the words each layer wrote into a token's stream, appearing as the tokens pass, then every layer
// of one token.
scenes.subtitles = async (browser) => {
  // A narrower page than the other recordings, so that the words stay readable at the size of the GIF.
  const width = 1280;
  await browser.send('Emulation.setDeviceMetricsOverride', { width, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  // The first request that reads the writes measures every sublayer's usual write, which takes seconds.
  await fetch(URL_BASE + '/v1/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ prompt: 'Hello', max_tokens: 1, lens: { writes: 1 } }),
  });
  await open(browser);
  await browser.run(`fetch('/lens/interventions', { method: 'DELETE' })`);
  await browser.run(`document.getElementById('flow-wrap').style.minHeight = ''`);
  await browser.run(hide('main > :not(:first-child):not(#subtitles-panel)', true));
  // Room for every row and every layer from the first frame, so the recorded region never changes size.
  await browser.run(`(() => {
    document.getElementById('subtitles-body').style.minHeight = '880px';
    document.getElementById('subtitles-list').style.maxHeight = 'none';
    document.getElementById('subtitles-dig').style.maxHeight = 'none';
  })()`);
  await browser.run(set('max-tokens', '6'));
  await browser.run(set('prompt', ''));
  const recording = new Recording(browser, 'subtitles', width);
  await recording.region('.panel', '#subtitles-panel');
  await recording.caption('One row per token: the words its layers wrote into it, blue from attention, violet from the MLP.');
  recording.start();
  await sleep(500);
  await typeInto(browser, 'prompt', 'The Louvre is in the city of');
  await sleep(300);
  await generate(browser);
  await sleep(3000);
  await recording.caption('Click a token to dig: every layer of it opens beside the rows, with all the words each write raised.');
  /** Click the token of row `row`. */
  const token = (row) => browser.run(
    `document.querySelectorAll('#subtitles-list .sub-row')[${row}].querySelector('.sub-token').click()`,
  );
  /** In the layers of the open token, click the word starting with `text` at `layer`. */
  const layerWord = (layer, text) => browser.run(`(() => {
    const line = [...document.querySelectorAll('#subtitles-dig .dig-row')]
      .find((row) => row.querySelector('.dig-layer')?.textContent === ${JSON.stringify(String(layer))});
    const chips = [...line.querySelectorAll('button.sub-word')];
    (chips.find((chip) => chip.textContent.replace(/^·/, '').startsWith(${JSON.stringify(text)})) || line.querySelector('.dig-layer')).click();
  })()`);
  // " is": " Paris" is written here, by attention in layer 19, before the model has said it.
  await token(3);
  await sleep(4200);
  await recording.caption('A word pins its layer. Another token then shows the same layer of its own.');
  await layerWord(19, 'Paris');
  await sleep(2800);
  await token(7);
  await sleep(4000);
  await recording.finish(1000);
  await browser.send('Emulation.setDeviceMetricsOverride', { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
};

/** Pin the cell of `position` and `visit`, as a click on the grid does. */
const pin = (browser, position, visit) => browser.run(`window.tensorlens.selectCell(${position}, ${visit})`);

// A small research model: the lens through its 24 layers, and what it finally says.
scenes['pythia-lens'] = async (browser) => {
  await open(browser);
  await browser.run(`fetch('/lens/interventions', { method: 'DELETE' })`);
  await browser.run(`document.getElementById('flow-wrap').style.minHeight = '470px'`);
  await browser.run(hide('#stream-panel', true));
  await browser.run(hide('#neuron-panel', true));
  await browser.run(hide('#attention-panel', true));
  await browser.run(hide('#patch-panel', true));
  await browser.run(hide('#attribution-panel', true));
  await browser.run(hide('#model3d-panel', true));
  await browser.run(hide('#features-panel', true));
  await browser.run(hide('#path-panel', true));
  await browser.run(hide('#capture-panel', true));
  await browser.run(hide('#params-panel', true));
  await browser.run(hide('main > .grid-2', true));
  await browser.run(hide('main > .stack > section.panel:not(:first-child)', true));
  await browser.run(set('max-tokens', '8'));
  await browser.run(set('colour-mode', 'agreement'));
  await browser.run(set('prompt', ''));
  const recording = new Recording(browser, 'pythia-lens');
  await recording.region('.panel', '#flow-wrap', 620);
  await recording.caption('Pythia-1.4b on the CPU. It has no chat format: it continues the text.');
  recording.start();
  await sleep(500);
  await typeInto(browser, 'prompt', 'The capital of France is');
  await sleep(400);
  await generate(browser);
  await sleep(1500);
  await recording.caption('Pin " is" at layer 12: read this early, the state says nothing about Paris yet.');
  await pin(browser, 4, 12);
  await sleep(3200);
  await recording.caption('Layer 18: " Paris" leads the lens. The output choices below it never change: they are what the model says.');
  await pin(browser, 4, 18);
  await sleep(3800);
  await recording.caption('Layer 23, the last: the lens has lost " Paris" again, and the last layer brings it back.');
  await pin(browser, 4, 23);
  await sleep(4200);
  await recording.finish(1000);
};

// Attention patterns and a patching sweep: where the model looks, and which activations carry the answer.
scenes.circuits = async (browser) => {
  await open(browser);
  await browser.run(`fetch('/lens/interventions', { method: 'DELETE' })`);
  await browser.run(`document.getElementById('flow-wrap').style.minHeight = ''`);
  await browser.run(set('max-tokens', '1'));
  await browser.run(set('prompt', 'The capital of France is'));
  await generate(browser);
  await pin(browser, 4, 15);
  await sleep(1200);
  await browser.run(hide('section.panel[data-guide="flow"]', true));
  await browser.run(hide('#stream-panel', true));
  await browser.run(hide('#neuron-panel', true));
  await browser.run(hide('main > .grid-2', true));
  await browser.run(hide('#model3d-panel', true));
  await browser.run(hide('#features-panel', true));
  await browser.run(hide('#attribution-panel', true));
  await browser.run(hide('#path-panel', true));
  await browser.run(hide('#capture-panel', true));
  // The whole grid in the frame: 24 layers are taller than the panel's own scrolling box.
  await browser.run(`document.getElementById('patch-wrap').style.maxHeight = 'none'`);
  const recording = new Recording(browser, 'circuits');
  await recording.region('#attention-panel', '#patch-panel', 670);
  await recording.caption('Attention: what " is" read in layer 15, head by head. Head 7 reads " France".');
  recording.start();
  await sleep(4000);
  await recording.caption('Patching: put one activation of "…France is" into "…Italy is". Does the answer follow?');
  await sleep(1200);
  await browser.run(submit('patch-form'));
  for (let waited = 0; waited < 60000; waited += 250) {
    if (await browser.run(`!document.getElementById('patch-wrap').hidden`)) break;
    await sleep(250);
  }
  await recording.caption('First an estimate from one backward pass, on screen while the exact sweep runs.');
  await sleep(2800);
  const began = Date.now();
  await recording.pause();
  for (let waited = 0; waited < 600000; waited += 250) {
    if (await browser.run(`document.getElementById('patch-method').value === 'exact'`)) break;
    await sleep(250);
  }
  const seconds = Math.round((Date.now() - began) / 1000 / 5) * 5;
  await recording.caption(`${seconds} seconds later (cut), exact: the country sits on its own token until layer 15, then moves to the last.`);
  recording.resume();
  await sleep(5200);
  await recording.caption('By head: one head, 7 in layer 15, closes 44% of the gap between " Rome" and " Paris".');
  await browser.run(set('patch-site', 'head'));
  await sleep(5200);
  await recording.finish(1000);
};

// Not a recording: one still of the whole page with a cell pinned, to check the layout (SNAPSHOT=path).
scenes.snapshot = async (browser) => {
  await open(browser);
  await browser.run(set('max-tokens', '24'));
  await browser.run(set('prompt', 'What is the capital of France?'));
  await generate(browser);
  await sleep(500);
  await hover(browser, 20, 3);
  const point = await browser.run(`(() => {
    const flow = document.getElementById('flow');
    const box = flow.getBoundingClientRect();
    const grid = flow.dataset;
    return { x: box.left + Number(grid.left) + 20.5 * Number(grid.cellW), y: box.top + Number(grid.header) + 3.5 * Number(grid.cellH) };
  })()`);
  for (const type of ['mousePressed', 'mouseReleased']) {
    await browser.send('Input.dispatchMouseEvent', { type, x: point.x, y: point.y, button: 'left', clickCount: 1 });
  }
  await sleep(800);
  if (process.env.TIP) {
    // Point at the nth quick tip, to see its box.
    const at = await browser.run(`(() => {
      const tip = document.querySelectorAll('.tip')[${Number(process.env.TIP)}];
      tip.scrollIntoView({ block: 'center' });
      const box = tip.getBoundingClientRect();
      return { x: box.left + box.width / 2, y: box.top + box.height / 2 };
    })()`);
    await browser.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: at.x, y: at.y });
    await sleep(300);
  }
  if (process.env.NEURON) {
    // Follow one neuron of the layer grid: column NEURON, in the fourth row.
    await browser.run(`(() => {
      const target = document.getElementById('neuron-canvas');
      const box = target.getBoundingClientRect();
      const at = { clientX: box.left + 215 + ${Number(process.env.NEURON)} * 14 + 7, clientY: box.top + 18 + 3 * 17 + 10, bubbles: true };
      target.dispatchEvent(new MouseEvent('click', at));
    })()`);
    await sleep(3500);
  }
  const shot = await browser.send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: !process.env.TIP });
  const { writeFileSync } = await import('node:fs');
  writeFileSync(process.env.SNAPSHOT || 'snapshot.png', Buffer.from(shot.data, 'base64'));
};

const wanted = process.argv.slice(2).length
  ? process.argv.slice(2)
  : Object.keys(scenes).filter((name) => name !== 'snapshot');
const browser = new Browser();
try {
  await browser.start();
  for (const name of wanted) {
    if (!scenes[name]) throw new Error(`no scene ${name}`);
    await scenes[name](browser);
  }
} finally {
  await fetch(URL_BASE + '/lens/interventions', { method: 'DELETE' }).catch(() => {});
  await browser.stop();
}
