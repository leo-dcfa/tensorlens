// TensorLens dashboard, the other ways of looking: the stream view (one token as circles the data flows
// through) and the neurons view (one activation as a field of circles, and one neuron through the layers).
// Plain JavaScript like app.js, which this file leans on through window.tensorlens.

(function () {
  'use strict';

  const app = window.tensorlens;
  const tabs = document.getElementById('view-tabs');
  if (!app || !tabs || !app.apiJson) return;

  const S = app.state;
  const VIEW_STORAGE = 'tensorlens.view';
  const TEAL = '#5eead4';
  const VIOLET = '#a78bfa';
  const AMBER = '#f5c542';
  const ORANGE = '#f97848';
  const MUTED = '#8792a4';

  const el = {
    flowWrap: document.getElementById('flow-wrap'),
    gridOnly: document.querySelectorAll('.grid-only'),
    stream: document.getElementById('view-stream'),
    streamTokens: document.getElementById('stream-tokens'),
    streamWrap: document.getElementById('stream-wrap'),
    streamCanvas: document.getElementById('stream-canvas'),
    neurons: document.getElementById('view-neurons'),
    neuronTitle: document.getElementById('neuron-title'),
    neuronSite: document.getElementById('neuron-site'),
    neuronOrder: document.getElementById('neuron-order'),
    neuronWrap: document.getElementById('neuron-wrap'),
    neuronCanvas: document.getElementById('neuron-canvas'),
    neuronDetail: document.getElementById('neuron-detail'),
    seriesTitle: document.getElementById('series-title'),
    seriesCanvas: document.getElementById('series-canvas'),
    seriesActions: document.getElementById('series-actions'),
    tip: document.getElementById('view-tip'),
  };

  const V = {
    view: 'grid',
    /// The token the stream shows; null follows the newest one.
    streamPos: null,
    streamNodes: [],
    streamHover: null,
    frame: 0,
    chips: 0,
    /// Activation vectors of the current request: "position:visit:site" -> Float32Array.
    vectors: new Map(),
    neuron: { key: null, values: null, order: null, cell: 0, cols: 0, scale: 1, dim: null, series: null, token: 0 },
    seriesPoints: [],
  };

  // -------------------------------------------------------------------------------------------
  // Shared pieces
  // -------------------------------------------------------------------------------------------

  function sized(canvas, width, height) {
    const ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      canvas.style.width = width + 'px';
      canvas.style.height = height + 'px';
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return ctx;
  }

  function showTip(event, text) {
    el.tip.textContent = text;
    el.tip.hidden = false;
    const size = el.tip.getBoundingClientRect();
    const left = Math.min(event.clientX + 16, window.innerWidth - size.width - 8);
    const below = event.clientY + 18;
    const top = below + size.height > window.innerHeight - 8 ? event.clientY - size.height - 12 : below;
    el.tip.style.left = Math.max(8, left) + 'px';
    el.tip.style.top = Math.max(8, top) + 'px';
  }

  function hideTip() {
    el.tip.hidden = true;
  }

  function pointer(canvas, event) {
    const box = canvas.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  }

  function lastTraced() {
    for (let index = S.columns.length - 1; index >= 0; index -= 1) {
      const column = S.columns[index];
      if (column && column.visits && column.visits.length) return index;
    }
    return null;
  }

  /// The stage bands behind a row of visits: [{from, to, label}].
  function bands(column, count) {
    const out = [];
    for (let visit = 0; visit < count; visit += 1) {
      const label = app.visitLabel(app.visitInfo(column, visit));
      const last = out[out.length - 1];
      if (last && last.label === label) last.to = visit;
      else out.push({ from: visit, to: visit, label: label });
    }
    return out;
  }

  // -------------------------------------------------------------------------------------------
  // Switching views
  // -------------------------------------------------------------------------------------------

  function setView(view) {
    V.view = view;
    try {
      window.localStorage.setItem(VIEW_STORAGE, view);
    } catch (error) {
      // Private windows may refuse storage; the view still switches.
    }
    for (const button of tabs.querySelectorAll('button')) {
      button.classList.toggle('on', button.dataset.view === view);
    }
    el.flowWrap.hidden = view !== 'grid';
    for (const item of el.gridOnly) item.hidden = view !== 'grid';
    el.stream.hidden = view !== 'stream';
    el.neurons.hidden = view !== 'neurons';
    hideTip();
    if (view === 'grid') app.redraw();
    if (view === 'stream') {
      renderChips(true);
      startStream();
    }
    if (view === 'neurons') loadNeurons();
  }

  // -------------------------------------------------------------------------------------------
  // The stream: one token, left to right through the visits
  // -------------------------------------------------------------------------------------------

  function streamPosition() {
    if (V.streamPos !== null && S.columns[V.streamPos] && S.columns[V.streamPos].visits.length) return V.streamPos;
    return lastTraced();
  }

  function renderChips(force) {
    if (!force && V.chips === S.columns.length) return;
    V.chips = S.columns.length;
    const chosen = streamPosition();
    el.streamTokens.textContent = '';
    S.columns.forEach(function (column, position) {
      if (!column || !column.visits || !column.visits.length) return;
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'chip' + (column.phase === 'generated' ? ' made' : '') + (position === chosen ? ' on' : '');
      chip.textContent = app.displayToken(column.token) || '∅';
      chip.title = 'position ' + position;
      chip.addEventListener('click', function () {
        V.streamPos = position;
        renderChips(true);
      });
      el.streamTokens.append(chip);
    });
    const on = el.streamTokens.querySelector('.on');
    if (on && on.scrollIntoView && V.streamPos === null) on.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  function curve(from, bend, to, u) {
    const v = 1 - u;
    return {
      x: v * v * from.x + 2 * v * u * bend.x + u * u * to.x,
      y: v * v * from.y + 2 * v * u * bend.y + u * u * to.y,
    };
  }

  function agreement(column, trace) {
    const chosen = app.chosenTokenId(column.position);
    for (const candidate of trace.lens || []) {
      if (candidate.token.id === chosen) return candidate.prob;
    }
    return 0;
  }

  function drawStream(now) {
    const position = streamPosition();
    const column = position === null ? null : S.columns[position];
    const width = Math.max(320, el.streamWrap.clientWidth);
    if (!column) {
      const ctx = sized(el.streamCanvas, width, 120);
      ctx.fillStyle = MUTED;
      ctx.font = '14px ui-sans-serif, system-ui, sans-serif';
      ctx.fillText('Generate something: each token then flows through here, layer by layer.', 20, 60);
      V.streamNodes = [];
      return;
    }
    const count = column.visits.length;
    const hasExperts = column.visits.some(function (trace) {
      return trace.experts && trace.experts.length;
    });
    const left = 96;
    const right = 28;
    const step = Math.max(26, (width - left - right) / count);
    const total = left + right + count * step;
    const yAttn = 96;
    const yStream = 216;
    const yMlp = 336;
    const height = hasExperts ? 480 : 400;
    const ctx = sized(el.streamCanvas, total, height);
    const t = now / 1000;
    const max = S.max;
    const selected = S.selected && S.selected.position === position ? S.selected.visit : null;
    const nodes = [];

    // Stage bands and their names.
    ctx.font = '11px ui-monospace, Menlo, monospace';
    bands(column, count).forEach(function (band, index) {
      const x = left + band.from * step;
      const w = (band.to - band.from + 1) * step;
      ctx.fillStyle = index % 2 ? 'rgba(255,255,255,0.022)' : 'rgba(255,255,255,0.0)';
      ctx.fillRect(x, 18, w, height - 44);
      ctx.fillStyle = MUTED;
      ctx.fillText(band.label, x + 4, 14);
    });

    // Row names.
    ctx.font = '12px ui-sans-serif, system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = VIOLET;
    ctx.fillText('attention', 10, yAttn);
    ctx.fillStyle = TEAL;
    ctx.fillText('the stream', 10, yStream);
    ctx.fillStyle = AMBER;
    ctx.fillText(hasExperts ? 'experts' : 'MLP', 10, yMlp);

    // The stream itself.
    ctx.strokeStyle = 'rgba(94, 234, 212, 0.35)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(left - 14, yStream);
    ctx.lineTo(total - right + 10, yStream);
    ctx.stroke();

    const particles = [];
    for (let visit = 0; visit < count; visit += 1) {
      const trace = column.visits[visit];
      const x = left + (visit + 0.5) * step;
      const info = app.visitInfo(column, visit);
      const attn = Math.sqrt((trace.attn_norm || 0) / (max.attn || 1));
      const mlp = Math.sqrt((trace.mlp_norm || 0) / (max.mlp || 1));
      const resid = Math.sqrt((trace.resid_norm || 0) / (max.resid || 1));
      const at = { x: x, y: yStream };
      const up = { x: x, y: yAttn };
      const down = { x: x, y: yMlp };
      const mid = { x: x + step * 0.5, y: yStream };
      const loops = [
        [up, VIOLET, attn, (yStream + yAttn) / 2],
        [down, AMBER, mlp, (yStream + yMlp) / 2],
      ];
      for (const loop of loops) {
        const target = loop[0];
        const strength = Math.min(1, loop[2]);
        const out = { x: x - step * 0.32, y: loop[3] };
        const back = { x: x + step * 0.5, y: loop[3] };
        ctx.strokeStyle = loop[1];
        ctx.globalAlpha = 0.12 + 0.4 * strength;
        ctx.lineWidth = 0.6 + 2.2 * strength;
        ctx.beginPath();
        ctx.moveTo(at.x, at.y);
        ctx.quadraticCurveTo(out.x, out.y, target.x, target.y);
        ctx.quadraticCurveTo(back.x, back.y, mid.x, mid.y);
        ctx.stroke();
        ctx.globalAlpha = 1;
        // What flows round this loop: more of it where the layer writes more.
        const dots = Math.round(3 * strength);
        for (let dot = 0; dot < dots; dot += 1) {
          const u = (t * 0.45 + dot / dots + visit * 0.137) % 1;
          const point = u < 0.5 ? curve(at, out, target, u * 2) : curve(target, back, mid, (u - 0.5) * 2);
          particles.push([point.x, point.y, loop[1], 1.6 + strength]);
        }
      }
      nodes.push({ kind: 'attn', visit: visit, x: x, y: yAttn, r: 3 + 11 * Math.min(1, attn), trace: trace, info: info });
      nodes.push({ kind: 'mlp', visit: visit, x: x, y: yMlp, r: 3 + 11 * Math.min(1, mlp), trace: trace, info: info });
      nodes.push({
        kind: 'stream',
        visit: visit,
        x: x,
        y: yStream,
        r: 4 + 9 * Math.min(1, resid),
        trace: trace,
        info: info,
        agree: agreement(column, trace),
      });
      (trace.experts || []).slice(0, 8).forEach(function (hit, rank) {
        nodes.push({
          kind: 'expert',
          visit: visit,
          x: x,
          y: yMlp + 30 + rank * 12,
          r: Math.max(2, Math.min(5.5, 1.5 + 1.8 * Math.sqrt(Math.abs(hit.weight)))),
          trace: trace,
          info: info,
          hit: hit,
        });
      });
      if (step >= 18 && info) {
        ctx.fillStyle = selected === visit ? '#ffffff' : MUTED;
        ctx.font = '10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(info.layer), x, height - 12);
        ctx.textAlign = 'left';
      }
    }

    // What flows along the stream.
    const along = Math.round(count * 1.6);
    for (let dot = 0; dot < along; dot += 1) {
      const u = (dot / along + t * 0.05) % 1;
      particles.push([left + u * count * step, yStream, TEAL, 2.2]);
    }

    for (const item of nodes) {
      const hovered = V.streamHover && V.streamHover.kind === item.kind && V.streamHover.visit === item.visit &&
        (item.kind !== 'expert' || V.streamHover.hit.expert === item.hit.expert);
      ctx.beginPath();
      ctx.arc(item.x, item.y, item.r + (hovered ? 2 : 0), 0, Math.PI * 2);
      if (item.kind === 'stream') {
        ctx.fillStyle = app.ramp(item.agree / 0.9);
        ctx.strokeStyle = TEAL;
      } else if (item.kind === 'attn') {
        ctx.fillStyle = 'rgba(167, 139, 250, 0.55)';
        ctx.strokeStyle = VIOLET;
      } else if (item.kind === 'mlp') {
        ctx.fillStyle = 'rgba(245, 197, 66, 0.5)';
        ctx.strokeStyle = AMBER;
      } else {
        const layer = item.info ? item.info.layer : -1;
        const off = S.ablated.has(layer + ':' + item.hit.expert);
        ctx.fillStyle = off ? 'transparent' : 'rgba(245, 197, 66, 0.85)';
        ctx.strokeStyle = off ? '#ef4444' : 'transparent';
      }
      ctx.lineWidth = 1.2;
      ctx.fill();
      ctx.stroke();
      if (item.trace.intervened && item.kind === 'stream') {
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(item.x, item.y, item.r + 4, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (item.kind !== 'expert' && selected === item.visit) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(item.x, item.y, item.r + 3, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    ctx.shadowBlur = 8;
    for (const dot of particles) {
      ctx.shadowColor = dot[2];
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(dot[0], dot[1], dot[3], 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.shadowBlur = 0;
    V.streamNodes = nodes;
  }

  function startStream() {
    if (V.frame) return;
    const tick = function (now) {
      V.frame = 0;
      if (V.view !== 'stream') return;
      renderChips(false);
      drawStream(now);
      V.frame = window.requestAnimationFrame(tick);
    };
    V.frame = window.requestAnimationFrame(tick);
  }

  function streamNodeAt(event) {
    const at = pointer(el.streamCanvas, event);
    let best = null;
    let bestDistance = Infinity;
    for (const item of V.streamNodes) {
      const distance = Math.hypot(item.x - at.x, item.y - at.y) - item.r;
      if (distance < 5 && distance < bestDistance) {
        best = item;
        bestDistance = distance;
      }
    }
    return best;
  }

  function describeNode(item) {
    const where = 'visit ' + item.visit + ' · layer ' + (item.info ? item.info.layer : '?') + ' · ' + app.visitLabel(item.info);
    if (item.kind === 'expert') {
      const layer = item.info ? item.info.layer : -1;
      const off = S.ablated.has(layer + ':' + item.hit.expert);
      return where + '\nexpert ' + item.hit.expert + ' · weight ' + app.fmt(item.hit.weight) +
        '\nclick to switch it ' + (off ? 'back on' : 'off');
    }
    if (item.kind === 'attn') {
      return where + '\nattention wrote ' + app.fmt(item.trace.attn_norm) +
        ' into the stream (information from other tokens)\nclick for the detail, and to see its neurons';
    }
    if (item.kind === 'mlp') {
      return where + '\nthe MLP wrote ' + app.fmt(item.trace.mlp_norm) +
        ' into the stream (what this layer knows)\nclick for the detail, and to see its neurons';
    }
    const lens = (item.trace.lens || []).slice(0, 3).map(function (candidate) {
      return JSON.stringify(candidate.token.text) + ' ' + app.pct(candidate.prob);
    });
    return where + '\nthe stream entering this layer: size ' + app.fmt(item.trace.resid_norm) +
      (lens.length ? '\nif it stopped here: ' + lens.join('  ') : '') +
      '\ncolour: how sure it already is of the final token\nclick for the detail, and to see its neurons';
  }

  // -------------------------------------------------------------------------------------------
  // The neurons: one activation, every dimension a circle
  // -------------------------------------------------------------------------------------------

  async function vector(position, visit, site) {
    const key = position + ':' + visit + ':' + site;
    if (V.vectors.has(key)) return V.vectors.get(key);
    const data = await app.apiJson(
      '/lens/activation?visit=' + visit + '&site=' + encodeURIComponent(site) + '&position=' + position
    );
    const values = Float32Array.from(data.values);
    V.vectors.set(key, values);
    return values;
  }

  function neuronMessage(text) {
    el.neuronTitle.textContent = text;
    sized(el.neuronCanvas, Math.max(320, el.neuronWrap.clientWidth), 10);
    el.neuronDetail.hidden = true;
    V.neuron.values = null;
  }

  async function loadNeurons() {
    const selected = S.selected;
    if (!selected || !app.traceAt(selected.position, selected.visit)) {
      neuronMessage('Pick a cell in the grid, or a circle in the stream, to see its neurons.');
      return;
    }
    const site = el.neuronSite.value;
    const key = selected.position + ':' + selected.visit + ':' + site;
    const token = (V.neuron.token += 1);
    const column = S.columns[selected.position];
    const info = app.visitInfo(column, selected.visit);
    const title =
      'token ' + JSON.stringify(column.token.text) + ' · position ' + selected.position + ' · visit ' +
      selected.visit + ' · layer ' + (info ? info.layer : '?');
    el.neuronTitle.textContent = title + ' · reading…';
    let values;
    try {
      values = await vector(selected.position, selected.visit, site);
    } catch (error) {
      if (token === V.neuron.token) neuronMessage(title + ' · ' + error.message);
      return;
    }
    if (token !== V.neuron.token) return;
    const sizes = Array.from(values, Math.abs).sort(function (a, b) {
      return a - b;
    });
    V.neuron.key = key;
    V.neuron.values = values;
    V.neuron.scale = sizes[Math.floor(sizes.length * 0.99)] || 1;
    el.neuronTitle.textContent =
      title + ' · ' + values.length + ' neurons · circle size is strength, teal positive, orange negative';
    orderNeurons();
    drawNeurons();
    if (V.neuron.dim !== null && V.neuron.dim < values.length) loadSeries();
    else el.neuronDetail.hidden = true;
  }

  function orderNeurons() {
    const values = V.neuron.values;
    const order = Array.from(values.keys());
    if (el.neuronOrder.value === 'strength') {
      order.sort(function (a, b) {
        return Math.abs(values[b]) - Math.abs(values[a]);
      });
    }
    V.neuron.order = order;
  }

  function drawNeurons() {
    const values = V.neuron.values;
    if (!values) return;
    const width = Math.max(320, el.neuronWrap.clientWidth - 2);
    const cell = Math.max(5, Math.min(26, Math.floor(Math.sqrt((width * 470) / values.length))));
    const cols = Math.max(1, Math.floor(width / cell));
    const rows = Math.ceil(values.length / cols);
    V.neuron.cell = cell;
    V.neuron.cols = cols;
    const ctx = sized(el.neuronCanvas, cols * cell, rows * cell);
    const scale = V.neuron.scale || 1;
    V.neuron.order.forEach(function (dim, slot) {
      const value = values[dim];
      const strength = Math.min(1, Math.abs(value) / scale);
      const x = (slot % cols) * cell + cell / 2;
      const y = Math.floor(slot / cols) * cell + cell / 2;
      ctx.globalAlpha = 0.25 + 0.75 * strength;
      ctx.fillStyle = value >= 0 ? TEAL : ORANGE;
      ctx.beginPath();
      ctx.arc(x, y, Math.max(0.8, (cell / 2 - 0.6) * Math.max(0.14, Math.sqrt(strength))), 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
      if (Math.abs(value) > scale * 1.5 || dim === V.neuron.dim) {
        ctx.strokeStyle = dim === V.neuron.dim ? '#ffffff' : 'rgba(255,255,255,0.45)';
        ctx.lineWidth = dim === V.neuron.dim ? 2 : 1;
        ctx.beginPath();
        ctx.arc(x, y, cell / 2 - 0.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    });
  }

  function neuronAt(event) {
    if (!V.neuron.values) return null;
    const at = pointer(el.neuronCanvas, event);
    const slot = Math.floor(at.y / V.neuron.cell) * V.neuron.cols + Math.floor(at.x / V.neuron.cell);
    if (at.x < 0 || at.x >= V.neuron.cols * V.neuron.cell || slot < 0 || slot >= V.neuron.order.length) return null;
    return V.neuron.order[slot];
  }

  /// One neuron through every visit of the selected token.
  async function loadSeries() {
    const selected = S.selected;
    const dim = V.neuron.dim;
    if (!selected || dim === null) return;
    const site = el.neuronSite.value;
    const column = S.columns[selected.position];
    const count = column.visits.length;
    const token = V.neuron.token;
    el.neuronDetail.hidden = false;
    el.seriesActions.textContent = '';
    const series = new Array(count).fill(null);
    for (let start = 0; start < count; start += 6) {
      el.seriesTitle.textContent = 'neuron ' + dim + ' · reading visit ' + start + ' of ' + count + '…';
      const batch = [];
      for (let visit = start; visit < Math.min(count, start + 6); visit += 1) {
        batch.push(
          vector(selected.position, visit, site).then(
            function (values) {
              series[visit] = values[dim];
            },
            function () {
              series[visit] = null;
            }
          )
        );
      }
      await Promise.all(batch);
      if (token !== V.neuron.token || dim !== V.neuron.dim) return;
    }
    V.neuron.series = series;
    el.seriesTitle.textContent =
      'neuron ' + dim + ' of ' + site + ', for token ' + JSON.stringify(column.token.text) +
      ': its value at every visit (click a point to move there)';
    drawSeries();
    const info = app.visitInfo(column, selected.visit);
    if (!info) return;
    const act = function (label, factor) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = label;
      button.addEventListener('click', function () {
        app
          .addIntervention({ kind: 'scale_dim', layer: info.layer, site: site, dim: dim, factor: factor })
          .then(function () {
            app.setStatus('neuron ' + dim + ' ×' + factor + ' at layer ' + info.layer + ': generate again to see the effect');
          })
          .catch(function (error) {
            app.setStatus(error.message);
          });
      });
      el.seriesActions.append(button);
    };
    act('silence it at layer ' + info.layer, 0);
    act('double it at layer ' + info.layer, 2);
    act('flip it at layer ' + info.layer, -1);
  }

  function drawSeries() {
    const series = V.neuron.series;
    const selected = S.selected;
    if (!series || !selected) return;
    const column = S.columns[selected.position];
    const width = Math.max(320, el.neuronWrap.clientWidth - 2);
    const height = 190;
    const ctx = sized(el.seriesCanvas, width, height);
    const left = 54;
    const right = 14;
    const top = 22;
    const bottom = 26;
    const known = series.filter(function (value) {
      return value !== null;
    });
    const low = Math.min(0, Math.min.apply(null, known));
    const high = Math.max(0, Math.max.apply(null, known));
    const span = high - low || 1;
    const step = (width - left - right) / series.length;
    const yOf = function (value) {
      return top + (1 - (value - low) / span) * (height - top - bottom);
    };
    ctx.font = '10px ui-monospace, Menlo, monospace';
    bands(column, series.length).forEach(function (band, index) {
      const x = left + band.from * step;
      ctx.fillStyle = index % 2 ? 'rgba(255,255,255,0.03)' : 'transparent';
      ctx.fillRect(x, top - 8, (band.to - band.from + 1) * step, height - top - bottom + 16);
      ctx.fillStyle = MUTED;
      ctx.fillText(band.label, x + 3, 10);
    });
    ctx.fillStyle = MUTED;
    ctx.textAlign = 'right';
    ctx.fillText(app.fmt(high), left - 8, yOf(high) + 3);
    ctx.fillText(app.fmt(low), left - 8, yOf(low) + 3);
    ctx.textAlign = 'left';
    ctx.strokeStyle = 'rgba(255,255,255,0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, yOf(0));
    ctx.lineTo(width - right, yOf(0));
    ctx.stroke();
    ctx.strokeStyle = TEAL;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let pen = false;
    V.seriesPoints = [];
    series.forEach(function (value, visit) {
      if (value === null) {
        pen = false;
        return;
      }
      const x = left + (visit + 0.5) * step;
      const y = yOf(value);
      V.seriesPoints.push({ x: x, y: y, visit: visit, value: value });
      if (pen) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      pen = true;
    });
    ctx.stroke();
    for (const point of V.seriesPoints) {
      const here = point.visit === selected.visit;
      ctx.fillStyle = here ? '#ffffff' : point.value >= 0 ? TEAL : ORANGE;
      ctx.beginPath();
      ctx.arc(point.x, point.y, here ? 5 : 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function seriesPointAt(event) {
    const at = pointer(el.seriesCanvas, event);
    let best = null;
    for (const point of V.seriesPoints) {
      if (Math.abs(point.x - at.x) < 9 && (!best || Math.abs(point.x - at.x) < Math.abs(best.x - at.x))) best = point;
    }
    return best;
  }

  // -------------------------------------------------------------------------------------------
  // Wiring
  // -------------------------------------------------------------------------------------------

  for (const button of tabs.querySelectorAll('button')) {
    button.addEventListener('click', function () {
      setView(button.dataset.view);
    });
  }

  el.streamCanvas.addEventListener('mousemove', function (event) {
    const item = streamNodeAt(event);
    V.streamHover = item;
    el.streamCanvas.style.cursor = item ? 'pointer' : 'default';
    if (item) showTip(event, describeNode(item));
    else hideTip();
  });
  el.streamCanvas.addEventListener('mouseleave', function () {
    V.streamHover = null;
    hideTip();
  });
  el.streamCanvas.addEventListener('click', function (event) {
    const item = streamNodeAt(event);
    const position = streamPosition();
    if (!item || position === null) return;
    if (item.kind === 'expert') {
      if (item.info) {
        app.toggleAblation(item.info.layer, item.hit.expert).catch(function (error) {
          app.setStatus(error.message);
        });
      }
      return;
    }
    el.neuronSite.value = item.kind === 'attn' ? 'attn_out' : item.kind === 'mlp' ? 'mlp_out' : 'resid_pre';
    V.streamPos = position;
    app.selectCell(position, item.visit);
  });

  el.neuronCanvas.addEventListener('mousemove', function (event) {
    const dim = neuronAt(event);
    el.neuronCanvas.style.cursor = dim === null ? 'default' : 'pointer';
    if (dim === null) hideTip();
    else showTip(event, 'neuron ' + dim + ' = ' + V.neuron.values[dim].toFixed(4) + '\nclick to follow it through the layers');
  });
  el.neuronCanvas.addEventListener('mouseleave', hideTip);
  el.neuronCanvas.addEventListener('click', function (event) {
    const dim = neuronAt(event);
    if (dim === null) return;
    V.neuron.dim = dim;
    drawNeurons();
    loadSeries();
  });
  el.neuronSite.addEventListener('change', loadNeurons);
  el.neuronOrder.addEventListener('change', function () {
    if (!V.neuron.values) return;
    orderNeurons();
    drawNeurons();
  });

  el.seriesCanvas.addEventListener('mousemove', function (event) {
    const point = seriesPointAt(event);
    el.seriesCanvas.style.cursor = point ? 'pointer' : 'default';
    if (!point) return hideTip();
    const info = app.visitInfo(S.columns[S.selected.position], point.visit);
    showTip(event, 'visit ' + point.visit + ' · layer ' + (info ? info.layer : '?') + ' · ' + app.visitLabel(info) +
      '\nvalue ' + point.value.toFixed(4));
  });
  el.seriesCanvas.addEventListener('mouseleave', hideTip);
  el.seriesCanvas.addEventListener('click', function (event) {
    const point = seriesPointAt(event);
    if (point && S.selected) app.selectCell(S.selected.position, point.visit);
  });

  window.addEventListener('resize', function () {
    if (V.view === 'neurons') {
      drawNeurons();
      drawSeries();
    }
  });

  /// app.js tells us when something changed: a new request, a new token, another cell selected.
  window.tensorlensViews = {
    update: function (kind) {
      if (kind === 'reset') {
        V.vectors.clear();
        V.streamPos = null;
        V.chips = -1;
        V.neuron.series = null;
        if (V.view === 'neurons') neuronMessage('Generating…');
      }
      if ((kind === 'select' || kind === 'done') && V.view === 'neurons') loadNeurons();
    },
    view: function () {
      return V.view;
    },
  };

  let stored = null;
  try {
    stored = window.localStorage.getItem(VIEW_STORAGE);
  } catch (error) {
    stored = null;
  }
  setView(stored === 'stream' || stored === 'neurons' ? stored : 'grid');
})();
