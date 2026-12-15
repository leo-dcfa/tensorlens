// TensorLens dashboard, the circuit tools: the attention pattern of the pinned cell (which earlier tokens each
// head read from), direct logit attribution for the pinned token (which layers and heads pushed its answer),
// activation patching between two prompts, and a set of prompts projected to a plane layer by layer. Plain JavaScript like app.js, which this file
// leans on through window.tensorlens. Both panels stay hidden for a model whose engine does not offer them.

(function () {
  'use strict';

  const app = window.tensorlens;
  if (!app || !app.apiJson || !document.getElementById('attention-canvas')) return;

  const S = app.state;
  const el = {
    attentionPanel: document.getElementById('attention-panel'),
    attentionTitle: document.getElementById('attention-title'),
    attentionCanvas: document.getElementById('attention-canvas'),
    featuresPanel: document.getElementById('features-panel'),
    featuresDictionary: document.getElementById('features-dictionary'),
    featuresTitle: document.getElementById('features-title'),
    featuresList: document.getElementById('features-list'),
    featureDetail: document.getElementById('feature-detail'),
    attributionPanel: document.getElementById('attribution-panel'),
    attributionTitle: document.getElementById('attribution-title'),
    attributionForm: document.getElementById('attribution-form'),
    attributionAnswer: document.getElementById('attribution-answer'),
    attributionWrong: document.getElementById('attribution-wrong'),
    attributionSummary: document.getElementById('attribution-summary'),
    attributionWrap: document.getElementById('attribution-wrap'),
    attributionCanvas: document.getElementById('attribution-canvas'),
    capturePanel: document.getElementById('capture-panel'),
    capturePrompts: document.getElementById('capture-prompts'),
    captureForm: document.getElementById('capture-form'),
    captureSite: document.getElementById('capture-site'),
    captureLayer: document.getElementById('capture-layer'),
    capturePlay: document.getElementById('capture-play'),
    captureLegend: document.getElementById('capture-legend'),
    captureSummary: document.getElementById('capture-summary'),
    captureCanvas: document.getElementById('capture-canvas'),
    probeBox: document.getElementById('probe-box'),
    probeSummary: document.getElementById('probe-summary'),
    probeCanvas: document.getElementById('probe-canvas'),
    probeStrip: document.getElementById('probe-strip'),
    steerBox: document.getElementById('steer-box'),
    steerSummary: document.getElementById('steer-summary'),
    steerForm: document.getElementById('steer-form'),
    steerPrompt: document.getElementById('steer-prompt'),
    steerStrength: document.getElementById('steer-strength'),
    steerKeep: document.getElementById('steer-keep'),
    steerSide: document.getElementById('steer-side'),
    steerPlain: document.getElementById('steer-plain'),
    steerSteered: document.getElementById('steer-steered'),
    pathPanel: document.getElementById('path-panel'),
    pathForm: document.getElementById('path-form'),
    pathWidth: document.getElementById('path-width'),
    pathDepth: document.getElementById('path-depth'),
    pathSummary: document.getElementById('path-summary'),
    pathWrap: document.getElementById('path-wrap'),
    pathCanvas: document.getElementById('path-canvas'),
    patchPanel: document.getElementById('patch-panel'),
    patchForm: document.getElementById('patch-form'),
    patchSource: document.getElementById('patch-source'),
    patchTarget: document.getElementById('patch-target'),
    patchAnswer: document.getElementById('patch-answer'),
    patchWrong: document.getElementById('patch-wrong'),
    patchSite: document.getElementById('patch-site'),
    patchMethod: document.getElementById('patch-method'),
    patchSummary: document.getElementById('patch-summary'),
    patchWrap: document.getElementById('patch-wrap'),
    patchCanvas: document.getElementById('patch-canvas'),
    tip: document.getElementById('view-tip'),
  };

  const C = {
    /// The pattern on screen: {visit, position, layer, heads, sources, weights}.
    attention: null,
    /// Counts requests, so a slow answer for an old pin is dropped.
    attentionToken: 0,
    /// The last sweep, as the server answered it, and its gradient estimate. `patch` is whichever of the
    /// two holds the tokens and the baselines: the exact one once it is there.
    patch: null,
    patchExact: null,
    patchEstimate: null,
    patchToken: 0,
    /// The circuit traced by path patching: {layers, heads, answer, wrong, body, nodes: {'L.H': {layer,
    /// head, traced}}, edges: [{from: 'L.H', to: 'L.H' or 'out', effect}]}.
    path: null,
    pathToken: 0,
    /// Ends the wait shown under the circuit's summary, while a trace runs.
    pathDone: null,
    geomG: { left: 64, top: 26, cellW: 46, cellH: 22, out: 70 },
    /// The last prompt set: {layers, points, explained, site, entries: [{label, text}], labels}.
    capture: null,
    captureTimer: null,
    geomC: { width: 560, height: 400, pad: 28 },
    /// The accuracy curve: `left` and `right` are the room for the axis labels.
    geomB: { width: 560, height: 130, left: 44, right: 12, top: 10, bottom: 22 },
    probeToken: 0,
    /// The plain continuation on screen and the prompt it is for, so moving the slider reruns one side.
    steerPlainFor: null,
    steerToken: 0,
    /// The features read for the pinned token, the feature opened beside them, and the dictionaries the
    /// select was filled with.
    features: null,
    featuresToken: 0,
    feature: null,
    featureToken: 0,
    dictionaries: '',
    /// The last attribution, as the server answered it, with the position it is for.
    attribution: null,
    attributionToken: 0,
    /// `gap` is the space between the two layer columns (attention, MLP) and the heads.
    geomD: { left: 78, top: 82, cellW: 40, cellH: 20, gap: 14 },
    geomA: { left: 78, top: 96, cellW: 24, cellH: 20 },
    geomP: { left: 78, top: 96, cellW: 34, cellH: 24 },
  };

  function has(feature) {
    return !!(S.info && (S.info.features || []).indexOf(feature) >= 0);
  }

  function sized(canvas, width, height) {
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.width = width + 'px';
    canvas.style.height = height + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return ctx;
  }

  /// Show that `target` is waiting for the engine: a spinner, what is running, the seconds so far and,
  /// since the engine runs one job at a time, how many jobs are queued. `button` is disabled meanwhile,
  /// so a second click does not queue the same job again. Call the answer when the wait is over.
  function busy(target, label, button) {
    const started = Date.now();
    let queued = 0;
    let over = false;
    const spinner = document.createElement('span');
    spinner.className = 'spinner';
    const text = document.createElement('span');
    const show = function () {
      text.textContent = label + ' · ' + Math.round((Date.now() - started) / 1000) + ' s' +
        (queued > 0 ? ' · ' + queued + ' in the queue (the engine runs one job at a time)' : '');
    };
    const stop = function () {
      if (over) return;
      over = true;
      clearInterval(tick);
      clearInterval(poll);
      if (button) button.disabled = false;
    };
    target.textContent = '';
    target.append(spinner, text);
    show();
    if (button) button.disabled = true;
    const tick = setInterval(show, 500);
    const ask = function () {
      app.apiJson('/lens/queue').then(function (reply) { queued = reply.waiting; }, function () {});
    };
    const poll = setInterval(ask, 2000);
    ask();
    return stop;
  }

  function submitOf(form) {
    return form.querySelector('button[type="submit"]');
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

  /// The cell of a grid under the pointer, or null.
  function cellAt(canvas, geom, rows, columns, event) {
    const box = canvas.getBoundingClientRect();
    const column = Math.floor((event.clientX - box.left - geom.left) / geom.cellW);
    const row = Math.floor((event.clientY - box.top - geom.top) / geom.cellH);
    if (row < 0 || row >= rows || column >= columns) return null;
    // Left of the grid is the row's label.
    return { row: row, column: column < 0 ? -1 : column };
  }

  /// Column labels written upwards, one per column.
  function columnLabels(ctx, geom, labels, colour) {
    const longest = Math.floor((geom.top - 12) / 8);
    ctx.font = '13px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    labels.forEach(function (label, index) {
      ctx.save();
      ctx.translate(geom.left + index * geom.cellW + geom.cellW / 2 + 1, geom.top - 7);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = colour(index);
      ctx.fillText(label.length > longest ? label.slice(0, longest - 1) + '…' : label, 0, 0);
      ctx.restore();
    });
  }

  function rowLabels(ctx, geom, labels, colour) {
    ctx.font = '13px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    labels.forEach(function (label, index) {
      ctx.fillStyle = colour(index);
      ctx.fillText(label, geom.left - 8, geom.top + index * geom.cellH + geom.cellH / 2);
    });
  }

  // -------------------------------------------------------------------------------------------
  // Attention: for the pinned token at the pinned layer, a row per head and a column per earlier token
  // -------------------------------------------------------------------------------------------

  function headAblations(layer, head) {
    return S.interventions.filter(function (entry) {
      return entry.kind === 'scale_head' && entry.layer === layer && entry.head === head && entry.factor === 0;
    });
  }

  function drawAttention() {
    const shown = C.attention;
    if (!shown) {
      sized(el.attentionCanvas, 10, 10);
      return;
    }
    const off = [];
    for (let head = 0; head < shown.heads; head += 1) {
      if (headAblations(shown.layer, head).length) off.push(head);
    }
    el.attentionTitle.textContent =
      'what “' + app.displayToken(S.columns[shown.position].token) + '” (position ' + shown.position +
      ') read in layer ' + shown.layer + ' · ' + (off.length
        ? (off.length === 1 ? 'head ' + off[0] + ' is' : 'heads ' + off.join(', ') + ' are') +
          ' off: still drawn where they look, but what they write is removed · click a name to switch it back on'
        : 'click a head’s name to switch it off');
    const geom = C.geomA;
    const ctx = sized(
      el.attentionCanvas,
      geom.left + shown.sources * geom.cellW + 8,
      geom.top + shown.heads * geom.cellH + 8
    );
    const tokens = [];
    for (let source = 0; source < shown.sources; source += 1) {
      tokens.push(app.displayToken(S.columns[source] && S.columns[source].token));
    }
    columnLabels(ctx, geom, tokens, function (index) {
      return index === shown.position ? '#5eead4' : '#cbd5e1';
    });
    const names = [];
    for (let head = 0; head < shown.heads; head += 1) {
      names.push((headAblations(shown.layer, head).length ? '✕ head ' : 'head ') + head);
    }
    rowLabels(ctx, geom, names, function (head) {
      return headAblations(shown.layer, head).length ? '#f97848' : '#8792a4';
    });
    for (let head = 0; head < shown.heads; head += 1) {
      // A head switched off still looks where it looked (its pattern is computed before its output is
      // removed), so its row is drawn faint and struck through rather than left out.
      const off = headAblations(shown.layer, head).length > 0;
      for (let source = 0; source < shown.sources; source += 1) {
        const weight = shown.weights[head * shown.sources + source];
        // The square root keeps weak links visible beside a head that reads one token only.
        ctx.fillStyle = app.ramp(Math.sqrt(weight));
        ctx.globalAlpha = off ? 0.18 : 1;
        ctx.fillRect(
          geom.left + source * geom.cellW,
          geom.top + head * geom.cellH,
          geom.cellW - 1,
          geom.cellH - 1
        );
      }
      if (off) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = '#f97848';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        const y = geom.top + head * geom.cellH + geom.cellH / 2;
        ctx.moveTo(geom.left - 2, y);
        ctx.lineTo(geom.left + shown.sources * geom.cellW + 1, y);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }

  async function loadAttention() {
    const visible = has('attention');
    el.attentionPanel.hidden = !visible;
    if (!visible) return;
    const pin = S.selected;
    const trace = pin ? app.traceAt(pin.position, pin.visit) : null;
    if (!pin || !trace) {
      C.attention = null;
      el.attentionTitle.textContent = 'click a cell in the token flow to see what that token read at that layer';
      drawAttention();
      return;
    }
    const token = (C.attentionToken += 1);
    const info = app.visitInfo(S.columns[pin.position], pin.visit);
    try {
      const reply = await app.apiJson('/lens/attention?visit=' + pin.visit + '&position=' + pin.position);
      if (token !== C.attentionToken) return;
      C.attention = {
        visit: pin.visit,
        position: pin.position,
        layer: info ? info.layer : pin.visit,
        heads: reply.heads,
        sources: reply.sources,
        weights: reply.weights,
      };

    } catch (error) {
      if (token !== C.attentionToken) return;
      C.attention = null;
      el.attentionTitle.textContent = String(error.message || error);
    }
    drawAttention();
  }

  el.attentionCanvas.addEventListener('mousemove', function (event) {
    const shown = C.attention;
    const hit = shown && cellAt(el.attentionCanvas, C.geomA, shown.heads, shown.sources, event);
    if (!hit) return hideTip();
    if (hit.column < 0) {
      const off = headAblations(shown.layer, hit.row).length > 0;
      return showTip(event, 'head ' + hit.row + ' of layer ' + shown.layer + '\nclick to ' +
        (off ? 'switch it back on' : 'switch it off (ablate)'));
    }
    const weight = shown.weights[hit.row * shown.sources + hit.column];
    showTip(event, 'layer ' + shown.layer + ' head ' + hit.row + '\n“' +
      app.displayToken(S.columns[shown.position].token) + '” reads “' +
      app.displayToken(S.columns[hit.column] && S.columns[hit.column].token) + '” (position ' + hit.column +
      '): ' + app.pct(weight) + (headAblations(shown.layer, hit.row).length
        ? '\nswitched off: it still looks here, but nothing it writes reaches the stream'
        : ''));
  });
  el.attentionCanvas.addEventListener('mouseleave', hideTip);
  el.attentionCanvas.addEventListener('click', function (event) {
    const shown = C.attention;
    const hit = shown && cellAt(el.attentionCanvas, C.geomA, shown.heads, shown.sources, event);
    if (!hit || hit.column >= 0) return;
    toggleHead(shown.layer, hit.row);
  });

  /// Switch one head off, or back on.
  function toggleHead(layer, head) {
    const active = headAblations(layer, head);
    const done = active.length
      ? Promise.all(active.map(function (entry) { return app.removeIntervention(entry.id); }))
          .then(app.loadInterventions)
      : app.addIntervention({ kind: 'scale_head', layer: layer, head: head, factor: 0 });
    done.then(
      function () {
        app.setStatus(active.length
          ? 'head ' + head + ' of layer ' + layer + ' is back on'
          : 'head ' + head + ' of layer ' + layer + ' is off: Generate again to see what changes');
      },
      function (error) { app.setStatus(String(error.message || error)); }
    );
  }

  // -------------------------------------------------------------------------------------------
  // Attribution: for the pinned token, what each layer and each head pushed the answer's logit by
  // -------------------------------------------------------------------------------------------

  function signed(value) {
    return (value >= 0 ? '+' : '−') + app.fmt(Math.abs(value));
  }

  function metricName(result) {
    return 'logit(“' + app.displayToken(result.answer) + '”)' +
      (result.wrong ? ' − logit(“' + app.displayToken(result.wrong) + '”)' : '');
  }

  /// The value of a cell: column 0 is the layer's attention, 1 its MLP, 2 + h its head h.
  function attributionValue(result, row, column) {
    if (column === 0) return result.attn[row];
    if (column === 1) return result.mlp[row];
    return result.head[row * result.heads + column - 2];
  }

  function attributionX(column) {
    const geom = C.geomD;
    return geom.left + column * geom.cellW + (column >= 2 ? geom.gap : 0);
  }

  function drawAttribution() {
    const result = C.attribution;
    el.attributionWrap.hidden = !result;
    if (!result) return;
    const geom = C.geomD;
    const columns = 2 + result.heads;
    const ctx = sized(
      el.attributionCanvas,
      attributionX(columns) + 8,
      geom.top + result.layers * geom.cellH + 8
    );
    let most = 1e-6;
    for (let row = 0; row < result.layers; row += 1) {
      for (let column = 0; column < columns; column += 1) {
        most = Math.max(most, Math.abs(attributionValue(result, row, column)));
      }
    }
    ctx.font = '13px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (let column = 0; column < columns; column += 1) {
      const label = column === 0 ? 'attention' : column === 1 ? 'MLP' : 'head ' + (column - 2);
      ctx.save();
      ctx.translate(attributionX(column) + geom.cellW / 2 + 1, geom.top - 7);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = column < 2 ? '#e8edf4' : '#cbd5e1';
      ctx.fillText(label, 0, 0);
      ctx.restore();
    }
    const layers = [];
    for (let layer = 0; layer < result.layers; layer += 1) layers.push('layer ' + layer);
    rowLabels(ctx, geom, layers, function () { return '#8792a4'; });
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let row = 0; row < result.layers; row += 1) {
      for (let column = 0; column < columns; column += 1) {
        const value = attributionValue(result, row, column);
        const fraction = value / most;
        const x = attributionX(column);
        const y = geom.top + row * geom.cellH;
        ctx.fillStyle = patchColour(fraction);
        ctx.fillRect(x, y, geom.cellW - 1, geom.cellH - 1);
        if (Math.abs(fraction) >= 0.12) {
          ctx.fillStyle = Math.abs(fraction) > 0.6 ? '#0b0d12' : '#cbd5e1';
          ctx.fillText(signed(value), x + geom.cellW / 2, y + geom.cellH / 2);
        }
        if (column >= 2 && headAblations(row, column - 2).length) {
          ctx.strokeStyle = '#ef4444';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x + 0.75, y + 0.75, geom.cellW - 2.5, geom.cellH - 2.5);
        }
      }
    }
  }

  function describeAttribution(result) {
    const sum = function (values) { return values.reduce(function (total, value) { return total + value; }, 0); };
    return metricName(result) + ' = ' + app.fmt(result.total) + ': embedding ' + signed(result.embed) +
      ', attention ' + signed(sum(result.attn)) + ', MLPs ' + signed(sum(result.mlp)) +
      ', constant ' + signed(result.constant) +
      (Math.abs(result.other) > 0.005 ? ', interventions ' + signed(result.other) : '') +
      '. A cell is what that part pushed directly, in logits: teal towards the answer, pink away.';
  }

  async function loadAttribution() {
    const visible = has('attribution');
    el.attributionPanel.hidden = !visible;
    if (!visible) return;
    const pin = S.selected;
    const column = pin ? S.columns[pin.position] : null;
    const token = (C.attributionToken += 1);
    if (!column || S.columns.slice(0, pin.position + 1).some(function (entry) { return !entry; })) {
      C.attribution = null;
      el.attributionTitle.textContent = 'click a token in the token flow to see what pushed its answer';
      el.attributionSummary.textContent = '';
      drawAttribution();
      return;
    }
    const top = column.next && column.next[0] ? column.next[0].token : null;
    const answer = el.attributionAnswer.value || (top ? top.id : null);
    if (answer === null) return;
    const body = {
      prompt: S.columns.slice(0, pin.position + 1).map(function (entry) { return entry.token.id; }),
      answer: answer,
    };
    if (el.attributionWrong.value) body.wrong = el.attributionWrong.value;
    el.attributionTitle.textContent =
      'what pushed the answer after “' + app.displayToken(column.token) + '” (position ' + pin.position +
      ') · click a head to switch it off';
    el.attributionSummary.textContent = 'attributing…';
    try {
      const reply = await app.apiJson('/lens/attribute', { method: 'POST', body: JSON.stringify(body) });
      if (token !== C.attributionToken) return;
      C.attribution = reply;
      el.attributionSummary.textContent = describeAttribution(reply);
    } catch (error) {
      if (token !== C.attributionToken) return;
      C.attribution = null;
      el.attributionSummary.textContent = String(error.message || error);
    }
    drawAttribution();
  }

  function attributionHit(event) {
    const result = C.attribution;
    if (!result) return null;
    const geom = C.geomD;
    const box = el.attributionCanvas.getBoundingClientRect();
    const row = Math.floor((event.clientY - box.top - geom.top) / geom.cellH);
    if (row < 0 || row >= result.layers) return null;
    for (let column = 0; column < 2 + result.heads; column += 1) {
      const x = event.clientX - box.left - attributionX(column);
      if (x >= 0 && x < geom.cellW) return { row: row, column: column };
    }
    return null;
  }

  el.attributionForm.addEventListener('submit', function (event) {
    event.preventDefault();
    loadAttribution();
  });
  el.attributionCanvas.addEventListener('mousemove', function (event) {
    const hit = attributionHit(event);
    if (!hit) return hideTip();
    const result = C.attribution;
    const value = attributionValue(result, hit.row, hit.column);
    const part = hit.column === 0 ? 'the attention of layer ' + hit.row
      : hit.column === 1 ? 'the MLP of layer ' + hit.row
      : 'head ' + (hit.column - 2) + ' of layer ' + hit.row;
    showTip(event, part + ' pushed ' + metricName(result) + ' by ' + signed(value) +
      (hit.column >= 2 ? '\nclick to switch the head ' +
        (headAblations(hit.row, hit.column - 2).length ? 'back on' : 'off') : ''));
  });
  el.attributionCanvas.addEventListener('mouseleave', hideTip);
  el.attributionCanvas.addEventListener('click', function (event) {
    const hit = attributionHit(event);
    if (hit && hit.column >= 2) toggleHead(hit.row, hit.column - 2);
  });

  // -------------------------------------------------------------------------------------------
  // Patching: run the target prompt once per cell with one activation taken from the source prompt
  // -------------------------------------------------------------------------------------------

  function gridOf(reply) {
    const site = el.patchSite.value;
    return (reply && reply.grids.find(function (grid) { return grid.site === site; })) || null;
  }

  /// The grid on screen: the exact sweep, its estimate, or how far the estimate is from the sweep (as a
  /// grid whose values are that far from the target's metric, so it draws on the same scale).
  function patchGrid() {
    if (!C.patch) return null;
    const exact = gridOf(C.patchExact);
    const estimate = gridOf(C.patchEstimate);
    const method = el.patchMethod.value;
    if (method === 'estimate') return estimate;
    if (method === 'exact') return exact;
    if (!exact || !estimate) return null;
    return {
      site: exact.site,
      rows: exact.rows,
      columns: exact.columns,
      values: exact.values.map(function (value, index) {
        return C.patch.target_metric + estimate.values[index] - value;
      }),
    };
  }

  /// How well the estimate follows the exact sweep over the cells of the site shown: 1 is perfectly.
  function patchAgreement() {
    const exact = gridOf(C.patchExact);
    const estimate = gridOf(C.patchEstimate);
    if (!exact || !estimate) return null;
    const mean = function (values) {
      return values.reduce(function (total, value) { return total + value; }, 0) / values.length;
    };
    const a = mean(exact.values);
    const b = mean(estimate.values);
    let both = 0;
    let left = 0;
    let right = 0;
    exact.values.forEach(function (value, index) {
      both += (value - a) * (estimate.values[index] - b);
      left += (value - a) * (value - a);
      right += (estimate.values[index] - b) * (estimate.values[index] - b);
    });
    return left > 0 && right > 0 ? both / Math.sqrt(left * right) : null;
  }

  /// 0 for a patch that changes nothing, 1 for one that brings the source's answer back in full.
  function restored(value) {
    const span = C.patch.source_metric - C.patch.target_metric;
    return span === 0 ? 0 : (value - C.patch.target_metric) / span;
  }

  /// Teal for a patch that moves the answer towards the source, pink for one that moves it away.
  function patchColour(fraction) {
    const strength = Math.min(1, Math.abs(fraction));
    const lightness = 9 + 46 * Math.pow(strength, 0.7);
    return 'hsl(' + (fraction >= 0 ? 174 : 316) + ', ' + (30 + 50 * strength).toFixed(0) + '%, ' +
      lightness.toFixed(0) + '%)';
  }

  function patchColumns(grid) {
    if (grid.site === 'head') {
      const heads = [];
      for (let head = 0; head < grid.columns; head += 1) heads.push('head ' + head);
      return heads;
    }
    return C.patch.target_tokens.map(function (token, index) {
      const other = C.patch.source_tokens[index];
      const text = app.displayToken(token);
      return other.id === token.id ? text : text + '←' + app.displayToken(other);
    });
  }

  function drawPatch() {
    const grid = patchGrid();
    el.patchWrap.hidden = !grid;
    if (!grid) return;
    const geom = C.geomP;
    const labels = patchColumns(grid);
    // Room above the grid for the longest label, written upwards.
    const longest = labels.reduce(function (most, label) { return Math.max(most, label.length); }, 0);
    geom.top = Math.max(60, Math.min(170, 20 + 8 * longest));
    const ctx = sized(
      el.patchCanvas,
      geom.left + grid.columns * geom.cellW + 8,
      geom.top + grid.rows * geom.cellH + 8
    );
    columnLabels(ctx, geom, labels, function (index) {
      const differs = grid.site !== 'head' &&
        C.patch.source_tokens[index].id !== C.patch.target_tokens[index].id;
      return differs ? '#f5c542' : '#cbd5e1';
    });
    const layers = [];
    for (let layer = 0; layer < grid.rows; layer += 1) layers.push('layer ' + layer);
    rowLabels(ctx, geom, layers, function () { return '#8792a4'; });
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let row = 0; row < grid.rows; row += 1) {
      for (let column = 0; column < grid.columns; column += 1) {
        const fraction = restored(grid.values[row * grid.columns + column]);
        const x = geom.left + column * geom.cellW;
        const y = geom.top + row * geom.cellH;
        ctx.fillStyle = patchColour(fraction);
        ctx.fillRect(x, y, geom.cellW - 1, geom.cellH - 1);
        if (Math.abs(fraction) >= 0.05) {
          ctx.fillStyle = Math.abs(fraction) > 0.6 ? '#0b0d12' : '#cbd5e1';
          ctx.fillText((fraction * 100).toFixed(0), x + geom.cellW / 2, y + geom.cellH / 2);
        }
      }
    }
  }

  function describeMetric() {
    const patch = C.patch;
    if (!patch) return;
    const name = 'logit(“' + app.displayToken(patch.answer) + '”)' +
      (patch.wrong ? ' − logit(“' + app.displayToken(patch.wrong) + '”)' : '');
    let text = name + ': ' + app.fmt(patch.target_metric) + ' on the target, ' + app.fmt(patch.source_metric) +
      ' on the source. ';
    if (Math.abs(patch.source_metric - patch.target_metric) < 1e-6) {
      el.patchSummary.textContent = text + 'The two prompts give the same answer, so there is no gap for ' +
        'a patch to close: make them differ in the one thing you are tracing.';
      return;
    }
    const method = el.patchMethod.value;
    text += method === 'difference'
      ? 'A cell is how far the estimate is from the exact sweep, in percent of that gap.'
      : 'A cell is how much of that gap one patch closes, in percent' +
        (method === 'estimate' ? ', estimated from the gradient.' : '.');
    const agreement = patchAgreement();
    if (agreement !== null) {
      text += ' On this site the estimate follows the exact sweep with a correlation of ' +
        agreement.toFixed(2) + '.';
    }
    el.patchSummary.textContent = text;
  }

  function showPatch() {
    describeMetric();
    drawPatch();
  }

  el.patchForm.addEventListener('submit', function (event) {
    event.preventDefault();
    const body = {
      source: el.patchSource.value,
      target: el.patchTarget.value,
      answer: el.patchAnswer.value,
    };
    if (el.patchWrong.value) body.wrong = el.patchWrong.value;
    const token = (C.patchToken += 1);
    const ask = function (method) {
      const request = Object.assign({ method: method }, body);
      return app.apiJson('/lens/patch', { method: 'POST', body: JSON.stringify(request) });
    };
    let done = function () {};
    const failed = function (error) {
      done();
      if (token !== C.patchToken) return;
      C.patch = C.patchExact = C.patchEstimate = null;
      el.patchSummary.textContent = String(error.message || error);
      drawPatch();
    };
    C.patch = C.patchExact = C.patchEstimate = null;
    drawPatch();
    const button = submitOf(el.patchForm);
    done = busy(el.patchSummary, has('patch_estimate') ? 'estimating' : 'patching, one run per cell', button);
    // The estimate takes a moment and the sweep much longer, so show the estimate while waiting.
    const first = has('patch_estimate')
      ? ask('estimate').then(function (reply) {
          if (token !== C.patchToken) return;
          C.patch = C.patchEstimate = reply;
          el.patchMethod.value = 'estimate';
          showPatch();
          // The estimate stays on screen; the wait for the exact sweep shows under it.
          done();
          const note = document.createElement('div');
          el.patchSummary.append(note);
          done = busy(note, 'the exact sweep is running, one run per cell', button);
        }, function (error) {
          // No estimate (a removed feature has no gradient yet, say): the exact sweep can still run.
          if (token !== C.patchToken) return;
          done();
          el.patchSummary.textContent = 'no estimate: ' + String(error.message || error);
          const note = document.createElement('div');
          el.patchSummary.append(note);
          done = busy(note, 'running the exact sweep, one run per cell', button);
        })
      : Promise.resolve();
    first.then(function () { return ask('exact'); }).then(
      function (reply) {
        done();
        if (token !== C.patchToken) return;
        C.patch = C.patchExact = reply;
        el.patchMethod.value = 'exact';
        showPatch();
      },
      failed
    );
  });
  el.patchMethod.addEventListener('change', showPatch);
  el.patchSite.addEventListener('change', showPatch);
  el.patchCanvas.addEventListener('mousemove', function (event) {
    const grid = patchGrid();
    const hit = grid && cellAt(el.patchCanvas, C.geomP, grid.rows, grid.columns, event);
    if (!hit || hit.column < 0) return hideTip();
    const value = grid.values[hit.row * grid.columns + hit.column];
    const where = grid.site === 'head'
      ? 'head ' + hit.column + ' of layer ' + hit.row + ', at every position'
      : grid.site + ' of layer ' + hit.row + ' at “' + app.displayToken(C.patch.target_tokens[hit.column]) +
        '” (position ' + hit.column + ')';
    const method = el.patchMethod.value;
    showTip(event, 'patched: ' + where + '\n' + (method === 'difference'
      ? 'the estimate is ' + signed(value - C.patch.target_metric) + ' from the exact sweep'
      : 'the metric becomes ' + app.fmt(value) + (method === 'estimate' ? ', estimated' : '') + ' (' +
        (restored(value) * 100).toFixed(0) + '% of the way to the source)'));
  });
  el.patchCanvas.addEventListener('mouseleave', hideTip);

  // -------------------------------------------------------------------------------------------
  // A set of prompts: each prompt's activation at its last token, flattened to a plane per layer
  // -------------------------------------------------------------------------------------------

  const LABEL_COLOURS = ['#5eead4', '#fb923c', '#60a5fa', '#f472b6', '#facc15', '#a78bfa', '#4ade80', '#f87171'];

  /// The lines of the text box: `label | prompt`, or a prompt alone.
  function captureEntries() {
    return el.capturePrompts.value.split('\n').map(function (line) {
      const cut = line.indexOf(' | ');
      return cut < 0 ? { label: '', text: line } : { label: line.slice(0, cut).trim(), text: line.slice(cut + 3) };
    }).filter(function (entry) { return entry.text.trim().length > 0; });
  }

  function captureColour(label) {
    const index = C.capture.labels.indexOf(label);
    return LABEL_COLOURS[index % LABEL_COLOURS.length];
  }

  /// Where each prompt's dot is on the canvas at the layer shown, fitted to the frame.
  function capturePlaces() {
    const shown = C.capture;
    const points = shown.points[Number(el.captureLayer.value)] || [];
    const geom = C.geomC;
    let reach = 1e-9;
    points.forEach(function (point) { reach = Math.max(reach, Math.abs(point[0]), Math.abs(point[1])); });
    const half = Math.min(geom.width, geom.height) / 2 - geom.pad;
    return points.map(function (point) {
      return { x: geom.width / 2 + (point[0] / reach) * half, y: geom.height / 2 - (point[1] / reach) * half };
    });
  }

  function drawCapture() {
    const shown = C.capture;
    const geom = C.geomC;
    const ctx = sized(el.captureCanvas, geom.width, geom.height);
    ctx.strokeStyle = '#232b38';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(geom.pad, geom.height / 2);
    ctx.lineTo(geom.width - geom.pad, geom.height / 2);
    ctx.moveTo(geom.width / 2, geom.pad);
    ctx.lineTo(geom.width / 2, geom.height - geom.pad);
    ctx.stroke();
    if (!shown) return;
    const index = Number(el.captureLayer.value);
    const share = shown.explained[index] || [0, 0];
    el.captureSummary.textContent =
      shown.site + ' of layer ' + shown.layers[index] + ' · ' + shown.entries.length +
      ' prompts, each at its last token · the two directions shown hold ' +
      app.pct(share[0] + share[1]) + ' of what differs between them' +
      (share[0] + share[1] === 0 ? ' (nothing differs yet: every prompt is the same here)' : '');
    capturePlaces().forEach(function (place, prompt) {
      ctx.globalAlpha = 0.85;
      ctx.fillStyle = captureColour(shown.entries[prompt].label);
      ctx.beginPath();
      ctx.arc(place.x, place.y, 6, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
  }

  function stopCapturePlay() {
    if (C.captureTimer) clearInterval(C.captureTimer);
    C.captureTimer = null;
    el.capturePlay.textContent = 'play';
  }

  el.captureForm.addEventListener('submit', function (event) {
    event.preventDefault();
    stopCapturePlay();
    const entries = captureEntries();
    if (!entries.length) {
      el.captureSummary.textContent = 'Write at least one prompt.';
      return;
    }
    const done = busy(el.captureSummary, 'running ' + entries.length + (entries.length === 1 ? ' prompt' : ' prompts'),
      submitOf(el.captureForm));
    const body = {
      prompts: entries.map(function (entry) { return entry.text; }),
      site: el.captureSite.value,
    };
    // Two labels, each on two prompts or more: a probe can be fitted.
    const counts = {};
    entries.forEach(function (entry) { counts[entry.label] = (counts[entry.label] || 0) + 1; });
    const names = Object.keys(counts);
    if (names.length === 2 && counts[names[0]] >= 2 && counts[names[1]] >= 2) {
      body.labels = entries.map(function (entry) { return entry.label; });
    }
    app.apiJson('/lens/capture', { method: 'POST', body: JSON.stringify(body) }).then(
      function (reply) {
        done();
        const labels = [];
        entries.forEach(function (entry) { if (labels.indexOf(entry.label) < 0) labels.push(entry.label); });
        C.capture = {
          site: reply.site,
          layers: reply.layers,
          points: reply.projection.points,
          explained: reply.projection.explained,
          entries: entries,
          labels: labels,
          probe: reply.probe || null,
          contrast: reply.contrast || null,
        };
        C.steerPlainFor = null;
        el.steerPlain.textContent = '';
        el.steerSteered.textContent = '';
        el.captureLayer.max = String(reply.layers.length - 1);
        el.captureLayer.value = String(reply.layers.length - 1);
        el.captureLayer.disabled = false;
        el.capturePlay.disabled = false;
        el.captureLegend.textContent = '';
        labels.forEach(function (label) {
          const item = document.createElement('span');
          const dot = document.createElement('i');
          dot.style.background = captureColour(label);
          item.append(dot, label || 'no label');
          el.captureLegend.append(item);
        });
        if (reply.probe) el.captureLayer.value = String(reply.layers.indexOf(reply.probe.best_layer));
        drawCapture();
        drawProbe();
        loadProbeScores();
        describeSteer();
      },
      function (error) {
        done();
        C.capture = null;
        el.captureSummary.textContent = String(error.message || error);
        drawCapture();
        drawProbe();
        describeSteer();
      }
    );
  });
  el.captureLayer.addEventListener('input', function () {
    stopCapturePlay();
    drawCapture();
    drawProbe();
    loadProbeScores();
    describeSteer();
  });

  // The probe of the prompt set: how often it is right, layer by layer, and the last request read by it.

  function probeX(index) {
    const geom = C.geomB;
    const count = C.capture.layers.length;
    return geom.left + (count < 2 ? 0 : index / (count - 1)) * (geom.width - geom.left - geom.right);
  }

  function probeY(accuracy) {
    const geom = C.geomB;
    // The axis runs from 40% to 100%: a coin toss sits near the bottom.
    const share = Math.max(0, Math.min(1, (accuracy - 0.4) / 0.6));
    return geom.height - geom.bottom - share * (geom.height - geom.top - geom.bottom);
  }

  function drawProbe() {
    const shown = C.capture;
    const probe = shown && shown.probe;
    el.probeBox.hidden = !probe;
    if (!probe) return;
    const geom = C.geomB;
    const ctx = sized(el.probeCanvas, geom.width, geom.height);
    const index = Number(el.captureLayer.value);
    ctx.font = '11px ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    [0.5, 0.75, 1].forEach(function (level) {
      ctx.strokeStyle = level === 0.5 ? '#3a4556' : '#232b38';
      ctx.beginPath();
      ctx.moveTo(geom.left, probeY(level));
      ctx.lineTo(geom.width - geom.right, probeY(level));
      ctx.stroke();
      ctx.fillStyle = '#8792a4';
      ctx.textAlign = 'right';
      ctx.fillText((level * 100).toFixed(0) + '%', geom.left - 6, probeY(level));
    });
    ctx.textAlign = 'center';
    ctx.fillText('layer ' + shown.layers[0], probeX(0), geom.height - 8);
    ctx.fillText('layer ' + shown.layers[shown.layers.length - 1], probeX(shown.layers.length - 1) - 14, geom.height - 8);
    ctx.strokeStyle = '#3a4556';
    ctx.beginPath();
    ctx.moveTo(probeX(index), geom.top);
    ctx.lineTo(probeX(index), geom.height - geom.bottom);
    ctx.stroke();
    ctx.strokeStyle = '#5eead4';
    ctx.lineWidth = 2;
    ctx.beginPath();
    probe.accuracy.forEach(function (accuracy, layer) {
      if (layer === 0) ctx.moveTo(probeX(layer), probeY(accuracy));
      else ctx.lineTo(probeX(layer), probeY(accuracy));
    });
    ctx.stroke();
    ctx.lineWidth = 1;
    probe.accuracy.forEach(function (accuracy, layer) {
      ctx.fillStyle = layer === index ? '#ffffff' : '#5eead4';
      ctx.beginPath();
      ctx.arc(probeX(layer), probeY(accuracy), layer === index ? 4.5 : 2.5, 0, Math.PI * 2);
      ctx.fill();
    });
    el.probeSummary.textContent =
      '“' + probe.labels[0] + '” or “' + probe.labels[1] + '”, read off ' + shown.site + ' with a straight line · at layer ' +
      shown.layers[index] + ' it is right on ' + app.pct(probe.accuracy[index]) +
      ' of held-out prompts (50% is a coin toss) · click the curve to move';
  }

  el.probeCanvas.addEventListener('click', function (event) {
    if (!C.capture || !C.capture.probe) return;
    const box = el.probeCanvas.getBoundingClientRect();
    const geom = C.geomB;
    const count = C.capture.layers.length;
    const share = (event.clientX - box.left - geom.left) / (geom.width - geom.left - geom.right);
    el.captureLayer.value = String(Math.max(0, Math.min(count - 1, Math.round(share * (count - 1)))));
    el.captureLayer.dispatchEvent(new Event('input'));
  });

  /// Read the last request with the probe of the layer shown: each token gets the colour of the label the
  /// probe reads there, stronger the surer it is.
  async function loadProbeScores() {
    const shown = C.capture;
    const token = (C.probeToken += 1);
    if (!shown || !shown.probe) return;
    const columns = S.columns.filter(Boolean);
    if (!columns.length) {
      el.probeStrip.textContent = 'Generate some text and the probe reads it here, token by token.';
      return;
    }
    const layer = shown.layers[Number(el.captureLayer.value)];
    try {
      const reply = await app.apiJson('/lens/probe/scores?layer=' + layer + '&positions=' + columns.length);
      if (token !== C.probeToken) return;
      el.probeStrip.textContent = '';
      reply.scores.forEach(function (score, position) {
        const span = document.createElement('span');
        const strength = Math.min(1, Math.abs(score));
        const colour = captureColour(reply.labels[score < 0 ? 0 : 1]);
        // The colour as a tint behind the text, so the text stays readable.
        span.style.background = colour + Math.round(strength * 150 + 16).toString(16).padStart(2, '0');
        span.textContent = columns[position].token.text;
        span.title = '“' + reply.labels[score < 0 ? 0 : 1] + '” (score ' + app.fmt(score) + ')';
        el.probeStrip.append(span);
      });
    } catch (error) {
      if (token !== C.probeToken) return;
      el.probeStrip.textContent = String(error.message || error);
    }
  }
  // Contrast steering: the difference between the two labels' means, added while the model writes.

  function steerLayer() {
    return C.capture.layers[Number(el.captureLayer.value)];
  }

  function describeSteer() {
    const shown = C.capture;
    el.steerBox.hidden = !(shown && shown.contrast);
    if (el.steerBox.hidden) return;
    const index = Number(el.captureLayer.value);
    const strength = Number(el.steerStrength.value);
    const toward = shown.probe.labels[strength < 0 ? 0 : 1];
    const share = shown.contrast.norm[index] / (shown.contrast.stream_norm[index] || 1);
    el.steerSummary.textContent = 'layer ' + shown.layers[index] + ' · strength ' + strength +
      ' towards “' + toward + '” · the direction is ' + Math.round(share * 100) + '% as long as the stream there';
    el.steerSide.textContent = 'steered towards “' + toward + '”';
  }

  function showContinuation(target, prompt, text) {
    target.textContent = '';
    const lead = document.createElement('b');
    lead.textContent = prompt;
    target.append(lead, text);
  }

  function runSteer() {
    if (!C.capture || !C.capture.contrast) return;
    const prompt = el.steerPrompt.value;
    if (!prompt.trim()) return;
    const token = (C.steerToken += 1);
    const layer = steerLayer();
    const known = C.steerPlainFor === prompt;
    describeSteer();
    const done = busy(el.steerSteered, 'writing', submitOf(el.steerForm));
    if (!known) el.steerPlain.textContent = '';
    app.apiJson('/lens/steer/compare', {
      method: 'POST',
      body: JSON.stringify({
        prompt: prompt,
        layer: layer,
        strength: Number(el.steerStrength.value),
        max_tokens: 28,
        steered_only: known,
      }),
    }).then(
      function (reply) {
        done();
        if (token !== C.steerToken) return;
        if (reply.plain !== null) {
          showContinuation(el.steerPlain, prompt, reply.plain);
          C.steerPlainFor = prompt;
        }
        showContinuation(el.steerSteered, prompt, reply.steered);
      },
      function (error) {
        done();
        if (token !== C.steerToken) return;
        el.steerSteered.textContent = String(error.message || error);
      }
    );
  }
  el.steerForm.addEventListener('submit', function (event) {
    event.preventDefault();
    runSteer();
  });
  el.steerStrength.addEventListener('input', describeSteer);
  el.steerStrength.addEventListener('change', runSteer);
  el.steerKeep.addEventListener('click', function () {
    if (!C.capture || !C.capture.contrast) return;
    const layer = steerLayer();
    const site = C.capture.site;
    app.apiJson('/lens/contrast?layer=' + layer).then(function (reply) {
      return app.addIntervention({
        kind: 'steer',
        layer: layer,
        site: site,
        direction: { vector: reply.vector },
        scale: Number(el.steerStrength.value),
      });
    }).then(
      function () { return app.loadInterventions(); },
      function (error) { app.setStatus(String(error.message || error)); }
    );
  });

  el.capturePlay.addEventListener('click', function () {
    if (C.captureTimer) return stopCapturePlay();
    el.capturePlay.textContent = 'stop';
    el.captureLayer.value = '0';
    drawCapture();
    drawProbe();
    describeSteer();
    C.captureTimer = setInterval(function () {
      const next = Number(el.captureLayer.value) + 1;
      if (next > Number(el.captureLayer.max)) return stopCapturePlay();
      el.captureLayer.value = String(next);
      drawCapture();
      drawProbe();
      describeSteer();
      if (next === Number(el.captureLayer.max)) loadProbeScores();
    }, 450);
  });
  el.captureCanvas.addEventListener('mousemove', function (event) {
    if (!C.capture) return hideTip();
    const box = el.captureCanvas.getBoundingClientRect();
    const x = event.clientX - box.left;
    const y = event.clientY - box.top;
    let near = -1;
    let best = 100;
    capturePlaces().forEach(function (place, prompt) {
      const distance = (place.x - x) * (place.x - x) + (place.y - y) * (place.y - y);
      if (distance < best) {
        best = distance;
        near = prompt;
      }
    });
    if (near < 0) return hideTip();
    const entry = C.capture.entries[near];
    showTip(event, (entry.label ? entry.label + '\n' : '') + entry.text);
  });
  el.captureCanvas.addEventListener('mouseleave', hideTip);

  // -------------------------------------------------------------------------------------------
  // The circuit: path patching, drawn as a graph
  // -------------------------------------------------------------------------------------------

  /// The smallest share of the gap a path must close to be drawn.
  const PATH_FLOOR = 0.003;

  function pathKey(layer, head) {
    return layer + '.' + head;
  }

  function pathPlace(key) {
    const geom = C.geomG;
    const graph = C.path;
    if (key === 'out') {
      return {
        x: geom.left + graph.layers * geom.cellW + geom.out / 2,
        y: geom.top + (graph.heads * geom.cellH) / 2,
      };
    }
    const node = graph.nodes[key];
    return {
      x: geom.left + node.layer * geom.cellW + geom.cellW / 2,
      y: geom.top + node.head * geom.cellH + geom.cellH / 2,
    };
  }

  function drawPath() {
    const graph = C.path;
    el.pathWrap.hidden = !graph;
    if (!graph) return;
    const geom = C.geomG;
    const ctx = sized(
      el.pathCanvas,
      geom.left + graph.layers * geom.cellW + geom.out + 60,
      geom.top + graph.heads * geom.cellH + 30
    );
    ctx.font = '11px ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    // Every head as a faint dot, a column per layer.
    for (let layer = 0; layer < graph.layers; layer += 1) {
      ctx.fillStyle = '#8792a4';
      ctx.textAlign = 'center';
      ctx.fillText(String(layer), geom.left + layer * geom.cellW + geom.cellW / 2, 10);
      ctx.fillStyle = '#2b3445';
      for (let head = 0; head < graph.heads; head += 1) {
        ctx.beginPath();
        ctx.arc(geom.left + layer * geom.cellW + geom.cellW / 2,
          geom.top + head * geom.cellH + geom.cellH / 2, 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.fillStyle = '#8792a4';
    ctx.textAlign = 'right';
    ctx.fillText('layer', geom.left - 8, 10);
    for (let head = 0; head < graph.heads; head += 1) {
      ctx.fillText('head ' + head, geom.left - 8, geom.top + head * geom.cellH + geom.cellH / 2);
    }
    const most = graph.edges.reduce(function (top, edge) { return Math.max(top, Math.abs(edge.effect)); }, 1e-6);
    graph.edges.forEach(function (edge) {
      const from = pathPlace(edge.from);
      const to = pathPlace(edge.to);
      ctx.strokeStyle = edge.effect >= 0 ? 'rgba(86, 239, 225, 0.75)' : 'rgba(240, 122, 214, 0.75)';
      ctx.lineWidth = 1 + 6 * Math.abs(edge.effect) / most;
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      // Bend the line so that paths between the same columns do not lie on each other.
      ctx.quadraticCurveTo((from.x + to.x) / 2, (from.y + to.y) / 2 - 18, to.x, to.y);
      ctx.stroke();
    });
    ctx.lineWidth = 1;
    Object.keys(graph.nodes).forEach(function (key) {
      const node = graph.nodes[key];
      const place = pathPlace(key);
      ctx.fillStyle = node.traced ? '#e2e8f0' : '#94a3b8';
      ctx.beginPath();
      ctx.arc(place.x, place.y, 6, 0, Math.PI * 2);
      ctx.fill();
      if (node.tracing) {
        // The head being traced wears a ring.
        ctx.strokeStyle = '#f5c542';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(place.x, place.y, 10, 0, Math.PI * 2);
        ctx.stroke();
        ctx.lineWidth = 1;
      }
      ctx.fillStyle = '#e2e8f0';
      ctx.textAlign = 'left';
      ctx.fillText(key, place.x + 8, place.y - 8);
    });
    const out = pathPlace('out');
    ctx.fillStyle = '#f5c542';
    ctx.beginPath();
    ctx.arc(out.x, out.y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.textAlign = 'left';
    ctx.fillText('“' + app.displayToken(graph.answer) + '”', out.x + 11, out.y);
  }

  function askPath(receiver) {
    const body = Object.assign({}, C.path.body);
    if (receiver) body.receiver = receiver;
    return app.apiJson('/lens/path', { method: 'POST', body: JSON.stringify(body) });
  }

  /// Add the strongest senders into `to` ('out' or a node's key) to the graph; answer with the new nodes.
  function addSenders(reply, to, width) {
    const graph = C.path;
    const gap = reply.source_metric - reply.target_metric;
    const ranked = reply.values.map(function (value, index) {
      return { index: index, effect: gap === 0 ? 0 : (value - reply.target_metric) / gap };
    }).sort(function (a, b) { return Math.abs(b.effect) - Math.abs(a.effect); });
    const fresh = [];
    const name = function (entry) {
      return pathKey(Math.floor(entry.index / reply.heads), entry.index % reply.heads);
    };
    // What this trace found, in words: a trace that draws nothing must still say so.
    const drawn = ranked.slice(0, width).filter(function (entry) { return Math.abs(entry.effect) >= PATH_FLOOR; });
    const into = to === 'out' ? 'the output' : 'head ' + to;
    graph.found = drawn.length
      ? 'into ' + into + ': ' + drawn.map(function (entry) {
          return name(entry) + ' (' + percent(entry.effect) + ')';
        }).join(', ')
      : 'no head feeds ' + into + ' by ' + percent(PATH_FLOOR) + ' of the gap or more; the strongest is ' +
        name(ranked[0]) + ' at ' + percent(ranked[0].effect);
    ranked.slice(0, width).forEach(function (entry) {
      // A path that closes next to nothing of the gap is not worth a line.
      if (Math.abs(entry.effect) < PATH_FLOOR) return;
      const layer = Math.floor(entry.index / reply.heads);
      const head = entry.index % reply.heads;
      const key = pathKey(layer, head);
      if (!graph.nodes[key]) {
        graph.nodes[key] = { layer: layer, head: head, traced: false };
        fresh.push(key);
      }
      if (!graph.edges.some(function (edge) { return edge.from === key && edge.to === to; })) {
        graph.edges.push({ from: key, to: to, effect: entry.effect });
      }
    });
    return fresh;
  }

  async function traceInto(key, width) {
    const node = C.path.nodes[key];
    if (node.traced) return [];
    if (node.layer === 0) {
      node.traced = true;
      C.path.found = 'head ' + key + ' is in the first layer: no head comes before it';
      return [];
    }
    node.tracing = true;
    drawPath();
    try {
      const reply = await askPath({ layer: node.layer, head: node.head });
      node.traced = true;
      return addSenders(reply, key, width);
    } finally {
      node.tracing = false;
    }
  }

  /// Say what the graph shows. `tracing` names what is being traced now; `found` what the last trace
  /// found.
  function describePath(tracing, found) {
    const graph = C.path;
    if (C.pathDone) C.pathDone();
    C.pathDone = null;
    const name = 'logit(“' + app.displayToken(graph.answer) + '”)' +
      (graph.wrong ? ' − logit(“' + app.displayToken(graph.wrong) + '”)' : '');
    el.pathSummary.textContent = name + ' · ' + Object.keys(graph.nodes).length +
      ' heads, ' + graph.edges.length + ' paths · a line is how much of the gap between the prompts the ' +
      'path closes · click a head to trace what feeds it';
    if (found || tracing) {
      const note = document.createElement('div');
      note.textContent = found || '';
      el.pathSummary.append(note);
      if (tracing) C.pathDone = busy(note, tracing, submitOf(el.pathForm));
    }
  }

  function percent(effect) {
    return (effect * 100).toFixed(Math.abs(effect) < 0.1 ? 1 : 0) + '%';
  }

  el.pathForm.addEventListener('submit', async function (event) {
    event.preventDefault();
    const token = (C.pathToken += 1);
    const width = Math.max(1, Math.min(8, Number(el.pathWidth.value) || 4));
    const depth = Math.max(1, Math.min(4, Number(el.pathDepth.value) || 2));
    const body = {
      source: el.patchSource.value,
      target: el.patchTarget.value,
      answer: el.patchAnswer.value,
    };
    if (el.patchWrong.value) body.wrong = el.patchWrong.value;
    if (C.pathDone) C.pathDone();
    C.path = { body: body, nodes: {}, edges: [], layers: 0, heads: 0 };
    C.pathDone = busy(el.pathSummary, 'tracing the paths to the output', submitOf(el.pathForm));
    try {
      const direct = await askPath(null);
      if (token !== C.pathToken) return;
      Object.assign(C.path, {
        layers: direct.layers, heads: direct.heads, answer: direct.answer, wrong: direct.wrong,
      });
      let frontier = addSenders(direct, 'out', width);
      drawPath();
      if (!frontier.length) {
        // Nothing to draw must still be said: the same prompts twice, most often.
        const same = Math.abs(direct.source_metric - direct.target_metric) < 1e-6;
        describePath(null, same
          ? 'the two prompts give the same answer, so no path carries a difference: make them differ ' +
            'in the one thing you are tracing'
          : C.path.found);
        return;
      }
      for (let step = 1; step < depth; step += 1) {
        const next = [];
        for (const key of frontier) {
          describePath('tracing what feeds head ' + key, null);
          const fresh = await traceInto(key, width);
          if (token !== C.pathToken) return;
          fresh.forEach(function (found) { next.push(found); });
          drawPath();
        }
        frontier = next;
      }
      describePath(null, null);
    } catch (error) {
      if (C.pathDone) C.pathDone();
      C.pathDone = null;
      if (token !== C.pathToken) return;
      C.path = null;
      el.pathSummary.textContent = String(error.message || error);
      drawPath();
    }
  });

  function pathNodeAt(event) {
    if (!C.path) return null;
    const box = el.pathCanvas.getBoundingClientRect();
    const x = event.clientX - box.left;
    const y = event.clientY - box.top;
    return Object.keys(C.path.nodes).find(function (key) {
      const place = pathPlace(key);
      return (place.x - x) * (place.x - x) + (place.y - y) * (place.y - y) <= 81;
    }) || null;
  }
  el.pathCanvas.addEventListener('mousemove', function (event) {
    const key = pathNodeAt(event);
    if (!key) return hideTip();
    const lines = ['head ' + C.path.nodes[key].head + ' of layer ' + C.path.nodes[key].layer];
    C.path.edges.forEach(function (edge) {
      const share = (edge.effect * 100).toFixed(0) + '% of the gap';
      if (edge.from === key) lines.push('→ ' + (edge.to === 'out' ? 'the output' : edge.to) + ': ' + share);
      if (edge.to === key) lines.push('← ' + edge.from + ': ' + share);
    });
    if (!C.path.nodes[key].traced) lines.push('click to trace what feeds it');
    showTip(event, lines.join('\n'));
  });
  el.pathCanvas.addEventListener('mouseleave', hideTip);
  el.pathCanvas.addEventListener('click', function (event) {
    const key = pathNodeAt(event);
    if (!key || C.path.nodes[key].traced) return;
    const token = C.pathToken;
    const width = Math.max(1, Math.min(8, Number(el.pathWidth.value) || 4));
    if (C.pathDone) return;
    describePath('tracing what feeds head ' + key, null);
    traceInto(key, width).then(
      function () {
        if (token !== C.pathToken) return;
        drawPath();
        describePath(null, C.path.found);
      },
      function (error) {
        if (token !== C.pathToken) return;
        drawPath();
        describePath(null, String(error.message || error));
      }
    );
  });

  // -------------------------------------------------------------------------------------------
  // Sparse autoencoder features
  // -------------------------------------------------------------------------------------------

  function dictionaries() {
    return (S.info && S.info.dictionaries) || [];
  }

  function chosenDictionary() {
    const name = el.featuresDictionary.value;
    return dictionaries().find(function (entry) { return entry.name === name; }) || null;
  }

  /// The active changes to one feature of the dictionary shown.
  function featureChanges(feature) {
    const name = el.featuresDictionary.value;
    return S.interventions.filter(function (entry) {
      return (entry.kind === 'scale_feature' || entry.kind === 'steer_feature') &&
        entry.dictionary === name && entry.feature === feature;
    });
  }

  function chips(tokens, down) {
    const box = document.createElement('div');
    box.className = 'chips' + (down ? ' down' : '');
    tokens.forEach(function (token) {
      const chip = document.createElement('span');
      chip.textContent = app.displayToken(token);
      chip.title = (token.logit >= 0 ? '+' : '') + app.fmt(token.logit) + ' on its logit, per unit of the feature';
      box.append(chip);
    });
    return box;
  }

  /// A corpus text with each token tinted by how strongly the feature fires on it.
  function exampleLine(example) {
    const line = document.createElement('p');
    line.className = 'feature-example';
    const most = Math.max.apply(null, example.activations.concat([1e-6]));
    example.tokens.forEach(function (token, index) {
      const span = document.createElement('span');
      const strength = example.activations[index] / most;
      span.textContent = token.text;
      if (strength > 0.02) {
        span.style.background = 'rgba(79, 209, 197, ' + (0.12 + 0.6 * strength).toFixed(2) + ')';
        span.title = 'activation ' + app.fmt(example.activations[index]);
      }
      line.append(span);
    });
    return line;
  }

  function exampleText(example) {
    return example.tokens.map(function (token) { return token.text; }).join('');
  }

  function drawFeatures() {
    const shown = C.features;
    el.featuresList.textContent = '';
    if (!shown) return;
    const most = shown.hits.reduce(function (top, hit) { return Math.max(top, hit.activation); }, 1e-6);
    shown.hits.forEach(function (hit) {
      const row = document.createElement('div');
      row.className = 'feature-row' + (C.feature && C.feature.feature === hit.feature ? ' chosen' : '') +
        (featureChanges(hit.feature).length ? ' changed' : '');
      const id = document.createElement('span');
      id.className = 'feature-id';
      id.textContent = '#' + hit.feature + ' · ' + app.fmt(hit.activation);
      const bar = document.createElement('span');
      bar.className = 'feature-bar';
      bar.style.width = Math.round(60 * hit.activation / most) + 'px';
      const about = document.createElement('div');
      about.className = 'feature-about';
      about.append(chips(hit.promotes, false));
      const text = document.createElement('span');
      text.className = 'muted';
      text.textContent = hit.examples.length ? exampleText(hit.examples[0]) : 'fires on no text of the corpus';
      about.append(text);
      row.append(id, bar, about);
      row.addEventListener('click', function () { openFeature(hit.feature); });
      el.featuresList.append(row);
    });
  }

  async function loadFeatures() {
    const token = (C.featuresToken += 1);
    const dictionary = chosenDictionary();
    const pin = S.selected;
    if (!dictionary) return;
    if (!pin || !S.columns[pin.position]) {
      C.features = null;
      el.featuresTitle.textContent = 'pin a token to see the features that fire on it';
      drawFeatures();
      return;
    }
    const done = busy(el.featuresTitle, 'reading the features', null);
    try {
      const reply = await app.apiJson('/lens/features?dictionary=' + encodeURIComponent(dictionary.name) +
        '&position=' + pin.position + '&top=16');
      done();
      if (token !== C.featuresToken) return;
      C.features = reply;
      el.featuresTitle.textContent = dictionary.site + ' of layer ' + dictionary.layer + ' at “' +
        app.displayToken(S.columns[pin.position].token) + '” · ' + reply.active + ' of ' +
        dictionary.features + ' features fire · they rebuild ' + app.pct(reply.explained) +
        ' of the activation' + (pin.position === 0 ? ' · the first token reads poorly' : '');
      drawFeatures();
    } catch (error) {
      done();
      if (token !== C.featuresToken) return;
      C.features = null;
      el.featuresTitle.textContent = String(error.message || error);
      drawFeatures();
    }
  }

  function changeFeature(feature, body) {
    const active = featureChanges(feature).filter(function (entry) { return entry.kind === body.kind; });
    const cleared = Promise.all(active.map(function (entry) { return app.removeIntervention(entry.id); }));
    const done = body.off
      ? cleared
      : cleared.then(function () {
          return app.apiJson('/lens/interventions', { method: 'POST', body: JSON.stringify(body) });
        });
    done.then(
      function () { return app.loadInterventions(); },
      function (error) { app.setStatus(String(error.message || error)); }
    );
  }

  function drawFeature() {
    const shown = C.feature;
    const box = el.featureDetail;
    box.textContent = '';
    if (!shown) return;
    const name = el.featuresDictionary.value;
    const changes = featureChanges(shown.feature);
    const removed = changes.some(function (entry) { return entry.kind === 'scale_feature'; });
    const steered = changes.find(function (entry) { return entry.kind === 'steer_feature'; });
    const title = document.createElement('strong');
    title.textContent = 'feature #' + shown.feature;
    const tools = document.createElement('div');
    tools.className = 'feature-tools';
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = removed ? 'bring back' : 'remove';
    remove.title = 'Take this feature out of the stream at every token (or put it back).';
    remove.addEventListener('click', function () {
      changeFeature(shown.feature, {
        kind: 'scale_feature', dictionary: name, feature: shown.feature, factor: 0, off: removed,
      });
    });
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = '0';
    slider.max = '80';
    slider.step = '2';
    slider.value = String(steered ? steered.scale : 0);
    const amount = document.createElement('span');
    amount.className = 'muted';
    const say = function () {
      amount.textContent = Number(slider.value) === 0 ? 'steer: off' : 'steer: add ' + slider.value + ' × its direction';
    };
    say();
    slider.addEventListener('input', say);
    slider.addEventListener('change', function () {
      const scale = Number(slider.value);
      changeFeature(shown.feature, {
        kind: 'steer_feature', dictionary: name, feature: shown.feature, scale: scale, off: scale === 0,
      });
    });
    tools.append(remove, slider, amount);
    box.append(title, tools);
    const heading = function (text) {
      const h = document.createElement('h4');
      h.textContent = text;
      return h;
    };
    box.append(heading('pushes the model towards'), chips(shown.promotes, false));
    box.append(heading('and away from'), chips(shown.suppresses, true));
    box.append(heading('fires most on (out of ' + shown.corpus + ' built-in texts)'));
    if (!shown.examples.length) {
      const none = document.createElement('p');
      none.className = 'muted';
      none.textContent = 'None of the built-in texts makes it fire.';
      box.append(none);
    }
    shown.examples.forEach(function (example) { box.append(exampleLine(example)); });
  }

  function openFeature(feature) {
    const token = (C.featureToken += 1);
    const name = el.featuresDictionary.value;
    app.apiJson('/lens/feature?dictionary=' + encodeURIComponent(name) + '&feature=' + feature + '&top=8').then(
      function (reply) {
        if (token !== C.featureToken) return;
        C.feature = reply;
        drawFeature();
        drawFeatures();
      },
      function (error) {
        if (token !== C.featureToken) return;
        el.featureDetail.textContent = String(error.message || error);
      }
    );
  }

  /// Fill the dictionary select when the model (and so its dictionaries) changes.
  function syncDictionaries() {
    const list = dictionaries();
    const key = (S.info ? S.info.name : '') + '|' + list.map(function (entry) { return entry.name; }).join(',');
    el.featuresPanel.hidden = !list.length;
    if (key === C.dictionaries) return false;
    C.dictionaries = key;
    el.featuresDictionary.textContent = '';
    list.forEach(function (entry) {
      const option = document.createElement('option');
      option.value = entry.name;
      option.textContent = entry.name + ' (' + entry.site + ', layer ' + entry.layer + ')';
      el.featuresDictionary.append(option);
    });
    C.features = null;
    C.feature = null;
    drawFeatures();
    drawFeature();
    return true;
  }
  el.featuresDictionary.addEventListener('change', function () {
    C.feature = null;
    drawFeature();
    loadFeatures();
  });

  // -------------------------------------------------------------------------------------------
  // Following the rest of the dashboard
  // -------------------------------------------------------------------------------------------

  function update(kind) {
    el.patchPanel.hidden = !has('patch');
    el.pathPanel.hidden = !has('path');
    el.capturePanel.hidden = !has('capture');
    if (kind === 'start') drawCapture();
    if (kind === 'reset') {
      C.attention = null;
      C.attentionToken += 1;
      drawAttention();
    }
    if (kind === 'reset') {
      C.attribution = null;
      C.attributionToken += 1;
      drawAttribution();
    }
    const fresh = syncDictionaries();
    if (kind === 'reset') {
      C.features = null;
      C.featuresToken += 1;
      drawFeatures();
    }
    if (kind === 'done' || kind === 'select') {
      loadAttention();
      loadAttribution();
      loadFeatures();
    } else if (fresh) {
      loadFeatures();
    }
    if (kind === 'interventions') {
      drawFeatures();
      drawFeature();
    }
    if (kind === 'done') loadProbeScores();
    if (kind === 'interventions') {
      drawAttention();
      // An intervention changes what every part writes.
      loadAttribution();
    }
  }

  // views.js owns the hook app.js calls; stand behind it.
  const views = window.tensorlensViews;
  if (views) {
    const inner = views.update;
    views.update = function (kind) {
      inner(kind);
      update(kind);
    };
  } else {
    window.tensorlensViews = { update: update };
  }
  window.tensorlensCircuits = { state: C, update: update };
  update('start');
  loadAttention();
  loadAttribution();
})();
