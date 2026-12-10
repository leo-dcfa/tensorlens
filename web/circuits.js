// TensorLens dashboard, the circuit tools: the attention pattern of the pinned cell (which earlier tokens each
// head read from) and activation patching between two prompts. Plain JavaScript like app.js, which this file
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
    patchPanel: document.getElementById('patch-panel'),
    patchForm: document.getElementById('patch-form'),
    patchSource: document.getElementById('patch-source'),
    patchTarget: document.getElementById('patch-target'),
    patchAnswer: document.getElementById('patch-answer'),
    patchWrong: document.getElementById('patch-wrong'),
    patchSite: document.getElementById('patch-site'),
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
    /// The last sweep, as the server answered it.
    patch: null,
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
    for (let head = 0; head < shown.heads; head += 1) names.push('head ' + head);
    rowLabels(ctx, geom, names, function (head) {
      return headAblations(shown.layer, head).length ? '#f97848' : '#8792a4';
    });
    for (let head = 0; head < shown.heads; head += 1) {
      const off = headAblations(shown.layer, head).length > 0;
      for (let source = 0; source < shown.sources; source += 1) {
        const weight = shown.weights[head * shown.sources + source];
        // The square root keeps weak links visible beside a head that reads one token only.
        ctx.fillStyle = app.ramp(Math.sqrt(weight));
        ctx.globalAlpha = off ? 0.35 : 1;
        ctx.fillRect(
          geom.left + source * geom.cellW,
          geom.top + head * geom.cellH,
          geom.cellW - 1,
          geom.cellH - 1
        );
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
      el.attentionTitle.textContent =
        'what “' + app.displayToken(S.columns[pin.position].token) + '” (position ' + pin.position +
        ') read in layer ' + C.attention.layer + ' · click a head’s name to switch it off';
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
      '): ' + app.pct(weight));
  });
  el.attentionCanvas.addEventListener('mouseleave', hideTip);
  el.attentionCanvas.addEventListener('click', function (event) {
    const shown = C.attention;
    const hit = shown && cellAt(el.attentionCanvas, C.geomA, shown.heads, shown.sources, event);
    if (!hit || hit.column >= 0) return;
    const active = headAblations(shown.layer, hit.row);
    const done = active.length
      ? Promise.all(active.map(function (entry) { return app.removeIntervention(entry.id); }))
          .then(app.loadInterventions)
      : app.addIntervention({ kind: 'scale_head', layer: shown.layer, head: hit.row, factor: 0 });
    done.then(
      function () {
        app.setStatus(active.length
          ? 'head ' + hit.row + ' of layer ' + shown.layer + ' is back on'
          : 'head ' + hit.row + ' of layer ' + shown.layer + ' is off: Generate again to see what changes');
      },
      function (error) { app.setStatus(String(error.message || error)); }
    );
  });

  // -------------------------------------------------------------------------------------------
  // Patching: run the target prompt once per cell with one activation taken from the source prompt
  // -------------------------------------------------------------------------------------------

  function patchGrid() {
    if (!C.patch) return null;
    const site = el.patchSite.value;
    return C.patch.grids.find(function (grid) { return grid.site === site; }) || null;
  }

  /// 0 for a patch that changes nothing, 1 for one that brings the source's answer back in full.
  function restored(value) {
    const span = C.patch.source_metric - C.patch.target_metric;
    return span === 0 ? 0 : (value - C.patch.target_metric) / span;
  }

  /// Teal for a patch that moves the answer towards the source, orange for one that moves it away.
  function patchColour(fraction) {
    const strength = Math.min(1, Math.abs(fraction));
    const lightness = 9 + 46 * Math.pow(strength, 0.7);
    return 'hsl(' + (fraction >= 0 ? 172 : 16) + ', ' + (30 + 50 * strength).toFixed(0) + '%, ' +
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
    const name = 'logit(“' + app.displayToken(patch.answer) + '”)' +
      (patch.wrong ? ' − logit(“' + app.displayToken(patch.wrong) + '”)' : '');
    return name + ': ' + app.fmt(patch.target_metric) + ' on the target, ' + app.fmt(patch.source_metric) +
      ' on the source. A cell is how much of that gap one patch closes, in percent.';
  }

  el.patchForm.addEventListener('submit', function (event) {
    event.preventDefault();
    const body = {
      source: el.patchSource.value,
      target: el.patchTarget.value,
      answer: el.patchAnswer.value,
    };
    if (el.patchWrong.value) body.wrong = el.patchWrong.value;
    el.patchSummary.textContent = 'patching…';
    app.apiJson('/lens/patch', { method: 'POST', body: JSON.stringify(body) }).then(
      function (reply) {
        C.patch = reply;
        el.patchSummary.textContent = describeMetric();
        drawPatch();
      },
      function (error) {
        C.patch = null;
        el.patchSummary.textContent = String(error.message || error);
        drawPatch();
      }
    );
  });
  el.patchSite.addEventListener('change', drawPatch);
  el.patchCanvas.addEventListener('mousemove', function (event) {
    const grid = patchGrid();
    const hit = grid && cellAt(el.patchCanvas, C.geomP, grid.rows, grid.columns, event);
    if (!hit || hit.column < 0) return hideTip();
    const value = grid.values[hit.row * grid.columns + hit.column];
    const where = grid.site === 'head'
      ? 'head ' + hit.column + ' of layer ' + hit.row + ', at every position'
      : grid.site + ' of layer ' + hit.row + ' at “' + app.displayToken(C.patch.target_tokens[hit.column]) +
        '” (position ' + hit.column + ')';
    showTip(event, 'patched: ' + where + '\nthe metric becomes ' + app.fmt(value) + ' (' +
      (restored(value) * 100).toFixed(0) + '% of the way to the source)');
  });
  el.patchCanvas.addEventListener('mouseleave', hideTip);

  // -------------------------------------------------------------------------------------------
  // Following the rest of the dashboard
  // -------------------------------------------------------------------------------------------

  function update(kind) {
    el.patchPanel.hidden = !has('patch');
    if (kind === 'reset') {
      C.attention = null;
      C.attentionToken += 1;
      drawAttention();
    }
    if (kind === 'done' || kind === 'select') loadAttention();
    if (kind === 'interventions') drawAttention();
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
})();
