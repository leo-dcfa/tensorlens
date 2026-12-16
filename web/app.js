// TensorLens dashboard. Plain JavaScript, no build step, no framework, no network calls except to the server
// that served this file.
(function () {
  'use strict';

  const KEY_STORAGE = 'tensorlens.key';
  const CELL_W = 24;
  // Rows share about this much height: a 6-layer model gets tall cells, a 48-visit one compact ones.
  const FLOW_HEIGHT = 720;
  const CELL_H_MIN = 15;
  const CELL_H_MAX = 40;
  const GUTTER = 150;
  const HEADER = 92;
  const MAX_COLUMNS = 400;
  // Tokens per sublayer the write lens is asked for: enough to find a word behind a token that is not one, and
  // often the token that came next behind the ones a write raised more.
  const WRITES_TOP_K = 8;
  // One cell of the experts grid (layer by expert).
  const EXPERT_W = 11;
  const EXPERT_H = 22;

  // A key in the address bar is used once, stored, and stripped so it does not sit in history; after that the
  // stored key wins, so a freshly entered key replaces a stale one from a bookmark.
  const apiKey = (function () {
    const fromUrl = new URLSearchParams(window.location.search).get('key');
    const stored = window.localStorage.getItem(KEY_STORAGE);
    if (fromUrl) {
      if (!stored) window.localStorage.setItem(KEY_STORAGE, fromUrl);
      try {
        const url = new URL(window.location.href);
        url.searchParams.delete('key');
        window.history.replaceState({}, '', url.toString());
      } catch (error) {
        // Older browsers without history.replaceState can keep the URL.
      }
    }
    return stored || fromUrl || '';
  })();

  function byId(id) {
    return document.getElementById(id);
  }

  const dom = {
    prompt: byId('prompt'),
    maxTokens: byId('max-tokens'),
    rawMode: byId('raw-mode'),
    modelSettings: byId('model-settings'),
    modelSelect: byId('model-select'),
    generate: byId('generate'),
    stop: byId('stop'),
    status: byId('status'),
    answer: byId('answer'),
    colourMode: byId('colour-mode'),
    normScale: byId('norm-scale'),
    flowWrap: byId('flow-wrap'),
    flow: byId('flow'),
    tooltip: byId('tooltip'),
    cellTitle: byId('cell-title'),
    cellDetail: byId('cell-detail'),
    experts: byId('experts'),
    expertsWrap: byId('experts-wrap'),
    expertTooltip: byId('expert-tooltip'),
    modelName: byId('model-name'),
    conn: byId('conn'),
    interventionList: byId('intervention-list'),
    clearInterventions: byId('clear-interventions'),
    kernelTable: byId('kernel-table'),
    tensorTable: byId('tensor-table'),
    tensorStats: byId('tensor-stats'),
  };

  const state = {
    info: null,
    /// The schedule the grid is drawing: the one that produced the current request's traces.
    visits: [],
    /// The last schedule the engine reported, and the longest one we have seen (for fitting other lengths).
    liveVisits: [],
    baseVisits: [],
    columns: [],
    geom: null,
    fullRedraw: true,
    dirty: new Set(),
    drawScheduled: false,
    expertsScheduled: false,
    max: { resid: 1, attn: 1, mlp: 1 },
    expertCounts: new Map(),
    expertMax: 1,
    selected: null,
    interventions: [],
    ablated: new Set(),
    colour: 'resid',
    generating: false,
    answer: '',
    controller: null,
    socket: null,
    retry: 0,
    keyPrompted: false,
  };

  // -------------------------------------------------------------------------------------------
  // Talking to the server
  // -------------------------------------------------------------------------------------------

  /// What the user typed, without the spaces that come with a paste. Blank is no key.
  function cleanKey(value) {
    return typeof value === 'string' ? value.trim() : '';
  }

  function requestKey() {
    if (state.keyPrompted) return;
    state.keyPrompted = true;
    const entered = cleanKey(window.prompt('This tensorlens server needs an API key:'));
    if (entered) {
      window.localStorage.setItem(KEY_STORAGE, entered);
      window.location.reload();
    }
  }

  async function api(path, options) {
    const settings = Object.assign({}, options || {});
    const headers = Object.assign({}, settings.headers || {});
    if (apiKey) headers.Authorization = 'Bearer ' + apiKey;
    if (settings.body !== undefined) headers['Content-Type'] = 'application/json';
    settings.headers = headers;
    const response = await window.fetch(path, settings);
    if (response.status === 401) {
      requestKey();
      throw new Error('unauthorized');
    }
    return response;
  }

  async function apiJson(path, options) {
    const response = await api(path, options);
    if (!response.ok) {
      let message = response.status + ' ' + response.statusText;
      try {
        const body = await response.json();
        if (body && body.error && body.error.message) message = body.error.message;
      } catch (error) {
        // The body was not JSON; the status line is all we have.
      }
      throw new Error(message);
    }
    if (response.status === 204) return null;
    return response.json();
  }

  function postJson(path, value) {
    return apiJson(path, { method: 'POST', body: JSON.stringify(value) });
  }

  function setStatus(text) {
    dom.status.textContent = text;
  }

  // -------------------------------------------------------------------------------------------
  // Small helpers
  // -------------------------------------------------------------------------------------------

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function fmt(value) {
    if (typeof value !== 'number' || !isFinite(value)) return '–';
    return value.toFixed(2);
  }

  function weight(value) {
    if (typeof value !== 'number' || !isFinite(value)) return '–';
    return value.toFixed(2);
  }

  function pct(value) {
    if (typeof value !== 'number' || !isFinite(value)) return '–';
    return (value * 100).toFixed(1) + '%';
  }

  function bytes(value) {
    const units = ['B', 'KB', 'MB', 'GB'];
    let size = value;
    let unit = 0;
    while (size >= 1024 && unit < units.length - 1) {
      size /= 1024;
      unit += 1;
    }
    return size.toFixed(unit === 0 ? 0 : 1) + ' ' + units[unit];
  }

  function visitLabel(info) {
    if (!info) return 'visit';
    switch (info.stage) {
      case 'prelude':
        return 'prelude';
      case 'core':
        return 'core pass ' + (info.pass + 1);
      case 'coda':
        return 'coda';
      default:
        return 'plain';
    }
  }

  /// Whether the model being served offers something beyond the three sites.
  function hasFeature(name) {
    return !!(state.info && state.info.features && state.info.features.indexOf(name) >= 0);
  }

  /// What one sublayer wrote, as the tokens it raised most: `"a" "b" "c"`.
  function writtenText(written, count) {
    return (written || [])
      .slice(0, count)
      .map(function (entry) {
        return JSON.stringify(entry.token.text);
      })
      .join(' ');
  }

  function displayToken(token) {
    if (!token) return '';
    return String(token.text).replace(/ /g, '·').replace(/[\n\r\t]/g, '↵');
  }

  function barRow(label, fraction, valueText, extra) {
    const row = node('div', 'bar-row' + (extra ? ' ' + extra : ''));
    row.append(node('span', 'label', label));
    const track = node('div', 'bar-track');
    const fill = node('div', 'bar-fill' + (extra === 'expert-row' ? ' alt' : ''));
    fill.style.width = Math.max(0, Math.min(1, fraction)) * 100 + '%';
    track.append(fill);
    row.append(track);
    row.append(node('span', 'value', valueText));
    return row;
  }

  // -------------------------------------------------------------------------------------------
  // The token flow canvas
  // -------------------------------------------------------------------------------------------

  function geometry() {
    let positions = state.columns.length;
    let visits = state.visits.length;
    for (const column of state.columns) {
      if (column && column.visits && column.visits.length > visits) visits = column.visits.length;
    }
    if (visits < 1) visits = 1;
    const cellH = Math.max(CELL_H_MIN, Math.min(CELL_H_MAX, Math.floor(FLOW_HEIGHT / visits)));
    return {
      left: GUTTER,
      header: HEADER,
      cellW: CELL_W,
      cellH: cellH,
      positions: positions,
      visits: visits,
      width: GUTTER + Math.max(positions, 1) * CELL_W,
      height: HEADER + visits * cellH,
    };
  }

  function ensureCanvas(force) {
    const geom = geometry();
    const previous = state.geom;
    const changed =
      !previous ||
      force ||
      previous.width !== geom.width ||
      previous.height !== geom.height ||
      previous.visits !== geom.visits;
    state.geom = geom;
    if (!changed) return geom;
    const ratio = window.devicePixelRatio || 1;
    dom.flow.width = Math.max(1, Math.round(geom.width * ratio));
    dom.flow.height = Math.max(1, Math.round(geom.height * ratio));
    dom.flow.style.width = geom.width + 'px';
    dom.flow.style.height = geom.height + 'px';
    dom.flow.getContext('2d').setTransform(ratio, 0, 0, ratio, 0, 0);
    // The grid's layout, for anything outside this script that needs to point at a cell.
    if (dom.flow.dataset) {
      dom.flow.dataset.left = geom.left;
      dom.flow.dataset.header = geom.header;
      dom.flow.dataset.cellW = geom.cellW;
      dom.flow.dataset.cellH = geom.cellH;
    }
    state.fullRedraw = true;
    return geom;
  }

  function scheduleDraw() {
    if (state.drawScheduled) return;
    state.drawScheduled = true;
    window.requestAnimationFrame(function () {
      state.drawScheduled = false;
      flushDraw();
    });
  }

  function markDirty(index) {
    state.dirty.add(index);
    scheduleDraw();
  }

  function flushDraw() {
    const geom = ensureCanvas(false);
    const ctx = dom.flow.getContext('2d');
    if (state.fullRedraw) {
      ctx.clearRect(0, 0, geom.width, geom.height);
      drawGutter(geom);
      state.dirty.clear();
      for (let index = 0; index < geom.positions; index += 1) state.dirty.add(index);
      state.fullRedraw = false;
    }
    for (const index of state.dirty) drawColumn(geom, index);
    state.dirty.clear();
  }

  function drawGutter(geom) {
    const ctx = dom.flow.getContext('2d');
    ctx.clearRect(0, 0, geom.left, geom.height);
    ctx.fillStyle = '#0e1117';
    ctx.fillRect(0, 0, geom.left, geom.height);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = '12px ui-monospace, monospace';
    for (let row = 0; row < geom.visits; row += 1) {
      const info = state.visits[row];
      const previous = row > 0 ? state.visits[row - 1] : null;
      const y = geom.header + row * geom.cellH;
      if (info && (!previous || previous.stage !== info.stage || previous.pass !== info.pass)) {
        ctx.fillStyle = '#8792a4';
        ctx.fillText(visitLabel(info), 6, y + geom.cellH / 2);
        ctx.fillStyle = '#1b2029';
        ctx.fillRect(0, y, geom.left, 1);
      }
      if (info) {
        ctx.fillStyle = info.local_attention ? '#7c6bd6' : '#4a5464';
        ctx.textAlign = 'right';
        ctx.fillText(String(info.layer), geom.left - 6, y + geom.cellH / 2);
        ctx.textAlign = 'left';
      }
    }
    ctx.fillStyle = '#1b2029';
    ctx.fillRect(geom.left - 1, geom.header, 1, geom.height - geom.header);
  }

  /// The token the model actually went on to produce here: the next column's token. Only the last column has
  /// no next token, and there the top of its next-token distribution is the best answer we have.
  function chosenTokenId(position) {
    const next = state.columns[position + 1];
    if (next && next.token) return next.token.id;
    const column = state.columns[position];
    if (column && column.next && column.next[0]) return column.next[0].token.id;
    return null;
  }

  function colourFor(trace, column) {
    if (state.colour === 'intervened') return trace.intervened ? '#ef4444' : '#171c26';
    if (state.colour === 'agreement') {
      const chosen = chosenTokenId(column.position);
      let prob = 0;
      if (trace.lens) {
        for (const candidate of trace.lens) {
          if (candidate.token.id === chosen) {
            prob = candidate.prob;
            break;
          }
        }
      }
      return ramp(prob / 0.9);
    }
    const key = state.colour;
    const value = trace[key + '_norm'] || 0;
    if (dom.normScale.value === 'fixed') return ramp(value / 30);
    return ramp(value / (state.max[key] || 1));
  }

  // Dark to bright through the model's own colours, as in the 3D view: navy, teal, blue, violet, pink, gold.
  // Each stop is brighter than the one before, so brighter always means more.
  const RAMP = [
    [0, [13, 20, 36]],
    [0.16, [16, 53, 69]],
    [0.34, [27, 127, 140]],
    [0.52, [79, 127, 232]],
    [0.68, [154, 111, 240]],
    [0.84, [230, 118, 198]],
    [1, [255, 212, 138]],
  ];

  function ramp(value) {
    const v = Math.max(0, Math.min(1, value || 0));
    let index = 1;
    while (index < RAMP.length - 1 && RAMP[index][0] < v) index += 1;
    const a = RAMP[index - 1];
    const b = RAMP[index];
    const t = (v - a[0]) / (b[0] - a[0]);
    const channel = function (k) {
      return Math.round(a[1][k] + (b[1][k] - a[1][k]) * t);
    };
    return 'rgb(' + channel(0) + ',' + channel(1) + ',' + channel(2) + ')';
  }

  function drawColumn(geom, index) {
    const ctx = dom.flow.getContext('2d');
    const x = geom.left + index * geom.cellW;
    ctx.clearRect(x, 0, geom.cellW, geom.height);
    const column = state.columns[index];
    if (column) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, 0, geom.cellW, geom.header - 4);
      ctx.clip();
      ctx.translate(x + geom.cellW / 2 + 1, geom.header - 7);
      ctx.rotate(-Math.PI / 2);
      ctx.font = '13px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = column.phase === 'prompt' ? '#6b7688' : '#cbd5e1';
      ctx.fillText(displayToken(column.token), 0, 0, geom.header - 14);
      ctx.restore();
    }
    for (let row = 0; row < geom.visits; row += 1) {
      const y = geom.header + row * geom.cellH;
      const trace = column && column.visits ? column.visits[row] : null;
      if (trace) {
        ctx.globalAlpha = column.phase === 'prompt' ? 0.5 : 1;
        ctx.fillStyle = colourFor(trace, column);
        ctx.fillRect(x + 0.5, y + 0.5, geom.cellW - 1, geom.cellH - 1);
        ctx.globalAlpha = 1;
      } else {
        ctx.fillStyle = '#141822';
        ctx.fillRect(x + 0.5, y + 0.5, geom.cellW - 1, geom.cellH - 1);
      }
      if (state.selected && state.selected.position === index && state.selected.visit === row) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, geom.cellW - 2, geom.cellH - 2);
      }
      const info = state.visits[row];
      const previous = row > 0 ? state.visits[row - 1] : null;
      if (info && (!previous || previous.stage !== info.stage || previous.pass !== info.pass)) {
        ctx.fillStyle = '#1b2029';
        ctx.fillRect(x, y, geom.cellW, 1);
      }
    }
  }

  function updateMax(trace) {
    state.max.resid = Math.max(state.max.resid, trace.resid_norm || 0);
    state.max.attn = Math.max(state.max.attn, trace.attn_norm || 0);
    state.max.mlp = Math.max(state.max.mlp, trace.mlp_norm || 0);
  }

  // -------------------------------------------------------------------------------------------
  // Live lens events
  // -------------------------------------------------------------------------------------------

  /// Fit a reported schedule to a request with `count` visits: the engine may report the looped schedule, and
  /// LoopPasses makes a request run fewer (or more) core passes than the base schedule has.
  function fitSchedule(base, count) {
    if (!base || !base.length || !count) return null;
    if (base.length === count) return base;
    const prelude = [];
    const core = [];
    const coda = [];
    let plain = false;
    for (const visit of base) {
      if (visit.stage === 'prelude') prelude.push(visit);
      else if (visit.stage === 'core' && visit.pass === 0) core.push(visit);
      else if (visit.stage === 'coda') coda.push(visit);
      else if (visit.stage === 'plain') plain = true;
    }
    if (plain || !core.length) return null;
    const passes = (count - prelude.length - coda.length) / core.length;
    if (!Number.isInteger(passes) || passes < 1) return null;
    const fitted = [];
    for (const visit of prelude) fitted.push(visit);
    for (let pass = 0; pass < passes; pass += 1) {
      for (const visit of core) fitted.push(Object.assign({}, visit, { pass: pass }));
    }
    for (const visit of coda) fitted.push(visit);
    return fitted.length === count ? fitted : null;
  }

  /// The schedule that belongs to a request with `count` visits.
  function scheduleFor(count) {
    return (
      fitSchedule(state.liveVisits, count) ||
      fitSchedule(state.baseVisits, count) ||
      (state.visits && state.visits.length === count ? state.visits : null)
    );
  }

  /// Make `count` visits the schedule the grid draws and the labels come from.
  function adoptSchedule(count) {
    const fitted = scheduleFor(count);
    if (!fitted) return null;
    if (state.visits.length !== fitted.length) {
      state.visits = fitted;
      state.fullRedraw = true;
    }
    return fitted;
  }

  function firstVisitsLength() {
    for (const column of state.columns) {
      if (column && column.visits && column.visits.length) return column.visits.length;
    }
    return 0;
  }

  /// Re-read the schedule at the start of a request: the engine reports the one it will run, which is how
  /// LoopPasses stays honest. The first columns may already be in, so fit them rather than assume.
  async function refreshSchedule() {
    try {
      const info = await apiJson('/lens/info');
      // Someone switched the model from another window: everything on this page belongs to the old one.
      if (state.info && state.info.name && info.name !== state.info.name && info.name !== 'none') {
        window.location.reload();
        return;
      }
      state.info = Object.assign({}, state.info, info);
      state.liveVisits = info.visits || [];
      if (!state.baseVisits || state.liveVisits.length > state.baseVisits.length) {
        state.baseVisits = state.liveVisits;
      }
      const seen = firstVisitsLength();
      const fitted = seen ? scheduleFor(seen) : state.liveVisits;
      if (fitted && state.visits.length !== fitted.length) {
        state.visits = fitted;
        state.fullRedraw = true;
        ensureCanvas(true);
        scheduleDraw();
      }
    } catch (error) {
      // Keep the schedule we have; the next request tries again.
    }
  }

  /// The visit description for one cell, always from the schedule that produced its trace.
  function visitInfo(column, visit) {
    const schedule = (column && column.schedule) || state.visits;
    if (!schedule || visit < 0 || visit >= schedule.length) return null;
    return schedule[visit];
  }

  function layerOfVisit(column, visit) {
    const info = visitInfo(column, visit);
    return info ? info.layer : null;
  }

  function accountExperts(column) {
    if (!column || !column.visits) return;
    for (const trace of column.visits) {
      const layer = layerOfVisit(column, trace.visit);
      if (layer === null || !trace.experts) continue;
      for (const hit of trace.experts) {
        const key = layer + ':' + hit.expert;
        const next = (state.expertCounts.get(key) || 0) + 1;
        state.expertCounts.set(key, next);
        if (next > state.expertMax) state.expertMax = next;
      }
    }
  }

  function onLensEvent(event) {
    if (!event || !event.type) return;
    if (event.type === 'request_start') {
      state.truncated = false;
      if (!state.generating) {
        // A run this page did not start (steering from a prompt set, the API, another tab): the engine
        // now holds that run, so every panel shows it, and the answer box says whose text it is not.
        const id = String(event.request_id || '');
        state.answer = '';
        renderAnswer();
        state.foreign = id.indexOf('steer-') === 0
          ? 'the panels now show the ' + (id.indexOf('steer-steered') === 0 ? 'steered' : 'unsteered') +
            ' run of the prompt set panel'
          : 'the panels now show a request sent from outside this page';
      } else {
        state.foreign = null;
      }
      state.columns = [];
      state.max = { resid: 1, attn: 1, mlp: 1 };
      state.expertCounts = new Map();
      state.expertMax = 1;
      notifyViews('reset');
      setStatus('generating…');
      ensureCanvas(true);
      scheduleDraw();
      scheduleExperts();
      refreshSchedule();
      return;
    }
    if (event.type === 'token') {
      const position = event.position;
      if (position >= MAX_COLUMNS) state.truncated = true;
      if (position < 0 || position >= MAX_COLUMNS) return;
      let column = state.columns[position];
      if (!column) {
        column = { position: position, token: event.token, phase: event.phase, visits: [], next: [] };
        state.columns[position] = column;
      }
      column.token = event.token;
      column.phase = event.phase;
      column.visits = event.visits || [];
      column.next = event.next || [];
      column.schedule = adoptSchedule(column.visits.length) || state.visits;
      for (const trace of column.visits) updateMax(trace);
      accountExperts(column);
      markDirty(position);
      scheduleExperts();
      notifyViews('token');
      return;
    }
    if (event.type === 'request_end') {
      notifyViews('done');
      // A pin that survived the request now points at another token.
      renderCellDetail();
      setStatus(
        event.generated_tokens +
          (event.generated_tokens === 1 ? ' token in ' : ' tokens in ') +
          fmt(event.generation_seconds) +
          's · ' +
          event.finish_reason +
          (state.truncated ? ' · the views show the first ' + MAX_COLUMNS + ' tokens only' : '') +
          (state.foreign ? ' · ' + state.foreign : '')
      );
    }
  }

  function connect() {
    const scheme = window.location.protocol === 'https:' ? 'wss://' : 'ws://';
    const url =
      scheme +
      window.location.host +
      '/lens/ws' +
      (apiKey ? '?key=' + encodeURIComponent(apiKey) : '');
    let socket;
    try {
      socket = new WebSocket(url);
    } catch (error) {
      window.setTimeout(connect, 2000);
      return;
    }
    state.socket = socket;
    socket.onopen = function () {
      state.retry = 0;
      dom.conn.textContent = 'live';
      dom.conn.className = 'pill pill-ok';
    };
    socket.onclose = function () {
      dom.conn.textContent = 'reconnecting';
      dom.conn.className = 'pill pill-down';
      state.retry = Math.min(state.retry + 1, 8);
      window.setTimeout(connect, 300 * state.retry);
    };
    socket.onerror = function () {
      socket.close();
    };
    socket.onmessage = function (message) {
      let event;
      try {
        event = JSON.parse(message.data);
      } catch (error) {
        return;
      }
      onLensEvent(event);
    };
  }

  // -------------------------------------------------------------------------------------------
  // Cell detail
  // -------------------------------------------------------------------------------------------

  function cellAt(event) {
    const geom = state.geom;
    if (!geom) return null;
    const rect = dom.flow.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    if (x < geom.left || y < geom.header) return null;
    const column = Math.floor((x - geom.left) / geom.cellW);
    const row = Math.floor((y - geom.header) / geom.cellH);
    if (column < 0 || column >= geom.positions || row < 0 || row >= geom.visits) return null;
    return { column: column, row: row };
  }

  function traceAt(position, visit) {
    const column = state.columns[position];
    if (!column || !column.visits) return null;
    return column.visits[visit] || null;
  }

  function showTooltip(target, event) {
    const column = state.columns[target.column];
    const info = visitInfo(column, target.row);
    const lines = [];
    lines.push(
      'visit ' +
        target.row +
        ' · layer ' +
        (info ? info.layer : '?') +
        ' · ' +
        visitLabel(info) +
        (info && info.local_attention ? ' · local attention' : '')
    );
    if (!column) {
      lines.push('no token at this position yet');
    } else {
      lines.push('token ' + JSON.stringify(column.token.text) + ' (' + column.phase + ')');
      const trace = traceAt(target.column, target.row);
      if (!trace) {
        lines.push('not traced');
      } else {
        lines.push(
          'resid ' +
            fmt(trace.resid_norm) +
            ' · attn ' +
            fmt(trace.attn_norm) +
            ' · mlp ' +
            fmt(trace.mlp_norm)
        );
        if (trace.intervened) lines.push('intervened');
        if (trace.lens && trace.lens.length) {
          lines.push(
            'lens ' +
              trace.lens
                .slice(0, 3)
                .map(function (candidate) {
                  return JSON.stringify(candidate.token.text) + ' ' + pct(candidate.prob);
                })
                .join('  ')
          );
        }
        if (trace.attn_writes && trace.attn_writes.length) {
          lines.push('attention wrote ' + writtenText(trace.attn_writes, 3));
        }
        if (trace.mlp_writes && trace.mlp_writes.length) {
          lines.push('MLP wrote ' + writtenText(trace.mlp_writes, 3));
        }
        if (trace.experts && trace.experts.length) {
          lines.push(
            'experts ' +
              trace.experts
                .map(function (hit) {
                  return hit.expert + '×' + weight(hit.weight);
                })
                .join(' ')
          );
        }
      }
    }
    dom.tooltip.textContent = lines.join('\n');
    dom.tooltip.hidden = false;
    const wrap = dom.flowWrap.getBoundingClientRect();
    const left = event.clientX - wrap.left + dom.flowWrap.scrollLeft + 14;
    const top = event.clientY - wrap.top + dom.flowWrap.scrollTop + 12;
    dom.tooltip.style.left = Math.min(left, dom.flowWrap.scrollLeft + wrap.width - 350) + 'px';
    // Near the bottom of the grid the tooltip goes above the pointer, or the scrolling box would cut it off.
    const height = dom.tooltip.offsetHeight || 0;
    const floor = dom.flowWrap.scrollTop + wrap.height;
    const above = event.clientY - wrap.top + dom.flowWrap.scrollTop - height - 12;
    dom.tooltip.style.top = (top + height > floor ? Math.max(dom.flowWrap.scrollTop, above) : top) + 'px';
  }

  function hideTooltip() {
    dom.tooltip.hidden = true;
  }

  /// Pin a cell. With `toggle`, pinning the cell that is already pinned lets go of it.
  function selectCell(position, visit, toggle) {
    const before = state.selected;
    const same = before && before.position === position && before.visit === visit;
    state.selected = toggle && same ? null : { position: position, visit: visit };
    if (before) markDirty(before.position);
    markDirty(position);
    renderCellDetail();
    notifyViews('select');
  }

  const LENS_COLOURS = ['#5eead4', '#fb923c', '#a78bfa', '#fbbf24', '#f472b6'];

  /// The logit lens along the whole path of one token: at every layer visit the state is read out through the
  /// model's own output head, and each line is how likely one token is at that point. The lines are this
  /// cell's candidates plus the token the model ends on.
  function lensChart(selected, column, trace) {
    const count = column.visits.length;
    const wanted = [];
    const want = function (candidate) {
      if (!candidate) return;
      const known = wanted.some(function (item) {
        return item.id === candidate.token.id;
      });
      if (!known && wanted.length < LENS_COLOURS.length) wanted.push(candidate.token);
    };
    // The token the model ends on always gets a line; the rest go to this cell's strongest candidates.
    (trace.lens || []).slice(0, LENS_COLOURS.length - 1).forEach(want);
    want(column.next && column.next.length ? column.next[0] : null);
    (trace.lens || []).forEach(want);
    if (!wanted.length || count < 2) return;

    dom.cellDetail.append(node('h3', null, 'logit lens through the layers'));
    const legend = node('div', 'legend');
    wanted.forEach(function (token, index) {
      const item = node('span', 'legend-item', JSON.stringify(token.text));
      item.style.setProperty('--swatch', LENS_COLOURS[index]);
      legend.append(item);
    });
    dom.cellDetail.append(legend);

    const canvas = node('canvas', 'lens-chart');
    dom.cellDetail.append(canvas);
    const width = Math.max(280, dom.cellDetail.clientWidth - 4);
    const height = 170;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.width = width + 'px';
    canvas.style.height = height + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const left = 38;
    const right = 8;
    const top = 8;
    const bottom = 20;
    const step = (width - left - right) / count;
    const xOf = function (visit) {
      return left + (visit + 0.5) * step;
    };
    const yOf = function (prob) {
      return top + (1 - prob) * (height - top - bottom);
    };
    ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.fillStyle = '#8b93a7';
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    for (const mark of [0, 0.5, 1]) {
      ctx.textAlign = 'right';
      ctx.fillText(Math.round(mark * 100) + '%', left - 6, yOf(mark) + 3);
      ctx.beginPath();
      ctx.moveTo(left, yOf(mark));
      ctx.lineTo(width - right, yOf(mark));
      ctx.stroke();
    }
    ctx.textAlign = 'center';
    const every = Math.ceil(count / 12);
    for (let visit = 0; visit < count; visit += every) {
      const info = visitInfo(column, visit);
      ctx.fillText(info ? String(info.layer) : String(visit), xOf(visit), height - 6);
    }
    // The pinned layer.
    ctx.fillStyle = 'rgba(255,255,255,0.08)';
    ctx.fillRect(xOf(selected.visit) - step / 2, top, step, height - top - bottom);

    const probs = wanted.map(function (token) {
      const line = [];
      for (let visit = 0; visit < count; visit += 1) {
        const at = traceAt(selected.position, visit);
        const found = at && at.lens
          ? at.lens.find(function (candidate) {
              return candidate.token.id === token.id;
            })
          : null;
        // Outside the few candidates kept per visit the probability is not recorded: drawn as 0.
        line.push(found ? found.prob : 0);
      }
      return line;
    });
    probs.forEach(function (line, index) {
      ctx.strokeStyle = LENS_COLOURS[index];
      ctx.fillStyle = LENS_COLOURS[index];
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      line.forEach(function (prob, visit) {
        if (visit === 0) ctx.moveTo(xOf(visit), yOf(prob));
        else ctx.lineTo(xOf(visit), yOf(prob));
      });
      ctx.stroke();
      line.forEach(function (prob, visit) {
        if (prob <= 0) return;
        ctx.beginPath();
        ctx.arc(xOf(visit), yOf(prob), 2, 0, Math.PI * 2);
        ctx.fill();
      });
    });

    const visitAt = function (event) {
      const x = event.clientX - canvas.getBoundingClientRect().left;
      const visit = Math.floor((x - left) / step);
      return visit >= 0 && visit < count ? visit : null;
    };
    canvas.addEventListener('mousemove', function (event) {
      const visit = visitAt(event);
      if (visit === null) return (canvas.title = '');
      const info = visitInfo(column, visit);
      canvas.title =
        (info ? 'layer ' + info.layer + ' · ' + visitLabel(info) : 'visit ' + visit) +
        '\n' +
        wanted
          .map(function (token, index) {
            const prob = probs[index][visit];
            return JSON.stringify(token.text) + ' ' + (prob > 0 ? pct(prob) : 'not among the top candidates');
          })
          .join('\n') +
        '\nclick to pin this layer';
    });
    canvas.addEventListener('click', function (event) {
      const visit = visitAt(event);
      if (visit !== null && visit !== selected.visit) selectCell(selected.position, visit);
    });
  }

  function renderCellDetail() {
    const selected = state.selected;
    dom.cellDetail.textContent = '';
    if (!selected) {
      dom.cellTitle.textContent = 'nothing pinned';
      dom.cellDetail.append(
        node('p', 'muted', 'Click a cell in the token flow to see the lens, the output choices and the activation.')
      );
      return;
    }
    const column = state.columns[selected.position];
    const info = visitInfo(column, selected.visit);
    const trace = traceAt(selected.position, selected.visit);
    dom.cellTitle.textContent =
      'position ' +
      selected.position +
      ' · visit ' +
      selected.visit +
      (info ? ' · layer ' + info.layer + ' · ' + visitLabel(info) : '');
    if (!column) {
      dom.cellDetail.append(node('p', 'muted', 'No token at this position yet.'));
      return;
    }
    if (!trace) {
      dom.cellDetail.append(node('p', 'muted', 'This visit has not been traced for this token.'));
      return;
    }
    dom.cellDetail.append(
      node(
        'div',
        'muted',
        'token ' +
          JSON.stringify(column.token.text) +
          ' · size of the state entering this layer ' +
          fmt(trace.resid_norm) +
          ' · attention added ' +
          fmt(trace.attn_norm) +
          ' · MLP added ' +
          fmt(trace.mlp_norm) +
          (trace.intervened ? ' · an intervention changed this cell' : '')
      )
    );

    // The lens reads the state on its way in, so even the last layer's row is not what the model says: the
    // model's own choices are shown beside it.
    dom.cellDetail.append(
      node('h3', null, 'lens candidates · the state entering ' + (info ? 'layer ' + info.layer : 'this layer') + ', read early')
    );
    const lens = node('div', 'bars');
    if (!trace.lens || !trace.lens.length) lens.append(node('div', 'muted', 'no lens candidates'));
    for (const candidate of trace.lens || []) {
      lens.append(barRow(JSON.stringify(candidate.token.text), candidate.prob, pct(candidate.prob)));
    }
    dom.cellDetail.append(lens);

    const wrote = [
      ['attention', trace.attn_writes],
      ['the MLP', trace.mlp_writes],
    ].filter(function (part) {
      return part[1] && part[1].length;
    });
    if (wrote.length) {
      // The write lens: not the state, but what this layer added to it.
      dom.cellDetail.append(
        node('h3', null, 'what ' + (info ? 'layer ' + info.layer : 'this layer') + ' wrote · the tokens each write raised most')
      );
      const peak = wrote.reduce(function (max, part) {
        return Math.max(max, part[1][0].standout || 0);
      }, 0) || 1;
      for (const part of wrote) {
        const bars = node('div', 'bars');
        bars.append(node('div', 'muted', part[0]));
        for (const entry of part[1]) {
          bars.append(
            barRow(
              JSON.stringify(entry.token.text),
              entry.standout / peak,
              '+' + fmt(entry.logit) + ' · ' + fmt(entry.standout) + '×'
            )
          );
        }
        dom.cellDetail.append(bars);
      }
    }

    dom.cellDetail.append(node('h3', null, 'output choices · what the model says after its last layer'));
    const said = node('div', 'bars');
    if (!column.next || !column.next.length) said.append(node('div', 'muted', 'no output recorded for this token'));
    for (const candidate of column.next || []) {
      said.append(barRow(JSON.stringify(candidate.token.text), candidate.prob, pct(candidate.prob)));
    }
    dom.cellDetail.append(said);
    lensChart(selected, column, trace);

    if (state.info && state.info.num_experts) dom.cellDetail.append(node('h3', null, 'routed experts'));
    const experts = node('div', 'bars');
    // Routing weights are the model's own and need not sum to 1: the bars show each expert's share.
    const routed = (trace.experts || []).reduce(function (sum, hit) {
      return sum + Math.abs(hit.weight);
    }, 0);
    for (const hit of trace.experts || []) {
      const share = routed > 0 ? Math.abs(hit.weight) / routed : 0;
      const row = barRow('expert ' + hit.expert, share, weight(hit.weight), 'expert-row');
      const button = node('button', 'ghost', 'ablate');
      button.title = 'Ablate expert ' + hit.expert + ' in layer ' + (info ? info.layer : '?');
      button.addEventListener('click', function () {
        if (!info) return;
        toggleAblation(info.layer, hit.expert).catch(function (error) {
          setStatus(error.message);
        });
      });
      row.append(button);
      experts.append(row);
    }
    dom.cellDetail.append(experts);

    dom.cellDetail.append(node('h3', null, 'activation'));
    const controls = node('div', 'row');
    const site = node('select');
    for (const name of ['resid_pre', 'attn_out', 'mlp_out']) {
      const option = node('option', null, name);
      option.value = name;
      site.append(option);
    }
    const read = node('button', null, 'read activation');
    const output = node('div', 'bars');
    read.addEventListener('click', function () {
      loadActivation(selected, site.value, output).catch(function (error) {
        output.textContent = '';
        output.append(node('div', 'muted', error.message));
      });
    });
    controls.append(site, read);
    dom.cellDetail.append(controls, output);
  }

  async function loadActivation(selected, site, output) {
    output.textContent = '';
    const query =
      '/lens/activation?visit=' +
      encodeURIComponent(selected.visit) +
      '&site=' +
      encodeURIComponent(site) +
      '&position=' +
      encodeURIComponent(selected.position);
    const data = await apiJson(query);
    output.append(node('div', 'muted', 'norm ' + fmt(data.norm) + ' · ' + data.values.length + ' dims'));
    const peak = data.top.reduce(function (max, entry) {
      return Math.max(max, Math.abs(entry.value));
    }, 0) || 1;
    for (const entry of data.top) {
      output.append(barRow('dim ' + entry.dim, Math.abs(entry.value) / peak, fmt(entry.value)));
    }
  }

  // -------------------------------------------------------------------------------------------
  // The experts heatmap
  // -------------------------------------------------------------------------------------------

  function scheduleExperts() {
    if (state.expertsScheduled) return;
    state.expertsScheduled = true;
    window.requestAnimationFrame(function () {
      state.expertsScheduled = false;
      drawExperts();
    });
  }

  function drawExperts() {
    const info = state.info;
    if (!info) return;
    // A model with no experts has no grid to show.
    const panel = dom.experts.closest ? dom.experts.closest('section') : null;
    if (panel) panel.hidden = info.num_experts === 0;
    if (info.num_experts === 0) return;
    const layers = info.num_layers || 24;
    const experts = info.num_experts || 128;
    const cellW = EXPERT_W;
    const cellH = EXPERT_H;
    const width = experts * cellW;
    const height = layers * cellH;
    const ratio = window.devicePixelRatio || 1;
    dom.experts.width = Math.round(width * ratio);
    dom.experts.height = Math.round(height * ratio);
    dom.experts.style.width = width + 'px';
    dom.experts.style.height = height + 'px';
    const ctx = dom.experts.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const max = Math.max(state.expertMax, 1);
    for (let layer = 0; layer < layers; layer += 1) {
      for (let expert = 0; expert < experts; expert += 1) {
        const key = layer + ':' + expert;
        const count = state.expertCounts.get(key) || 0;
        let fill = '#12161f';
        if (count > 0) {
          const value = Math.min(1, count / max);
          fill = ramp(0.12 + 0.88 * Math.pow(value, 0.6));
        }
        ctx.fillStyle = fill;
        ctx.fillRect(expert * cellW, layer * cellH, cellW - 1, cellH - 1);
        if (state.ablated.has(key)) {
          ctx.strokeStyle = '#f87171';
          ctx.lineWidth = 1;
          ctx.strokeRect(expert * cellW + 0.5, layer * cellH + 0.5, cellW - 2, cellH - 2);
        }
      }
    }
  }

  function expertAt(event) {
    const info = state.info;
    if (!info) return null;
    const rect = dom.experts.getBoundingClientRect();
    const cellW = EXPERT_W;
    const cellH = EXPERT_H;
    const expert = Math.floor((event.clientX - rect.left) / cellW);
    const layer = Math.floor((event.clientY - rect.top) / cellH);
    if (expert < 0 || expert >= (info.num_experts || 128)) return null;
    if (layer < 0 || layer >= (info.num_layers || 24)) return null;
    return { layer: layer, expert: expert };
  }

  async function toggleAblation(layer, expert) {
    const existing = state.interventions.find(function (entry) {
      return entry.kind === 'ablate_expert' && entry.layer === layer && entry.expert === expert;
    });
    if (existing) {
      await apiJson('/lens/interventions/' + existing.id, { method: 'DELETE' });
    } else {
      await postJson('/lens/interventions', { kind: 'ablate_expert', layer: layer, expert: expert });
    }
    await loadInterventions();
  }

  // -------------------------------------------------------------------------------------------
  // Interventions
  // -------------------------------------------------------------------------------------------

  function describeIntervention(entry) {
    const passes =
      entry.passes && entry.passes.only
        ? ' (passes ' + entry.passes.only.map(function (p) { return p + 1; }).join(',') + ')'
        : '';
    switch (entry.kind) {
      case 'ablate_expert':
        return 'ablate expert ' + entry.expert + ' in layer ' + entry.layer + passes;
      case 'scale_dim':
        return (
          'scale dim ' + entry.dim + ' of ' + entry.site + ' in layer ' + entry.layer +
          ' × ' + entry.factor + passes
        );
      case 'scale_sublayer':
        return 'scale ' + entry.site + ' in layer ' + entry.layer + ' × ' + entry.factor + passes;
      case 'steer':
        return (
          'steer ' + entry.site + ' in layer ' + entry.layer + ' towards ' +
          (entry.direction && entry.direction.token !== undefined
            ? 'token ' + entry.direction.token
            : 'a vector') +
          ' × ' + entry.scale + passes
        );
      case 'loop_passes':
        return 'run the core loop ' + entry.passes + ' pass(es)';
      case 'scale_head':
        return (
          (entry.factor === 0 ? 'ablate' : 'scale') + ' head ' + entry.head + ' in layer ' + entry.layer +
          (entry.factor === 0 ? '' : ' × ' + entry.factor) + passes
        );
      case 'scale_feature':
        return (entry.factor === 0 ? 'remove' : 'scale') + ' feature ' + entry.feature + ' of ' +
          entry.dictionary + (entry.factor === 0 ? '' : ' × ' + entry.factor);
      case 'steer_feature':
        return 'steer along feature ' + entry.feature + ' of ' + entry.dictionary + ' × ' + entry.scale;
      case 'patch':
        return 'patch ' + entry.site + ' in layer ' + entry.layer + ' at position ' + entry.position + passes;
      default:
        return JSON.stringify(entry);
    }
  }

  function renderInterventions() {
    dom.interventionList.textContent = '';
    if (!state.interventions.length) {
      dom.interventionList.append(node('li', 'empty', 'No interventions: the model is running untouched.'));
      return;
    }
    for (const entry of state.interventions) {
      const item = node('li');
      item.append(node('span', null, '#' + entry.id + ' ' + describeIntervention(entry)));
      const remove = node('button', 'ghost', 'remove');
      remove.addEventListener('click', function () {
        apiJson('/lens/interventions/' + entry.id, { method: 'DELETE' })
          .then(loadInterventions)
          .catch(function (error) {
            setStatus(error.message);
          });
      });
      item.append(remove);
      dom.interventionList.append(item);
    }
  }

  async function loadInterventions() {
    state.interventions = (await apiJson('/lens/interventions')) || [];
    state.ablated = new Set(
      state.interventions
        .filter(function (entry) {
          return entry.kind === 'ablate_expert';
        })
        .map(function (entry) {
          return entry.layer + ':' + entry.expert;
        })
    );
    renderInterventions();
    scheduleExperts();
    notifyViews('interventions');
  }

  function addIntervention(value) {
    return postJson('/lens/interventions', value).then(function () {
      // An earlier refusal is no longer the news.
      if (!state.generating) setStatus('');
      return loadInterventions();
    });
  }

  // -------------------------------------------------------------------------------------------
  // Kernels and weights
  // -------------------------------------------------------------------------------------------

  async function loadKernels() {
    const slots = await apiJson('/lens/kernels');
    const body = dom.kernelTable.querySelector('tbody');
    body.textContent = '';
    for (const slot of slots) {
      const row = node('tr');
      row.append(node('td', null, slot.op));
      const cell = node('td');
      const select = node('select');
      for (const name of slot.available) {
        const option = node('option', null, name);
        option.value = name;
        option.selected = name === slot.active;
        select.append(option);
      }
      select.addEventListener('change', function () {
        postJson('/lens/kernels', { op: slot.op, implementation: select.value })
          .then(loadKernels)
          .catch(function (error) {
            setStatus(error.message);
            loadKernels().catch(function () {});
          });
      });
      cell.append(select);
      row.append(cell);
      body.append(row);
    }
  }

  async function loadTensors() {
    const tensors = await apiJson('/lens/tensors');
    const body = dom.tensorTable.querySelector('tbody');
    body.textContent = '';
    for (const tensor of tensors) {
      const row = node('tr', 'clickable');
      row.append(node('td', null, tensor.name));
      row.append(node('td', null, tensor.shape.join(' × ')));
      row.append(node('td', null, tensor.format));
      row.append(node('td', 'right', bytes(tensor.bytes)));
      row.addEventListener('click', function () {
        for (const other of body.querySelectorAll('tr.selected')) other.classList.remove('selected');
        row.classList.add('selected');
        apiJson('/lens/tensors/stats?name=' + encodeURIComponent(tensor.name))
          .then(function (stats) {
            dom.tensorStats.textContent =
              tensor.name +
              ' · count ' + stats.count +
              ' · min ' + fmt(stats.min) +
              ' · max ' + fmt(stats.max) +
              ' · mean ' + fmt(stats.mean) +
              ' · rms ' + fmt(stats.rms);
          })
          .catch(function (error) {
            dom.tensorStats.textContent = error.message;
          });
      });
      body.append(row);
    }
  }

  // -------------------------------------------------------------------------------------------
  // Generation
  // -------------------------------------------------------------------------------------------

  /// One SSE `data:` payload -> the text to append, or null.
  ///
  /// Throws when the server reported an error: a streamed engine failure or a request the server cancelled. The
  /// caller's catch shows the message in the status line and clears "generating" (there is no finish chunk in
  /// that case, so nothing else would).
  function readStreamPayload(payload, raw) {
    if (!payload || payload === '[DONE]') return null;
    let parsed;
    try {
      parsed = JSON.parse(payload);
    } catch (error) {
      return null;
    }
    if (parsed.error) {
      throw new Error(parsed.error.message || 'the model failed to answer');
    }
    const choice = parsed.choices && parsed.choices[0];
    if (!choice) return null;
    if (raw) return choice.text || null;
    return choice.delta && choice.delta.content !== undefined ? choice.delta.content : null;
  }

  function setBusy(busy) {
    state.generating = busy;
    dom.generate.disabled = busy;
    dom.stop.disabled = !busy;
    dom.status.classList.toggle('busy', busy);
    for (const id of ['flow-wrap', 'stream-wrap']) byId(id).classList.toggle('busy', busy);
  }

  function stop() {
    if (state.controller) state.controller.abort();
  }

  // The model's own chat settings (thinking effort, say): one select per setting the engine reports. They
  // apply to chat requests only, so they are hidden while "raw completion" is ticked.
  // The answer as the model wrote it, with its own markers read instead of shown: what follows a thinking
  // marker is set apart as thinking, what follows a text marker is the reply, the other markers are dropped.
  function renderAnswer() {
    const text = state.answer || '';
    if (text.indexOf('<|') < 0) {
      dom.answer.textContent = text;
      return;
    }
    dom.answer.textContent = '';
    let thinking = false;
    for (const part of text.split(/(<\|[a-z_]+\|>)/)) {
      if (!part) continue;
      if (part === '<|content_thinking|>') thinking = true;
      else if (part === '<|content_text|>') thinking = false;
      else if (/^<\|[a-z_]+\|>$/.test(part)) continue;
      else dom.answer.append(node('span', thinking ? 'thinking' : 'reply', part));
    }
  }

  function renderSettings() {
    if (!dom.modelSettings) return;
    dom.modelSettings.textContent = '';
    for (const setting of (state.info && state.info.settings) || []) {
      const label = node('label');
      const name = node('span', null, setting.label);
      if (setting.name === 'reasoning_effort') {
        name.className = 'tip';
        name.tabIndex = 0;
        name.dataset.tip =
          'How much the model reasons before it answers. Low levels answer quickly, high levels think longer first. ' +
          'Ask the same question at two levels and compare the thinking tokens in the token flow.';
      }
      label.append(name, ' ');
      const select = node('select');
      select.dataset.setting = setting.name;
      for (const option of setting.options || []) {
        const entry = node('option', null, option);
        entry.value = option;
        entry.selected = option === setting.default;
        select.append(entry);
      }
      label.append(select);
      dom.modelSettings.append(label);
    }
    dom.modelSettings.hidden = dom.rawMode.checked;
  }

  function chosenSettings() {
    const chosen = {};
    if (!dom.modelSettings || !dom.modelSettings.querySelectorAll) return chosen;
    for (const select of dom.modelSettings.querySelectorAll('select')) {
      chosen[select.dataset.setting] = select.value;
    }
    return chosen;
  }

  async function generate() {
    if (state.generating) return;
    const raw = dom.rawMode.checked;
    const maxTokens = Math.max(1, Math.min(512, Number(dom.maxTokens.value) || 1));
    const body = raw
      ? { prompt: dom.prompt.value, max_tokens: maxTokens, stream: true }
      : Object.assign(
          {
            messages: [{ role: 'user', content: dom.prompt.value }],
            max_tokens: maxTokens,
            stream: true,
          },
          chosenSettings()
        );
    // The subtitles read what every layer wrote: ask for it where the model can say.
    if (hasFeature('writes') && byId('subtitles-count').value !== 'off') body.lens = { writes: WRITES_TOP_K };
    state.answer = '';
    renderAnswer();
    setStatus('starting…');
    state.controller = new AbortController();
    setBusy(true);
    try {
      const response = await api(raw ? '/v1/completions' : '/v1/chat/completions', {
        method: 'POST',
        body: JSON.stringify(body),
        signal: state.controller.signal,
      });
      if (!response.ok || !response.body) {
        let message = response.status + ' ' + response.statusText;
        try {
          const failure = await response.json();
          if (failure && failure.error) message = failure.error.message;
        } catch (error) {
          // not JSON
        }
        throw new Error(message);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        let boundary = buffer.indexOf('\n\n');
        while (boundary >= 0) {
          const block = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          for (const line of block.split('\n')) {
            if (line.indexOf('data: ') !== 0) continue;
            const delta = readStreamPayload(line.slice(6), raw);
            if (delta) {
              state.answer += delta;
              renderAnswer();
            }
          }
          boundary = buffer.indexOf('\n\n');
        }
      }
    } catch (error) {
      if (error.name !== 'AbortError' && error.message !== 'unauthorized') {
        state.answer += '\n[' + error.message + ']';
        renderAnswer();
        setStatus(error.message);
      }
    } finally {
      state.controller = null;
      setBusy(false);
    }
  }

  // -------------------------------------------------------------------------------------------
  // Wiring
  // -------------------------------------------------------------------------------------------

  function fillLayerSelects(count) {
    for (const select of document.querySelectorAll('select[data-layers]')) {
      select.textContent = '';
      for (let layer = 0; layer < count; layer += 1) {
        const option = node('option', null, String(layer));
        option.value = String(layer);
        select.append(option);
      }
      // A layer in the middle: every model has one.
      select.value = String(Math.floor(count / 2));
    }
  }

  function wire() {
    dom.generate.addEventListener('click', function () {
      generate();
    });
    dom.stop.addEventListener('click', stop);
    if (dom.modelSelect) dom.modelSelect.addEventListener('change', switchModel);
    dom.rawMode.addEventListener('change', function () {
      if (dom.modelSettings) dom.modelSettings.hidden = dom.rawMode.checked;
    });
    dom.prompt.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        generate();
      }
    });
    dom.colourMode.addEventListener('change', function () {
      state.colour = dom.colourMode.value;
      state.fullRedraw = true;
      scheduleDraw();
    });
    dom.normScale.addEventListener('change', function () {
      state.fullRedraw = true;
      scheduleDraw();
    });
    dom.flow.addEventListener('mousemove', function (event) {
      const cell = cellAt(event);
      if (!cell) {
        hideTooltip();
        return;
      }
      showTooltip(cell, event);
    });
    dom.flow.addEventListener('mouseleave', hideTooltip);
    dom.flow.addEventListener('click', function (event) {
      const cell = cellAt(event);
      if (!cell) return;
      selectCell(cell.column, cell.row, true);
    });

    dom.experts.addEventListener('mousemove', function (event) {
      const target = expertAt(event);
      if (!target) {
        dom.expertTooltip.hidden = true;
        return;
      }
      const key = target.layer + ':' + target.expert;
      const count = state.expertCounts.get(key) || 0;
      dom.expertTooltip.textContent =
        'layer ' +
        target.layer +
        ' · expert ' +
        target.expert +
        '\nrouted ' +
        count +
        ' times this request' +
        (state.ablated.has(key) ? '\nablated' : '');
      dom.expertTooltip.hidden = false;
      const wrap = dom.expertsWrap.getBoundingClientRect();
      dom.expertTooltip.style.left =
        event.clientX - wrap.left + dom.expertsWrap.scrollLeft + 12 + 'px';
      dom.expertTooltip.style.top =
        event.clientY - wrap.top + dom.expertsWrap.scrollTop + 12 + 'px';
    });
    dom.experts.addEventListener('mouseleave', function () {
      dom.expertTooltip.hidden = true;
    });
    dom.experts.addEventListener('click', function (event) {
      const target = expertAt(event);
      if (!target) return;
      toggleAblation(target.layer, target.expert).catch(function (error) {
        setStatus(error.message);
      });
    });

    dom.clearInterventions.addEventListener('click', function () {
      apiJson('/lens/interventions', { method: 'DELETE' })
        .then(loadInterventions)
        .catch(function (error) {
          setStatus(error.message);
        });
    });

    byId('form-scale-sublayer').addEventListener('submit', function (event) {
      event.preventDefault();
      addIntervention({
        kind: 'scale_sublayer',
        layer: Number(byId('ss-layer').value),
        site: byId('ss-site').value,
        factor: Number(byId('ss-factor').value),
      }).catch(function (error) {
        setStatus(error.message);
      });
    });

    byId('form-scale-dim').addEventListener('submit', function (event) {
      event.preventDefault();
      addIntervention({
        kind: 'scale_dim',
        layer: Number(byId('sd-layer').value),
        site: byId('sd-site').value,
        dim: Number(byId('sd-dim').value),
        factor: Number(byId('sd-factor').value),
      }).catch(function (error) {
        setStatus(error.message);
      });
    });

    byId('form-steer').addEventListener('submit', function (event) {
      event.preventDefault();
      const text = byId('st-text').value;
      const layer = Number(byId('st-layer').value);
      const site = byId('st-site').value;
      const scale = Number(byId('st-scale').value);
      apiJson('/lens/tokenize', { method: 'POST', body: JSON.stringify({ text: text }) })
        .then(function (data) {
          if (!data.tokens || !data.tokens.length) throw new Error('that text has no tokens');
          return addIntervention({
            kind: 'steer',
            layer: layer,
            site: site,
            direction: { token: data.tokens[0].id },
            scale: scale,
          }).then(function () {
            if (data.tokens.length > 1) {
              setStatus(
                JSON.stringify(text) + ' is ' + data.tokens.length + ' tokens: steering towards the first, ' +
                  JSON.stringify(data.tokens[0].text)
              );
            }
          });
        })
        .catch(function (error) {
          setStatus(error.message);
        });
    });

    byId('form-loop').addEventListener('submit', function (event) {
      event.preventDefault();
      addIntervention({
        kind: 'loop_passes',
        passes: Number(byId('loop-passes').value),
      }).catch(function (error) {
        setStatus(error.message);
      });
    });

    window.addEventListener('resize', function () {
      ensureCanvas(true);
      scheduleDraw();
      // The chart in the cell detail is drawn to the width it found.
      if (state.selected) renderCellDetail();
    });
  }

  // The model selector: shown when the server offers more than one model. Switching loads the model if it is
  // not in memory (the server unloads others when memory is short), then the page starts afresh, since
  // layers, visits, kernels and weights all belong to the model.
  function gigabytes(bytes) {
    return (bytes / 1073741824).toFixed(bytes < 10737418240 ? 1 : 0) + ' GB';
  }

  /// The line beside the title. The selector carries the model's name when there is one.
  function renderModelName() {
    if (!state.info) return;
    const named = dom.modelSelect && !dom.modelSelect.hidden;
    dom.modelName.textContent =
      (named ? '' : state.info.name + ' · ') +
      state.info.architecture +
      ' · ' +
      state.info.num_layers +
      ' layers / ' +
      state.visits.length +
      ' visits' +
      (state.info.num_experts ? ' · ' + state.info.num_experts + ' experts' : '');
  }

  async function loadModels() {
    if (!dom.modelSelect) return;
    let listed;
    try {
      listed = await apiJson('/lens/models');
    } catch (error) {
      return;
    }
    const models = listed.models || [];
    dom.modelSelect.textContent = '';
    for (const model of models) {
      const entry = node('option', null, model.name + (model.loaded ? '' : '  (not loaded)'));
      entry.value = model.name;
      entry.selected = model.active;
      entry.title = [model.detail, 'about ' + gigabytes(model.memory_bytes) + ' of memory']
        .filter(Boolean)
        .join(' · ');
      dom.modelSelect.append(entry);
    }
    dom.modelSelect.hidden = models.length < 2;
    renderModelName();
  }

  async function switchModel() {
    const wanted = dom.modelSelect.value;
    state.switching = true;
    dom.modelSelect.disabled = true;
    dom.generate.disabled = true;
    dom.status.classList.add('busy');
    // A model that is not downloaded yet is fetched first; the terminal running TensorLens shows how far it is.
    setStatus('switching to ' + wanted + '… fetching it first if it is not downloaded yet, then loading it. ' +
      'The terminal running TensorLens shows how far it has got.');
    try {
      const switched = await postJson('/lens/models', { name: wanted });
      if (switched.unloaded && switched.unloaded.length) {
        setStatus('unloaded ' + switched.unloaded.join(', ') + ' to make room');
      }
      window.location.reload();
    } catch (error) {
      dom.status.classList.remove('busy');
      setStatus('cannot switch to ' + wanted + ': ' + error.message);
      state.switching = false;
      dom.modelSelect.disabled = false;
      dom.generate.disabled = false;
      loadModels();
    }
  }

  // Quick tips: a label with a dotted underline carries an explanation in data-tip. One floating box shows it on hover, on keyboard
  // focus and on a tap, kept inside the window.
  function wireTips() {
    const box = byId('tip-box');
    if (!box || !document.addEventListener) return;
    let shown = null;
    function show(tip) {
      shown = tip;
      // A card: the name it explains, then its paragraphs. Lines starting with a bullet stay as lines.
      box.textContent = '';
      box.append(node('strong', null, tip.textContent.trim()));
      for (const block of String(tip.dataset.tip).split(/\n\s*\n/)) box.append(node('p', null, block));
      box.hidden = false;
      const at = tip.getBoundingClientRect();
      const size = box.getBoundingClientRect();
      const left = Math.max(8, Math.min(at.left, window.innerWidth - size.width - 8));
      const below = at.bottom + 8;
      const top = below + size.height > window.innerHeight - 8 ? Math.max(8, at.top - size.height - 8) : below;
      box.style.left = left + 'px';
      box.style.top = top + 'px';
    }
    function hide() {
      shown = null;
      box.hidden = true;
    }
    function tipOf(event) {
      const target = event.target;
      return target && target.closest ? target.closest('.tip') : null;
    }
    document.addEventListener('mouseover', function (event) {
      const tip = tipOf(event);
      if (tip) show(tip);
      else if (shown) hide();
    });
    document.addEventListener('focusin', function (event) {
      const tip = tipOf(event);
      if (tip) show(tip);
    });
    document.addEventListener('focusout', hide);
    document.addEventListener('click', function (event) {
      const tip = tipOf(event);
      if (!tip) return hide();
      show(tip);
    });
    window.addEventListener('scroll', hide, true);
  }

  async function init() {
    wire();
    wireTips();
    loadModels();
    try {
      state.info = await apiJson('/lens/info');
      state.liveVisits = state.info.visits || [];
      state.baseVisits = state.liveVisits;
      state.visits = state.liveVisits;
      fillLayerSelects(state.info.num_layers || 24);
      // Only a looped model has passes to change.
      byId('form-loop').hidden = !state.visits.some(function (visit) {
        return visit.stage === 'core';
      });
      if (state.info.chat === false) {
        // A model with no chat format only continues text.
        dom.rawMode.checked = true;
        dom.rawMode.disabled = true;
        dom.rawMode.parentElement.title = 'this model has no chat format: it continues the text you give it';
        if (dom.prompt.value === dom.prompt.defaultValue) dom.prompt.value = 'The capital of France is';
      }
      renderSettings();
renderModelName();
    } catch (error) {
      setStatus('cannot read /lens/info: ' + error.message);
      fillLayerSelects(24);
    }
    ensureCanvas(true);
    scheduleDraw();
    drawExperts();
    await Promise.allSettled([loadInterventions(), loadKernels(), loadTensors()]);
    connect();
    if (state.info && !dom.status.textContent) {
      setStatus('press Generate to watch the prompt go through the model');
    }
    watchModel();
  }

  /// Another tab or a client can choose another model: everything on this page would then be about a
  /// model that is no longer serving. Notice, and start again on the new one.
  function watchModel() {
    if (!state.info || !window.setInterval) return;
    window.setInterval(function () {
      if (state.generating || state.switching) return;
      apiJson('/lens/info').then(
        function (info) {
          if (info.name !== state.info.name) window.location.reload();
        },
        function () {}
      );
    }, 4000);
  }

  // A handle for web/selfcheck.mjs, which loads this file in a fake DOM. The page itself never needs it.
  window.tensorlens = {
    state: state,
    apiKey: apiKey,
    init: init,
    onLensEvent: onLensEvent,
    scheduleFor: scheduleFor,
    refreshSchedule: refreshSchedule,
    chosenTokenId: chosenTokenId,
    hasFeature: hasFeature,
    readStreamPayload: readStreamPayload,
    draw: flushDraw,
    // For web/views.js, the other views of the same data.
    apiJson: apiJson,
    selectCell: selectCell,
    traceAt: traceAt,
    visitInfo: visitInfo,
    visitLabel: visitLabel,
    displayToken: displayToken,
    fmt: fmt,
    pct: pct,
    ramp: ramp,
    setStatus: setStatus,
    addIntervention: addIntervention,
    loadInterventions: loadInterventions,
    removeIntervention: function (id) {
      return apiJson('/lens/interventions/' + id, { method: 'DELETE' });
    },
    toggleAblation: toggleAblation,
    redraw: function () {
      ensureCanvas(true);
      scheduleDraw();
    },
  };

  /// Tell the other views (web/views.js, when it is loaded) that something changed.
  function notifyViews(kind) {
    if (window.tensorlensViews) window.tensorlensViews.update(kind);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
