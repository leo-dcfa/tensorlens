// TensorLens dashboard, the subtitles: the residual stream of every token read as the words its layers wrote
// into it. The engine sends, for each layer visit, the tokens that what attention and the MLP added raise most
// (the write lens); this panel keeps the few writes of each token that stand out most and shows them as words,
// row by row as the tokens arrive. A click on a token opens every layer of it beside the rows: all the tokens
// each of its writes raised. Plain JavaScript like app.js, which this file leans on through window.tensorlens.

(function () {
  'use strict';

  const app = window.tensorlens;
  if (!app || !app.state || !document.getElementById('subtitles-list')) return;

  const S = app.state;
  const el = {
    panel: document.getElementById('subtitles-panel'),
    title: document.getElementById('subtitles-title'),
    count: document.getElementById('subtitles-count'),
    part: document.getElementById('subtitles-part'),
    words: document.getElementById('subtitles-words'),
    now: document.getElementById('subtitles-now'),
    list: document.getElementById('subtitles-list'),
    body: document.getElementById('subtitles-body'),
    dig: document.getElementById('subtitles-dig'),
  };

  const PARTS = [
    { key: 'attn', field: 'attn_writes', name: 'attention' },
    { key: 'mlp', field: 'mlp_writes', name: 'MLP' },
  ];

  /// Tokens of one write shown in the layers of a token: the strongest, and the token that came next if the
  /// write raised it less than those.
  const LAYER_WORDS = 4;

  const T = {
    /// While a request runs the line at the top follows the newest token.
    following: false,
    /// The rows drawn, by position.
    rows: [],
    /// The largest standout shown in this request: the brightest word.
    peak: 1,
    /// Whether every layer of the pinned token is shown beside the rows: a click in this panel opens it.
    dig: false,
  };

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function has() {
    return !!(S.info && S.info.features && S.info.features.indexOf('writes') >= 0);
  }

  /// Whether a token reads as a word or part of one: it has a letter or a digit, and is neither one of the
  /// model's markers nor bytes that are no text on their own.
  function wordLike(text) {
    const value = String(text);
    if (value.indexOf('�') >= 0) return false;
    if (/^\s*<[^<>\s]*>\s*$/.test(value)) return false;
    return /[\p{L}\p{N}]/u.test(value);
  }

  /// What a word is compared by: " France", "France" and "FRANCE" are one word on a row.
  function wordKey(text) {
    return String(text).trim().toLowerCase();
  }

  /// The writes of one token worth showing: for every layer visit and sublayer the token it raised most (the
  /// first word-like one with `wordsOnly`), the `count` that stand out most, in the order they were made. The
  /// same word written by several layers is one entry, at the layer where it stood out most.
  ///
  /// `next` is the id of the token that came next. The write that raised it most is one more entry (`next:
  /// true`) when none of the others is that token, whatever its rank in that write and word or not: where
  /// the answer was written is what a reader looks for first.
  function pick(column, options) {
    const settings = Object.assign({ count: 4, part: 'both', wordsOnly: true, next: null }, options || {});
    const found = [];
    const visits = (column && column.visits) || [];
    for (let visit = 0; visit < visits.length; visit += 1) {
      for (const part of PARTS) {
        if (settings.part !== 'both' && settings.part !== part.key) continue;
        const written = visits[visit][part.field] || [];
        let chosen = null;
        for (const entry of written) {
          if (!entry || !entry.token) continue;
          if (settings.wordsOnly && !wordLike(entry.token.text)) continue;
          chosen = entry;
          break;
        }
        if (!chosen) continue;
        found.push({
          visit: visit,
          part: part.key,
          token: chosen.token,
          logit: chosen.logit,
          standout: chosen.standout,
          written: written,
          visits: [visit],
        });
      }
    }
    found.sort(function (a, b) {
      return b.standout - a.standout || a.visit - b.visit;
    });
    const kept = [];
    const byWord = new Map();
    for (const write of found) {
      const key = wordKey(write.token.text);
      const same = byWord.get(key);
      if (same) {
        if (same.visits.indexOf(write.visit) < 0) same.visits.push(write.visit);
        continue;
      }
      if (kept.length >= settings.count) continue;
      byWord.set(key, write);
      kept.push(write);
    }
    if (settings.next !== null && settings.next !== undefined && !kept.some(function (write) {
      return write.token.id === settings.next;
    })) {
      let best = null;
      const at = [];
      for (let visit = 0; visit < visits.length; visit += 1) {
        for (const part of PARTS) {
          if (settings.part !== 'both' && settings.part !== part.key) continue;
          const written = visits[visit][part.field] || [];
          for (const entry of written) {
            if (!entry || !entry.token || entry.token.id !== settings.next) continue;
            if (at.indexOf(visit) < 0) at.push(visit);
            if (best && best.standout >= entry.standout) continue;
            best = {
              visit: visit,
              part: part.key,
              token: entry.token,
              logit: entry.logit,
              standout: entry.standout,
              written: written,
              next: true,
            };
          }
        }
      }
      if (best) {
        best.visits = at;
        kept.push(best);
      }
    }
    for (const write of kept) {
      write.visits.sort(function (a, b) {
        return a - b;
      });
    }
    kept.sort(function (a, b) {
      return a.visit - b.visit || (a.part === b.part ? 0 : a.part === 'attn' ? -1 : 1);
    });
    return kept;
  }

  /// Every layer of one token: for each layer visit, the tokens its attention and its MLP raised most, as the
  /// engine sent them, strongest first. `wordsOnly` leaves out the ones that are no word, `part` one sublayer.
  function layers(column, options) {
    const settings = Object.assign({ part: 'both', wordsOnly: true }, options || {});
    const visits = (column && column.visits) || [];
    const out = [];
    for (let visit = 0; visit < visits.length; visit += 1) {
      const row = { visit: visit, attn: [], mlp: [] };
      for (const part of PARTS) {
        if (settings.part !== 'both' && settings.part !== part.key) continue;
        for (const entry of visits[visit][part.field] || []) {
          if (!entry || !entry.token) continue;
          if (settings.wordsOnly && !wordLike(entry.token.text)) continue;
          row[part.key].push(entry);
        }
      }
      out.push(row);
    }
    return out;
  }

  /// Off: the next request does not ask for the write lens. What the last one sent is still shown.
  function off() {
    return el.count.value === 'off';
  }

  function options() {
    return {
      count: Number(el.count.value) || 4,
      part: el.part.value || 'both',
      wordsOnly: !!el.words.checked,
    };
  }

  /// The words of one token's row: what `pick` keeps, with the token that came next looked for.
  function picked(column) {
    return pick(column, Object.assign(options(), { next: app.chosenTokenId(column.position) }));
  }

  function layerOf(column, visit) {
    const info = app.visitInfo(column, visit);
    return info ? info.layer : visit;
  }

  function partName(key) {
    return key === 'attn' ? 'attention' : 'the MLP';
  }

  /// A word as it is shown: without the space a token starts with, which is in the tip.
  function shown(token) {
    const text = String(token.text).trim();
    return text ? text : app.displayToken(token);
  }

  function describe(column, write) {
    const lines = [
      'layer ' + layerOf(column, write.visit) + ' · ' + partName(write.part) + ' wrote, on ' +
        JSON.stringify(column.token.text),
    ];
    for (const entry of write.written) {
      lines.push(
        JSON.stringify(entry.token.text) + '  +' + app.fmt(entry.logit) + ' logits · ' +
          app.fmt(entry.standout) + '× its spread'
      );
    }
    if (write.visits.length > 1) {
      lines.push('also written at layer ' + write.visits
        .filter(function (visit) {
          return visit !== write.visit;
        })
        .map(function (visit) {
          return layerOf(column, visit);
        })
        .join(', '));
    }
    if (write.token.id === app.chosenTokenId(column.position)) lines.push('this is the token that came next');
    lines.push('click to pin this token at this layer, and to see every layer of it');
    return lines.join('\n');
  }

  /// Pin a cell from this panel, which also opens every layer of its token.
  function choose(position, visit) {
    T.dig = true;
    app.selectCell(position, visit);
    renderDig();
  }

  function wordChip(column, write, large) {
    const chip = node('button', 'sub-word ' + write.part + (large ? ' large' : ''));
    chip.type = 'button';
    if (write.token.id === app.chosenTokenId(column.position)) chip.className += ' named';
    chip.append(node('span', null, shown(write.token)));
    chip.append(node('small', null, String(layerOf(column, write.visit)) + (write.visits.length > 1 ? '+' : '')));
    chip.style.opacity = String(0.45 + 0.55 * Math.max(0, Math.min(1, write.standout / (T.peak || 1))));
    chip.title = describe(column, write);
    chip.addEventListener('click', function (event) {
      if (event && event.stopPropagation) event.stopPropagation();
      choose(column.position, write.visit);
    });
    return chip;
  }

  /// One token of one write, in the layers of a token. `kept` is the word the token's row shows for it.
  function layerChip(column, visit, part, entry, kept) {
    const chip = node('button', 'sub-word ' + part + (kept ? ' kept' : ''));
    chip.type = 'button';
    if (entry.token.id === app.chosenTokenId(column.position)) chip.className += ' named';
    // The token as it is, with the space it starts with: " Paris" and "Paris" are two tokens of one write.
    chip.append(node('span', null, app.displayToken(entry.token)));
    chip.style.opacity = String(0.45 + 0.55 * Math.max(0, Math.min(1, entry.standout / (T.peak || 1))));
    chip.title = JSON.stringify(entry.token.text) + '  +' + app.fmt(entry.logit) + ' logits · ' +
      app.fmt(entry.standout) + '× its spread\n' +
      (kept ? 'one of the words on the token\'s row\n' : '') +
      (entry.token.id === app.chosenTokenId(column.position) ? 'this is the token that came next\n' : '') +
      'click to pin layer ' + layerOf(column, visit);
    chip.addEventListener('click', function () {
      choose(column.position, visit);
    });
    return chip;
  }

  /// The token whose layers are shown: the pinned one, once a click in this panel has opened them.
  function digPosition() {
    if (!T.dig || !S.selected || !traced(S.columns[S.selected.position])) return null;
    return S.selected.position;
  }

  /// Every layer of the pinned token, beside the rows: one line per layer, what attention wrote and what the
  /// MLP wrote.
  function renderDig() {
    if (!el.dig || !el.body) return;
    const position = digPosition();
    const scrolled = el.dig.scrollTop || 0;
    el.dig.hidden = position === null;
    el.body.className = 'sub-body' + (position === null ? '' : ' dig');
    el.dig.textContent = '';
    if (position === null) return;
    const column = S.columns[position];
    const settings = options();
    const parts = PARTS.filter(function (part) {
      return settings.part === 'both' || settings.part === part.key;
    });
    const next = app.chosenTokenId(position);
    const kept = picked(column).map(function (write) {
      return write.visit + ':' + write.part;
    });

    const head = node('div', 'dig-head');
    head.append(node('span', 'sub-token', app.displayToken(column.token)));
    head.append(node('span', 'muted', 'every layer of this token · in bold, the words on its row'));
    const close = node('button', 'dig-close', '×');
    close.type = 'button';
    close.title = 'Close';
    close.setAttribute('aria-label', 'Close the layers of this token');
    close.addEventListener('click', function () {
      T.dig = false;
      renderDig();
    });
    head.append(close);
    el.dig.append(head);

    const rows = node('div', 'dig-rows' + (parts.length === 1 ? ' one' : ''));
    const names = node('div', 'dig-row names');
    names.append(node('span', null, 'layer'));
    for (const part of parts) names.append(node('span', part.key, part.name));
    rows.append(names);
    let pinned = null;
    for (const row of layers(column, settings)) {
      const on = S.selected.visit === row.visit;
      const line = node('div', 'dig-row' + (on ? ' on' : ''));
      const layer = node('button', 'dig-layer', String(layerOf(column, row.visit)));
      layer.type = 'button';
      layer.title = 'pin layer ' + layerOf(column, row.visit) + ' of this token';
      layer.addEventListener('click', function () {
        choose(position, row.visit);
      });
      line.append(layer);
      for (const part of parts) {
        const cell = node('span', 'sub-words');
        const entries = row[part.key];
        if (!entries.length) cell.append(node('span', 'muted', '·'));
        entries.forEach(function (entry, index) {
          if (index >= LAYER_WORDS && entry.token.id !== next) return;
          const isKept = (index === 0 || entry.token.id === next) && kept.indexOf(row.visit + ':' + part.key) >= 0;
          cell.append(layerChip(column, row.visit, part.key, entry, isKept));
        });
        line.append(cell);
      }
      rows.append(line);
      if (on) pinned = line;
    }
    el.dig.append(rows);
    // Where the reader had scrolled to, unless the pinned layer is out of sight there.
    el.dig.scrollTop = scrolled;
    if (pinned && typeof pinned.offsetTop === 'number' && el.dig.clientHeight) {
      const top = pinned.offsetTop;
      const bottom = top + pinned.offsetHeight;
      if (top < el.dig.scrollTop + 60 || bottom > el.dig.scrollTop + el.dig.clientHeight) {
        el.dig.scrollTop = Math.max(0, top - el.dig.clientHeight / 2);
      }
    }
  }

  function traced(column) {
    return !!(column && column.visits && column.visits.length);
  }

  /// Whether the request sent any write at all: a run from outside this page may not have asked.
  function carriesWrites() {
    for (const column of S.columns) {
      if (!traced(column)) continue;
      for (const trace of column.visits) {
        if ((trace.attn_writes && trace.attn_writes.length) || (trace.mlp_writes && trace.mlp_writes.length)) {
          return true;
        }
      }
    }
    return false;
  }

  function renderRow(position) {
    const column = S.columns[position];
    if (!traced(column)) return;
    const writes = picked(column);
    for (const write of writes) T.peak = Math.max(T.peak, write.standout);
    let row = T.rows[position];
    if (!row) {
      row = node('div', 'sub-row');
      row.addEventListener('click', function () {
        const last = S.columns[position];
        if (!traced(last)) return;
        // The layer that is pinned stays pinned, on this token or on another: the same layer of each can be
        // compared. With nothing pinned, the token's last layer.
        const end = last.visits.length - 1;
        choose(position, S.selected ? Math.min(S.selected.visit, end) : end);
      });
      T.rows[position] = row;
      // Rows arrive in order; one that does not goes where its position belongs.
      let after = null;
      for (let later = position + 1; later < T.rows.length && !after; later += 1) after = T.rows[later] || null;
      if (after && el.list.insertBefore) el.list.insertBefore(row, after);
      else el.list.append(row);
    }
    row.textContent = '';
    row.className = 'sub-row' + (column.phase === 'prompt' ? ' prompt' : '') +
      (S.selected && S.selected.position === position ? ' on' : '');
    const token = node('span', 'sub-token', app.displayToken(column.token));
    token.title = 'position ' + position + ' · ' + column.phase + '\nclick to see every layer of this token';
    row.append(token);
    const words = node('span', 'sub-words');
    if (!writes.length) words.append(node('span', 'muted', '·'));
    for (const write of writes) words.append(wordChip(column, write, false));
    row.append(words);
  }

  /// The position the line at the top is about: the newest token while a request runs, else the pinned one.
  function nowPosition() {
    let last = null;
    for (let index = S.columns.length - 1; index >= 0 && last === null; index -= 1) {
      if (traced(S.columns[index])) last = index;
    }
    if (T.following || !S.selected || !traced(S.columns[S.selected.position])) return last;
    return S.selected.position;
  }

  function renderNow() {
    el.now.textContent = '';
    const position = nowPosition();
    if (position === null) return;
    const column = S.columns[position];
    const writes = picked(column);
    for (const write of writes) T.peak = Math.max(T.peak, write.standout);
    el.now.append(node('span', 'sub-token', app.displayToken(column.token)));
    el.now.append(node('span', 'sub-arrow', '←'));
    if (!writes.length) {
      el.now.append(node('span', 'muted', 'nothing that reads as ' + (options().wordsOnly ? 'a word' : 'a token')));
      return;
    }
    for (const write of writes) el.now.append(wordChip(column, write, true));
  }

  function renderTitle() {
    if (off() && !carriesWrites()) {
      el.title.textContent = 'off: requests run faster without it. Choose how many words per token to read the writes again';
    } else if (!S.columns.length) {
      el.title.textContent = 'press Generate: the words each layer writes into a token appear as it passes';
    } else if (!carriesWrites()) {
      el.title.textContent = 'this run did not ask for the write lens, so there is nothing to read';
    } else if (off()) {
      el.title.textContent = 'off for the next request; these are the words of the last one';
    } else {
      el.title.textContent = 'what attention and the MLP of each layer wrote into every token, read as words';
    }
  }

  function renderAll() {
    el.list.textContent = '';
    T.rows = [];
    T.peak = 1;
    // The brightest word first, so that every row is drawn against the same scale.
    for (const column of S.columns) {
      if (!traced(column)) continue;
      for (const write of picked(column)) T.peak = Math.max(T.peak, write.standout);
    }
    for (let position = 0; position < S.columns.length; position += 1) renderRow(position);
    renderNow();
    renderDig();
    renderTitle();
  }

  function markSelected() {
    for (let position = 0; position < T.rows.length; position += 1) {
      const row = T.rows[position];
      const column = S.columns[position];
      if (!row || !column) continue;
      row.className = 'sub-row' + (column.phase === 'prompt' ? ' prompt' : '') +
        (S.selected && S.selected.position === position ? ' on' : '');
    }
  }

  function update(kind) {
    el.panel.hidden = !has();
    if (el.panel.hidden) return;
    // The model's features arrive after this script has loaded: the first update that finds the panel
    // shown says what it is for.
    if (!el.title.textContent) renderTitle();
    if (kind === 'start') return renderAll();
    if (kind === 'reset') {
      T.following = true;
      return renderAll();
    }
    if (kind === 'token') {
      // The newest token: its row, and the row before it, whose gold edge depends on what came next.
      let newest = S.columns.length - 1;
      while (newest >= 0 && !traced(S.columns[newest])) newest -= 1;
      if (newest < 0) return;
      if (newest > 0) renderRow(newest - 1);
      renderRow(newest);
      renderNow();
      // The gold edge of the pinned token's words depends on the token that has just arrived.
      if (digPosition() === newest - 1) renderDig();
      renderTitle();
      if (T.following && T.rows[newest] && T.rows[newest].scrollIntoView && el.list.scrollHeight > el.list.clientHeight) {
        el.list.scrollTop = el.list.scrollHeight;
      }
      return;
    }
    if (kind === 'done') {
      T.following = false;
      return renderAll();
    }
    if (kind === 'select') {
      markSelected();
      renderNow();
      renderDig();
    }
  }

  for (const control of [el.count, el.part, el.words]) {
    if (control && control.addEventListener) control.addEventListener('change', renderAll);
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
  window.tensorlensSubtitles = { state: T, pick: pick, layers: layers, wordLike: wordLike, update: update };
  update('start');
})();
