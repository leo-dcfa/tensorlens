// TensorLens dashboard, the field guide and the parameters view: a guide that explains every panel in plain
// words, an info button on each panel that opens it at that panel, segmented buttons in place of short select
// boxes, the model's numbers along the top, and a map of where the model's parameters sit.
// Plain JavaScript like app.js, which this file leans on through window.tensorlens.

(function () {
  'use strict';

  // -------------------------------------------------------------------------------------------
  // Where a tensor belongs (pure: web/selfcheck.mjs runs it without a page)
  // -------------------------------------------------------------------------------------------

  /// The parts of a model, in the order the map shows them. `counted: false` is stored but not learned
  /// (masks, rotary tables) or not a parameter of its own (the block scales of a quantised weight).
  const GROUPS = [
    { key: 'embed', name: 'embedding', colour: '#3f8fdc', counted: true,
      about: 'The table that turns each token into its first vector: one row of the model’s width per token in the vocabulary.' },
    { key: 'attention', name: 'attention', colour: '#6fb8ff', counted: true,
      about: 'The projections that let a token read from earlier tokens: queries, keys, values and the output that writes back into the stream.' },
    { key: 'mlp', name: 'MLP', colour: '#a886ff', counted: true,
      about: 'The two big matrices of each layer that read the stream, widen it, and write back. Much of what a model knows sits here.' },
    { key: 'experts', name: 'experts', colour: '#cfa8ff', counted: true,
      about: 'A mixture of experts keeps many small MLPs per layer and runs only a few of them for each token, so most of these parameters rest on any one token.' },
    { key: 'router', name: 'router', colour: '#ffbe6f', counted: true,
      about: 'The small matrix that scores every expert for a token and picks the few that run.' },
    { key: 'norm', name: 'norms', colour: '#8c9ab1', counted: true,
      about: 'Per-dimension scales (and biases) of the normalisations. Tiny, but they set how big each dimension is allowed to be.' },
    { key: 'unembed', name: 'unembedding', colour: '#5b74e6', counted: true,
      about: 'The output head: turns the last state into a score for every token in the vocabulary. The logit lens reads earlier layers through this same matrix.' },
    { key: 'other', name: 'other', colour: '#6b7689', counted: true,
      about: 'Learned tensors that fit none of the parts above, such as the queries a looped model uses to mix its passes.' },
    { key: 'scale', name: 'block scales', colour: '#465163', counted: false,
      about: 'The scales a quantised weight is stored with: each block of its small numbers shares one. They take bytes, but they are part of the weights they scale, not parameters of their own.' },
    { key: 'buffer', name: 'buffers', colour: '#3a4352', counted: false,
      about: 'Stored with the weights but not learned: causal masks and rotary tables. They take bytes and count as no parameters.' },
  ];

  function groupOf(name, shape) {
    const n = String(name).toLowerCase();
    if (/_scales?$|\.scales?$|_scale_2$|input_scale$/.test(n)) return 'scale';
    if (/masked_bias$|inv_freq$/.test(n)) return 'buffer';
    if (/(attn|attention)\.bias$/.test(n) && shape && shape.length >= 3) return 'buffer';
    if (/(^|\.)(lm_head|embed_out|unembed)(\.|$)/.test(n)) return 'unembed';
    if (/(^|\.)(wte|wpe|embed_in|embed_tokens|embed|embeddings?)(\.|$)/.test(n)) return 'embed';
    if (/norm|(^|\.)ln_?(\d+|f)?(\.|$)/.test(n)) return 'norm';
    if (/expert/.test(n)) return 'experts';
    if (/router|(^|\.)gate\.(weight|bias)$/.test(n)) return 'router';
    if (/attn|attention|q_proj|k_proj|v_proj|o_proj|query_key_value/.test(n)) return 'attention';
    if (/mlp|feed_forward|ffn|c_fc|dense_h_to_4h|dense_4h_to_h|gate_proj|up_proj|down_proj/.test(n)) return 'mlp';
    return 'other';
  }

  function layerOf(name) {
    const match = /(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\./.exec(String(name));
    return match ? Number(match[1]) : null;
  }

  /// How many numbers a tensor holds. Four-bit formats store two numbers in each byte of their stored shape.
  function elementsOf(tensor) {
    let count = 1;
    for (const dim of tensor.shape || []) count *= Number(dim);
    if (/fp4|nvfp4|int4|u4|e2m1/.test(String(tensor.format).toLowerCase())) count *= 2;
    return count;
  }

  /// The whole breakdown: totals, every group, and every layer by group.
  function summarise(tensors, info) {
    const groups = new Map();
    for (const group of GROUPS) {
      groups.set(group.key, { key: group.key, params: 0, bytes: 0, tensors: [] });
    }
    const layers = new Map();
    let params = 0;
    let bytes = 0;
    let stored = 0;
    for (const tensor of tensors || []) {
      const key = groupOf(tensor.name, tensor.shape);
      const group = groups.get(key);
      const counted = GROUPS.find(function (g) {
        return g.key === key;
      }).counted;
      const elements = counted ? elementsOf(tensor) : 0;
      const entry = { name: tensor.name, shape: tensor.shape, format: tensor.format, bytes: tensor.bytes, params: elements };
      group.params += elements;
      group.bytes += tensor.bytes || 0;
      group.tensors.push(entry);
      params += elements;
      bytes += tensor.bytes || 0;
      stored += 1;
      const layer = layerOf(tensor.name);
      if (layer !== null) {
        if (!layers.has(layer)) layers.set(layer, { layer: layer, params: 0, bytes: 0, groups: {} });
        const row = layers.get(layer);
        row.params += elements;
        row.bytes += tensor.bytes || 0;
        const cell = row.groups[key] || (row.groups[key] = { params: 0, bytes: 0 });
        cell.params += elements;
        cell.bytes += tensor.bytes || 0;
      }
    }
    for (const group of groups.values()) {
      group.tensors.sort(function (a, b) {
        return b.params - a.params || b.bytes - a.bytes;
      });
    }
    // A mixture of experts runs experts_per_token of num_experts for each token: the rest of its experts rest.
    const experts = groups.get('experts').params;
    const n = info && info.num_experts ? info.num_experts : 0;
    const k = info && info.experts_per_token ? info.experts_per_token : 0;
    const active = n > 0 && k > 0 ? params - experts + experts * (k / n) : params;
    return {
      params: params,
      active: active,
      bytes: bytes,
      tensors: stored,
      groups: GROUPS.map(function (group) {
        return Object.assign({}, group, groups.get(group.key));
      }),
      layers: Array.from(layers.values()).sort(function (a, b) {
        return a.layer - b.layer;
      }),
    };
  }

  /// 70412288 -> "70.4M"
  function count(value) {
    if (!isFinite(value)) return '–';
    const units = [
      [1e12, 'T'],
      [1e9, 'B'],
      [1e6, 'M'],
      [1e3, 'K'],
    ];
    for (const unit of units) {
      if (value >= unit[0]) {
        const scaled = value / unit[0];
        return (scaled >= 100 ? scaled.toFixed(0) : scaled >= 10 ? scaled.toFixed(1) : scaled.toFixed(2)) + unit[1];
      }
    }
    return String(Math.round(value));
  }

  function bytesText(value) {
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let size = value || 0;
    let unit = 0;
    while (size >= 1024 && unit < units.length - 1) {
      size /= 1024;
      unit += 1;
    }
    return size.toFixed(unit === 0 ? 0 : size >= 100 ? 0 : 1) + ' ' + units[unit];
  }

  window.tensorlensAtlas = { groupOf: groupOf, layerOf: layerOf, elementsOf: elementsOf, summarise: summarise, count: count };

  const app = window.tensorlens;
  if (!app || !app.apiJson || !document.getElementById('guide')) return;

  function byId(id) {
    return document.getElementById(id);
  }

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  // -------------------------------------------------------------------------------------------
  // The field guide
  // -------------------------------------------------------------------------------------------

  /// One entry per panel. A panel that already explains itself in a tip (data-tip on its heading) is read from
  /// there, so the words live in one place; `lead` is what the guide adds before it.
  const TOPICS = {
    flow: {
      title: 'Token flow',
      tone: 'teal',
      lead: 'Every token of the request is a column, every layer visit a row, read top to bottom in the order the model runs them. Each cell is one token passing through one layer.',
      body: [
        'The colour picks what a cell shows: how big the stream is entering the layer, how much attention or the MLP wrote, or whether reading the stream there (the logit lens) already gives the token the model finally chose. That last one shows where an answer is decided.',
        'Hover a cell for its numbers. Click to pin it: the cell detail, attention, neurons and the 3D view then follow that token at that layer.',
      ],
      fact: 'Rows are visits, not layers: a looped model runs some layers several times, and each run gets its own row.',
    },
    model3d: {
      title: 'Model in 3D',
      tone: 'teal',
      lead: 'The model laid out left to right as it runs: the token coming in, its embedding, one plate of light per layer visit, the output head, and the token that came next.',
      body: [
        'Each plate is a field of dots. The top band is attention and the bottom band the MLP; the more a part wrote for this token, the more of its dots are lit. In a mixture of experts the bottom band is the grid of experts: the ones this token was routed to glow violet, the strongest gold, red if switched off, and the faint ones are brighter the more the request used them.',
        'The threads between plates are the residual stream, more of them where it is bigger. Everything the token has passed is lit and what is ahead is dim. The labels under the plates are the logit lens: what the model would say if it stopped at that layer. The inspector beside it shows what each layer wrote, the lens where the token is, and the next-token probabilities.',
        'Play to watch the token travel, drag to orbit, right-drag to move along, scroll to zoom, double-click a plate to fly to it, and click a plate to pin it everywhere else.',
      ],
      fact: 'Left and right step through layers, up and down through tokens, space plays.',
    },
    subtitles: {
      title: 'Subtitles',
      tone: 'gold',
      lead: 'What the layers wrote into each token, as words. Where the lens reads the stream itself, this reads what each layer added to it.',
      body: [
        'Blue words were written by attention, which moves in what the token read from the tokens before it. Violet words were written by the MLP, which works on the token\u2019s own state. They are two additions to the same stream, so they name different things.',
        'A gold edge is the write that named the token that came next. Click a token to dig: every layer of it opens beside the rows, with all the tokens each write raised.',
      ],
      fact: 'On pythia-1.4b, "The Eiffel Tower is in the city of" has attention in layers 15 to 19 write France, tower and Paris into the tokens that follow the name.',
    },
    stream: {
      title: 'Stream',
      tone: 'teal',
      lead: 'The same token drawn flat, left to right: attention reads the stream above it, the MLP below it, and each writes back. Bigger circles wrote more.',
      body: [],
    },
    neurons: {
      title: 'Neurons',
      tone: 'violet',
      lead: 'One activation as a field of numbers. Grouped by layer, each row is a layer visit and its strongest neurons for the pinned token.',
      body: [
        'Click a neuron to follow that one dimension through every layer, and to scale or knock it out. The layer button ablates a whole sublayer at once.',
      ],
    },
    attention: { title: 'Attention', tone: 'sky', lead: 'Where the pinned token read from.', body: [] },
    features: { title: 'Features', tone: 'violet', lead: 'A dictionary of directions that each tend to mean one thing.', body: [] },
    attribution: { title: 'Attribution', tone: 'gold', lead: 'Which parts of the model pushed the answer, and by how much.', body: [] },
    patch: { title: 'Activation patching', tone: 'gold', lead: 'Swap one activation between two prompts and see whether the answer follows it.', body: [] },
    path: { title: 'Path patching', tone: 'gold', lead: 'Patching along a single path from one part of the model to another, to find the circuit.', body: [] },
    capture: { title: 'Prompt sets', tone: 'teal', lead: 'Run many prompts and compare their activations: probes, and the steering vectors made from them.', body: [] },
    cell: {
      title: 'Cell detail',
      tone: 'gold',
      lead: 'Everything about the pinned cell: the logit lens all the way up that token’s path, the output choices, and the activation itself.',
      body: [],
    },
    experts: { title: 'Experts', tone: 'violet', lead: 'Which experts each layer used over the whole request.', body: [] },
    interventions: { title: 'Interventions', tone: 'gold', lead: 'Change the model while it runs.', body: [] },
    kernels: { title: 'Kernels and weights', tone: 'sky', lead: 'The code the engine runs, and the tensors it reads.', body: [] },
    params: {
      title: 'Parameters',
      tone: 'sky',
      lead: 'Where the model’s numbers sit: how many belong to the embedding, to attention, to the MLPs or experts, and to each layer.',
      body: [
        'Counted from the shapes of the tensors as stored, so it is exact for the checkpoint being served. Switch to bytes to see what they take on disk and in memory: a quantised weight holds more numbers per byte, and its block scales take bytes of their own.',
        'Click a part for what it does and its largest tensors, a layer for what is in it. For a mixture of experts, active per token counts only the experts a token actually runs.',
      ],
    },
  };

  const TOUR = [
    { topic: 'model3d', title: 'Run a prompt', text: 'Type a prompt and press Generate. The 3D view under it plays each token through the layers, left to right. Pause it, step it, and read the lens under the plates to see the answer form.' },
    { topic: 'subtitles', title: 'Read what was written', text: 'On Pythia and GPT-2 the subtitles under the 3D view name what each layer wrote into every token, as the words that write pushes the model towards.' },
    { topic: 'flow', title: 'See every token at once', text: 'Under the 3D view, the token flow has one column per token and one row per layer, coloured as the model reads and writes.' },
    { topic: 'flow', title: 'Pin a cell', text: 'Click any cell of the token flow, or a plate in 3D. The panels below switch to that token at that layer.' },
    { topic: 'cell', title: 'Read the lens', text: 'The cell detail shows what the model would say at every layer of that token’s path, and where the final answer first takes the lead.' },
    { topic: 'interventions', title: 'Change something', text: 'Switch off an expert or a head, scale a sublayer, or steer towards a word, then Generate again and compare. Nothing restarts.' },
    { topic: 'params', title: 'See where the weights are', text: 'The parameters map shows how the model’s size divides between its parts and its layers.' },
  ];

  const GLOSSARY = [
    ['Token', 'A piece of text the model reads or writes, often a word or part of one. Each has an id in the vocabulary.'],
    ['Residual stream', 'The vector each token carries through the model. Every layer reads it and adds what it computes back into it.'],
    ['Layer visit', 'One run of one layer. A plain model visits each layer once; a looped model runs its core layers several times.'],
    ['Site', 'A point inside a visit: resid_pre (the stream entering), attn_out (what attention adds), mlp_out (what the MLP adds).'],
    ['Attention head', 'One of several parallel readers in an attention layer, each choosing which earlier tokens to read from.'],
    ['MLP', 'The per-token feed-forward block of a layer: widen, apply a nonlinearity, narrow, write back.'],
    ['Expert', 'In a mixture of experts, one of many small MLPs; a router picks a few for each token.'],
    ['Logit lens', 'Reading an intermediate stream through the model’s own output head, as if it stopped at that layer.'],
    ['Write lens', 'Reading what one layer’s attention or MLP added to the stream through the output head: the tokens that write raises most.'],
    ['Norm', 'The length of a vector. Big norms mean a part wrote a lot; they say nothing yet about what it wrote.'],
    ['Ablation', 'Switching a part off (a head, an expert, a neuron) to see what it was doing.'],
    ['Steering', 'Adding a direction to the stream to push the model towards a word or a concept.'],
    ['Patching', 'Running a prompt with one activation taken from another prompt, to find which parts carry the difference.'],
    ['Attribution', 'Splitting the final score of an answer into the shares each part of the model contributed.'],
    ['Probe', 'A simple classifier trained on activations, to test whether a layer holds a piece of information.'],
    ['Feature', 'One direction of a sparse autoencoder’s dictionary; a neuron mixes several things, a feature tends to stand for one.'],
    ['Kernel', 'One compute routine of the engine, such as a matrix multiply. Each can be replaced while it runs.'],
  ];

  const TONES = { teal: '#56efe1', sky: '#6fb8ff', violet: '#a886ff', gold: '#ffbe6f', pink: '#f07ad6' };

  const guide = byId('guide');
  const guideBody = byId('guide-body');
  const guideTabs = byId('guide-tabs');
  let guideTab = 'tour';

  /// The words a panel's own heading tip already says.
  function panelTip(id) {
    const panel = document.querySelector('[data-guide="' + id + '"]');
    if (!panel) return null;
    const tip = panel.querySelector('.row .tip[data-tip]');
    return tip ? tip.dataset.tip : null;
  }

  function paragraphs(parent, text) {
    for (const block of String(text).split(/\n\s*\n/)) {
      const lines = block.split('\n');
      if (lines.every(function (line) {
        return /^\s*•/.test(line);
      })) {
        const list = node('ul', 'guide-list');
        for (const line of lines) list.append(node('li', null, line.replace(/^\s*•\s*/, '')));
        parent.append(list);
      } else {
        const head = lines.filter(function (line) {
          return !/^\s*•/.test(line);
        });
        if (head.length) parent.append(node('p', null, head.join(' ')));
        const bullets = lines.filter(function (line) {
          return /^\s*•/.test(line);
        });
        if (bullets.length) {
          const list = node('ul', 'guide-list');
          for (const line of bullets) list.append(node('li', null, line.replace(/^\s*•\s*/, '')));
          parent.append(list);
        }
      }
    }
  }

  function visiblePanel(id) {
    const panel = document.querySelector('[data-guide="' + id + '"]');
    return panel && !panel.hidden && panel.offsetParent !== null ? panel : null;
  }

  function showPanel(id) {
    const panel = visiblePanel(id);
    if (!panel) return;
    if (guide.open) guide.close();
    panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    panel.classList.remove('flash');
    // Restart the highlight even when the same panel is shown twice.
    void panel.offsetWidth;
    panel.classList.add('flash');
  }

  function renderTour() {
    const list = node('div', 'tour');
    TOUR.forEach(function (step, index) {
      const section = node('section');
      section.append(node('b', null, String(index + 1)));
      const text = node('div');
      text.append(node('h3', null, step.title));
      text.append(node('p', null, step.text));
      if (visiblePanel(step.topic)) {
        const go = node('button', 'inline-button', 'Show me →');
        go.type = 'button';
        go.addEventListener('click', function () {
          showPanel(step.topic);
        });
        text.append(go);
      }
      section.append(text);
      list.append(section);
    });
    guideBody.append(list);
    const note = node('p', 'fine');
    note.textContent = 'Every panel has an ⓘ beside its name that opens this guide at that panel. Press ? anywhere to open it.';
    guideBody.append(note);
  }

  function renderPanels(focus) {
    const order = Object.keys(TOPICS).filter(function (id) {
      return document.querySelector('[data-guide="' + id + '"]');
    });
    let target = null;
    for (const id of order) {
      const topic = TOPICS[id];
      const section = node('section', 'guide-topic');
      section.style.setProperty('--tone', TONES[topic.tone] || TONES.teal);
      section.dataset.topic = id;
      const head = node('div', 'guide-topic-head');
      head.append(node('h3', null, topic.title));
      if (visiblePanel(id)) {
        const go = node('button', 'inline-button', 'Show →');
        go.type = 'button';
        go.addEventListener('click', function () {
          showPanel(id);
        });
        head.append(go);
      } else {
        head.append(node('span', 'fine', 'not offered by this model'));
      }
      section.append(head);
      if (topic.lead) section.append(node('p', 'guide-lead', topic.lead));
      for (const text of topic.body || []) paragraphs(section, text);
      const tip = panelTip(id);
      if (tip) paragraphs(section, tip);
      if (topic.fact) section.append(node('div', 'tip-fact', topic.fact));
      guideBody.append(section);
      if (id === focus) target = section;
    }
    if (target) {
      target.classList.add('focused');
      window.setTimeout(function () {
        target.scrollIntoView({ block: 'start' });
      }, 0);
    }
  }

  function renderGlossary() {
    const list = node('dl', 'glossary');
    for (const entry of GLOSSARY) {
      list.append(node('dt', null, entry[0]));
      list.append(node('dd', null, entry[1]));
    }
    guideBody.append(list);
    const key = node('div', 'colour-key');
    key.append(node('h3', null, 'What the colours mean'));
    for (const entry of [
      ['teal', 'the residual stream, the vector itself'],
      ['sky', 'attention'],
      ['violet', 'the MLP and its experts'],
      ['gold', 'the choice: the token picked, the strongest expert, what is pinned'],
      ['pink', 'the negative side of a signed value: a neuron below zero, a part that pushed the answer away'],
    ]) {
      const row = node('span');
      row.style.setProperty('--tone', TONES[entry[0]]);
      row.append(node('i'));
      row.append(document.createTextNode(entry[1]));
      key.append(row);
    }
    guideBody.append(key);
  }

  function openGuide(tab, focus) {
    guideTab = tab || guideTab;
    for (const button of guideTabs.querySelectorAll('button')) {
      button.setAttribute('aria-pressed', button.dataset.tab === guideTab ? 'true' : 'false');
    }
    guideBody.textContent = '';
    if (guideTab === 'tour') renderTour();
    if (guideTab === 'panels') renderPanels(focus);
    if (guideTab === 'glossary') renderGlossary();
    if (!guide.open) {
      if (guide.showModal) guide.showModal();
      else guide.setAttribute('open', '');
    }
  }

  function wireGuide() {
    byId('open-guide').addEventListener('click', function () {
      openGuide();
    });
    byId('close-guide').addEventListener('click', function () {
      guide.close();
    });
    guide.addEventListener('click', function (event) {
      // A click on the backdrop lands on the dialog itself.
      if (event.target === guide) guide.close();
    });
    for (const button of guideTabs.querySelectorAll('button')) {
      button.addEventListener('click', function () {
        openGuide(button.dataset.tab);
      });
    }
    document.addEventListener('keydown', function (event) {
      if (event.key !== '?' || event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target;
      if (target && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)) return;
      if (target && target.isContentEditable) return;
      event.preventDefault();
      if (guide.open) guide.close();
      else openGuide();
    });
    // An info button beside every panel's name.
    for (const panel of document.querySelectorAll('[data-guide]')) {
      const id = panel.dataset.guide;
      const topic = TOPICS[id];
      const heading = panel.querySelector('.row strong');
      if (!topic || !heading || heading.parentElement.querySelector('.info')) continue;
      const info = node('button', 'info', 'i');
      info.type = 'button';
      info.title = 'About ' + topic.title.toLowerCase();
      info.setAttribute('aria-label', 'About ' + topic.title.toLowerCase());
      info.addEventListener('click', function () {
        openGuide('panels', id);
      });
      heading.after(info);
    }
  }

  // -------------------------------------------------------------------------------------------
  // Segmented buttons: a short <select data-segmented> shown as a row of buttons. The select stays in the page
  // as the value everything else reads, so nothing that reads it has to change.
  // -------------------------------------------------------------------------------------------

  function segment(select) {
    if (select.dataset.segmentedDone) return;
    select.dataset.segmentedDone = '1';
    const group = node('span', 'segmented');
    group.setAttribute('role', 'group');
    if (select.getAttribute('aria-label')) group.setAttribute('aria-label', select.getAttribute('aria-label'));
    const buttons = [];
    for (const option of select.options) {
      const button = node('button', null, option.dataset.short || option.textContent);
      button.type = 'button';
      button.dataset.value = option.value;
      if (option.dataset.short) button.title = option.textContent;
      button.addEventListener('click', function () {
        if (select.value === option.value) return;
        select.value = option.value;
        select.dispatchEvent(new Event('change', { bubbles: true }));
        sync();
      });
      buttons.push(button);
      group.append(button);
    }
    function sync() {
      for (const button of buttons) {
        button.setAttribute('aria-pressed', button.dataset.value === select.value ? 'true' : 'false');
      }
    }
    select.addEventListener('change', sync);
    select.hidden = true;
    select.after(group);
    sync();
  }

  // -------------------------------------------------------------------------------------------
  // The model's numbers along the top
  // -------------------------------------------------------------------------------------------

  const stats = byId('model-stats');

  function renderStats(info, summary) {
    if (!stats || !info) return;
    stats.textContent = '';
    const items = [];
    if (summary && summary.params) items.push([count(summary.params), 'parameters']);
    if (summary && info.num_experts && summary.active < summary.params) items.push([count(summary.active), 'active']);
    items.push([String(info.num_layers), 'layers']);
    if (info.visits && info.visits.length !== info.num_layers) items.push([String(info.visits.length), 'visits']);
    if (info.attention_heads) items.push([String(info.attention_heads), 'heads']);
    items.push([String(info.hidden_size), 'wide']);
    if (info.num_experts) items.push([String(info.num_experts), 'experts / layer']);
    items.forEach(function (item, index) {
      if (index) stats.append(node('i'));
      const span = node('span');
      span.append(node('b', null, item[0]));
      span.append(document.createTextNode(' ' + item[1]));
      stats.append(span);
    });
  }

  // -------------------------------------------------------------------------------------------
  // The parameters view
  // -------------------------------------------------------------------------------------------

  const P = {
    summary: null,
    measure: 'params',
    group: null,
    layer: null,
  };

  const el = {
    panel: byId('params-panel'),
    title: byId('params-title'),
    measure: byId('params-measure'),
    stats: byId('params-stats'),
    bar: byId('params-bar'),
    layers: byId('params-layers'),
    caption: byId('params-caption'),
    groups: byId('params-groups'),
    info: byId('params-info'),
    tip: byId('view-tip'),
  };

  function amount(thing) {
    return P.measure === 'bytes' ? thing.bytes : thing.params;
  }

  function amountText(value) {
    return P.measure === 'bytes' ? bytesText(value) : count(value);
  }

  function shown(group) {
    // A part the measure gives nothing (scales hold no parameters) is left off the map and the list.
    return amount(group) > 0;
  }

  function stat(label, value, note) {
    const box = node('div', 'stat');
    box.append(node('span', null, label));
    box.append(node('strong', null, value));
    if (note) box.append(node('small', null, note));
    return box;
  }

  function showTip(event, title, lines, tone) {
    if (!el.tip) return;
    el.tip.textContent = '';
    el.tip.classList.add('card');
    el.tip.style.setProperty('--tone', tone || TONES.sky);
    el.tip.append(node('strong', null, title));
    for (const line of lines) el.tip.append(node('p', null, line));
    el.tip.hidden = false;
    const size = el.tip.getBoundingClientRect();
    const left = Math.min(event.clientX + 14, window.innerWidth - size.width - 8);
    const top = event.clientY + 16 + size.height > window.innerHeight ? event.clientY - size.height - 12 : event.clientY + 16;
    el.tip.style.left = Math.max(8, left) + 'px';
    el.tip.style.top = Math.max(8, top) + 'px';
  }

  function hideTip() {
    if (!el.tip) return;
    el.tip.hidden = true;
    el.tip.classList.remove('card');
  }

  function renderParams() {
    const s = P.summary;
    if (!s) return;
    const total = P.measure === 'bytes' ? s.bytes : s.params;
    el.title.textContent = s.tensors + ' tensors';
    // Stat tiles.
    el.stats.textContent = '';
    el.stats.append(stat('parameters', count(s.params), s.params.toLocaleString() + ' numbers'));
    const info = app.state.info;
    if (info && info.num_experts && s.active < s.params) {
      el.stats.append(
        stat('active per token', count(s.active), info.experts_per_token + ' of ' + info.num_experts + ' experts run')
      );
    } else {
      el.stats.append(stat('active per token', count(s.active), 'every parameter runs'));
    }
    el.stats.append(stat('stored', bytesText(s.bytes), (s.params ? (s.bytes * 8 / s.params).toFixed(1) : '–') + ' bits per parameter'));
    const perLayer = s.layers.length ? s.layers.reduce(function (sum, row) {
      return sum + row.params;
    }, 0) / s.layers.length : 0;
    el.stats.append(stat('per layer', count(perLayer), s.layers.length + ' layers'));

    // The one bar: everything, by part.
    el.bar.textContent = '';
    for (const group of s.groups) {
      if (!shown(group)) continue;
      const part = node('button', 'mass-part');
      part.type = 'button';
      part.style.flexGrow = String(amount(group));
      part.style.setProperty('--mass', group.colour);
      part.setAttribute('aria-pressed', P.group === group.key ? 'true' : 'false');
      part.setAttribute('aria-label', group.name + ' ' + amountText(amount(group)));
      const share = amount(group) / total;
      if (share > 0.06) part.append(node('span', null, group.name + ' ' + (share * 100).toFixed(0) + '%'));
      part.addEventListener('mousemove', function (event) {
        showTip(event, group.name, [amountText(amount(group)) + ' · ' + (share * 100).toFixed(1) + '% of the model'], group.colour);
      });
      part.addEventListener('mouseleave', hideTip);
      part.addEventListener('click', function () {
        P.group = P.group === group.key ? null : group.key;
        P.layer = null;
        renderParams();
      });
      el.bar.append(part);
    }

    // Layers: one column each, its height its size, stacked by part.
    el.layers.textContent = '';
    let largest = 0;
    for (const row of s.layers) largest = Math.max(largest, amount(row));
    for (const row of s.layers) {
      const column = node('button', 'mass-layer');
      column.type = 'button';
      column.setAttribute('aria-pressed', P.layer === row.layer ? 'true' : 'false');
      column.setAttribute('aria-label', 'layer ' + row.layer + ' ' + amountText(amount(row)));
      const stack = node('span', 'mass-stack');
      stack.style.height = (largest ? (amount(row) / largest) * 100 : 0) + '%';
      for (const group of s.groups) {
        const cell = row.groups[group.key];
        if (!cell || !(P.measure === 'bytes' ? cell.bytes : cell.params)) continue;
        const piece = node('i');
        piece.style.flexGrow = String(P.measure === 'bytes' ? cell.bytes : cell.params);
        piece.style.setProperty('--mass', group.colour);
        if (P.group && P.group !== group.key) piece.classList.add('dim');
        stack.append(piece);
      }
      column.append(stack);
      column.append(node('b', null, String(row.layer)));
      column.addEventListener('mousemove', function (event) {
        const lines = [amountText(amount(row)) + ' in this layer'];
        for (const group of s.groups) {
          const cell = row.groups[group.key];
          const value = cell ? (P.measure === 'bytes' ? cell.bytes : cell.params) : 0;
          if (value) lines.push(group.name + ': ' + amountText(value));
        }
        showTip(event, 'Layer ' + row.layer, lines, TONES.teal);
      });
      column.addEventListener('mouseleave', hideTip);
      column.addEventListener('click', function () {
        P.layer = P.layer === row.layer ? null : row.layer;
        P.group = null;
        renderParams();
      });
      el.layers.append(column);
    }
    el.layers.hidden = s.layers.length === 0;

    // Caption: what the layers do not hold.
    el.caption.textContent = '';
    let outside = 0;
    for (const group of s.groups) {
      if (!shown(group)) continue;
      const inLayers = s.layers.reduce(function (sum, row) {
        const cell = row.groups[group.key];
        return sum + (cell ? (P.measure === 'bytes' ? cell.bytes : cell.params) : 0);
      }, 0);
      outside += amount(group) - inLayers;
    }
    const legend = node('span', 'map-legend');
    for (const group of s.groups) {
      if (!shown(group)) continue;
      const item = node('span');
      const swatch = node('i');
      swatch.style.setProperty('--mass', group.colour);
      item.append(swatch);
      item.append(document.createTextNode(group.name));
      legend.append(item);
    }
    el.caption.append(legend);
    el.caption.append(
      node('span', 'muted', amountText(outside) + ' (' + ((outside / total) * 100).toFixed(0) + '%) sits outside the layers')
    );

    // The list of parts, and what the chosen one is.
    el.groups.textContent = '';
    for (const group of s.groups) {
      if (!shown(group)) continue;
      const row = node('button');
      row.type = 'button';
      row.style.setProperty('--mass', group.colour);
      row.setAttribute('aria-pressed', P.group === group.key ? 'true' : 'false');
      row.append(node('i'));
      row.append(node('span', null, group.name));
      row.append(node('b', null, amountText(amount(group))));
      row.append(node('small', null, ((amount(group) / total) * 100).toFixed(1) + '%'));
      row.addEventListener('click', function () {
        P.group = P.group === group.key ? null : group.key;
        P.layer = null;
        renderParams();
      });
      el.groups.append(row);
    }
    renderInfo();
  }

  function tensorList(entries) {
    const list = node('div', 'tensor-list');
    for (const entry of entries.slice(0, 8)) {
      const row = node('button', 'tensor-row');
      row.type = 'button';
      row.append(node('span', null, entry.name));
      row.append(node('code', null, (entry.shape || []).join('×') + ' ' + entry.format));
      row.append(node('b', null, amountText(P.measure === 'bytes' ? entry.bytes : entry.params)));
      row.addEventListener('click', function () {
        for (const other of list.querySelectorAll('.tensor-row[aria-pressed="true"]')) other.setAttribute('aria-pressed', 'false');
        row.setAttribute('aria-pressed', 'true');
        const out = list.querySelector('.tensor-stats') || node('div', 'tensor-stats');
        out.textContent = 'reading ' + entry.name + '…';
        row.after(out);
        app.apiJson('/lens/tensors/stats?name=' + encodeURIComponent(entry.name)).then(
          function (stats) {
            out.textContent =
              'min ' + app.fmt(stats.min) + ' · max ' + app.fmt(stats.max) + ' · mean ' + app.fmt(stats.mean) +
              ' · rms ' + app.fmt(stats.rms);
          },
          function (error) {
            out.textContent = error.message;
          }
        );
      });
      list.append(row);
    }
    if (entries.length > 8) list.append(node('span', 'fine', 'and ' + (entries.length - 8) + ' more: the weights table lists all of them'));
    return list;
  }

  function renderInfo() {
    const s = P.summary;
    el.info.textContent = '';
    if (P.layer !== null) {
      const row = s.layers.find(function (entry) {
        return entry.layer === P.layer;
      });
      if (!row) return;
      el.info.append(node('h3', null, 'Layer ' + row.layer));
      el.info.append(node('span', 'exact-count', row.params.toLocaleString() + ' parameters · ' + bytesText(row.bytes)));
      const entries = [];
      for (const group of s.groups) {
        for (const entry of group.tensors) if (layerOf(entry.name) === row.layer) entries.push(entry);
      }
      entries.sort(function (a, b) {
        return (P.measure === 'bytes' ? b.bytes - a.bytes : b.params - a.params);
      });
      el.info.append(tensorList(entries));
      return;
    }
    const group = s.groups.find(function (entry) {
      return entry.key === P.group;
    });
    if (!group) {
      const p = node('p', 'muted');
      p.textContent = 'Click a part, in the bar or this list, for what it does and its largest tensors. Click a layer for what is in it.';
      el.info.append(p);
      return;
    }
    el.info.style.setProperty('--mass', group.colour);
    el.info.append(node('h3', null, group.name));
    el.info.append(
      node('span', 'exact-count', group.params.toLocaleString() + ' parameters · ' + bytesText(group.bytes) + ' · ' + group.tensors.length + ' tensors')
    );
    el.info.append(node('p', null, group.about));
    el.info.append(tensorList(group.tensors));
  }

  async function loadParams(info) {
    if (!el.panel) return null;
    try {
      const tensors = await app.apiJson('/lens/tensors');
      P.summary = summarise(tensors, info);
      el.panel.hidden = P.summary.tensors === 0;
      renderParams();
      return P.summary;
    } catch (error) {
      el.title.textContent = 'cannot read the tensors: ' + error.message;
      return null;
    }
  }

  // -------------------------------------------------------------------------------------------
  // Start
  // -------------------------------------------------------------------------------------------

  for (const select of document.querySelectorAll('select[data-segmented]')) segment(select);
  wireGuide();
  if (el.measure) {
    el.measure.addEventListener('change', function () {
      P.measure = el.measure.value;
      renderParams();
    });
  }

  app.apiJson('/lens/info').then(
    function (info) {
      renderStats(info, null);
      loadParams(info).then(function (summary) {
        renderStats(info, summary);
      });
    },
    function () {}
  );
})();
