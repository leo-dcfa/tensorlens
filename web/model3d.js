// TensorLens dashboard, the model in 3D: the model laid out left to right as it runs, one plate of light per layer
// visit, from the token coming in, through its embedding and every layer, to the output head and the next token.
// Each plate is a field of dots: the top band is attention, the bottom band the MLP (or the grid of experts), and
// the more a part wrote for this token the more of its dots are lit. Threads of light carry the residual stream
// from plate to plate, as many as it is big, and light up as the token passes.
// Plain WebGL 1 with no library, like the rest of the dashboard: nothing is fetched but what the server sends.

(function () {
  'use strict';

  // -------------------------------------------------------------------------------------------
  // Matrices and the layout (pure: web/selfcheck.mjs runs these without a page). Column major, as GL reads them.
  // -------------------------------------------------------------------------------------------

  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const out = new Float32Array(16);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) / (near - far);
    out[11] = -1;
    out[14] = (2 * far * near) / (near - far);
    return out;
  }

  function sub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }

  function dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function normalize(a) {
    const length = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / length, a[1] / length, a[2] / length];
  }

  function lookAt(eye, target, up) {
    const z = normalize(sub(eye, target));
    const x = normalize(cross(up, z));
    const y = cross(z, x);
    const out = new Float32Array(16);
    out[0] = x[0];
    out[1] = y[0];
    out[2] = z[0];
    out[4] = x[1];
    out[5] = y[1];
    out[6] = z[1];
    out[8] = x[2];
    out[9] = y[2];
    out[10] = z[2];
    out[12] = -dot(x, eye);
    out[13] = -dot(y, eye);
    out[14] = -dot(z, eye);
    out[15] = 1;
    return out;
  }

  function multiply(a, b) {
    const out = new Float32Array(16);
    for (let column = 0; column < 4; column += 1) {
      for (let row = 0; row < 4; row += 1) {
        let sum = 0;
        for (let k = 0; k < 4; k += 1) sum += a[k * 4 + row] * b[column * 4 + k];
        out[column * 4 + row] = sum;
      }
    }
    return out;
  }

  /// A world point -> [x, y] in pixels from the top left, and whether it is in front of the camera.
  function project(matrix, point, width, height) {
    const x = point[0];
    const y = point[1];
    const z = point[2];
    const cx = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
    const cy = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
    const cw = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15];
    if (cw <= 0.0001) return null;
    return [((cx / cw + 1) / 2) * width, ((1 - cy / cw) / 2) * height];
  }

  /// A plate stands upright across the model's axis (x): it is HEIGHT tall (y) and WIDTH deep (z).
  const HEIGHT = 3.2;
  const WIDTH = 2.4;
  const HALF_H = HEIGHT / 2;
  const HALF_W = WIDTH / 2;
  /// Above SPLIT a plate is attention, below it the MLP or the experts.
  const SPLIT = 0.3;
  const FOV = (30 * Math.PI) / 180;

  /// Where everything sits for a model with `visits` plates and `experts` routed experts a layer. Plate -1 is
  /// the embedding and plate `visits` the output head; they stand a little apart from the layers.
  function layout(visits, experts) {
    const gap = Math.max(0.3, Math.min(0.95, 15 / Math.max(1, visits)));
    const span = Math.max(0, visits - 1) * gap;
    const lead = Math.max(1.4, gap * 2);
    const first = -span / 2;
    const x = function (index) {
      if (index < 0) return first - lead;
      if (index >= visits) return first + span + lead;
      return first + index * gap;
    };
    return {
      gap: gap,
      visits: visits,
      height: HEIGHT,
      width: WIDTH,
      split: SPLIT,
      grid: experts > 0 ? expertGrid(experts) : null,
      x: x,
      /// Where the token comes in and where the next token goes out.
      input: x(-1) - 2.6,
      output: x(visits) + 2.6,
      /// The point along the model of a cursor between plates (-1 .. visits).
      at: function (t) {
        const clamped = Math.max(-1, Math.min(visits, t));
        const index = Math.floor(clamped);
        if (index >= visits) return x(visits);
        return x(index) + (x(index + 1) - x(index)) * (clamped - index);
      },
    };
  }

  /// Experts fill the lower band of a plate: z -1.1..1.1 across, y -1.5..0.2 up, in a grid about as square as
  /// its cells. A cell is [z, y].
  function expertGrid(count) {
    const z0 = -1.1;
    const z1 = 1.1;
    const y0 = -1.5;
    const y1 = SPLIT - 0.1;
    const cols = Math.max(1, Math.round(Math.sqrt((count * (z1 - z0)) / (y1 - y0))));
    const rows = Math.ceil(count / cols);
    const cw = (z1 - z0) / cols;
    const ch = (y1 - y0) / rows;
    return {
      count: count,
      cols: cols,
      rows: rows,
      cw: cw,
      ch: ch,
      centre: function (expert) {
        const col = expert % cols;
        const row = Math.floor(expert / cols);
        return [z0 + (col + 0.5) * cw, y1 - (row + 0.5) * ch];
      },
      at: function (z, y) {
        if (z < z0 || z > z1 || y < y0 || y > y1) return null;
        const col = Math.min(cols - 1, Math.floor((z - z0) / cw));
        const row = Math.min(rows - 1, Math.floor((y1 - y) / ch));
        const expert = row * cols + col;
        return expert < count ? expert : null;
      },
    };
  }

  /// The camera's eye for an orbit around `target`.
  function orbitEye(target, yaw, pitch, distance) {
    return [
      target[0] + distance * Math.cos(pitch) * Math.sin(yaw),
      target[1] + distance * Math.sin(pitch),
      target[2] + distance * Math.cos(pitch) * Math.cos(yaw),
    ];
  }

  /// The ray through pixel (px, py) of a width x height view, from an orbit camera.
  function rayThrough(eye, target, px, py, width, height) {
    const forward = normalize(sub(target, eye));
    const right = normalize(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    const t = Math.tan(FOV / 2);
    const nx = ((px / width) * 2 - 1) * t * (width / height);
    const ny = (1 - (py / height) * 2) * t;
    return {
      origin: eye,
      dir: normalize([
        forward[0] + right[0] * nx + up[0] * ny,
        forward[1] + right[1] * nx + up[1] * ny,
        forward[2] + right[2] * nx + up[2] * ny,
      ]),
    };
  }

  /// Which plate a ray meets first, from the embedding (-1) to the output head: { index, y, z, distance }.
  function pickPlate(ray, lay) {
    if (Math.abs(ray.dir[0]) < 1e-6) return null;
    let best = null;
    for (let index = -1; index <= lay.visits; index += 1) {
      const distance = (lay.x(index) - ray.origin[0]) / ray.dir[0];
      if (distance <= 0) continue;
      const y = ray.origin[1] + ray.dir[1] * distance;
      const z = ray.origin[2] + ray.dir[2] * distance;
      if (Math.abs(y) > HALF_H || Math.abs(z) > HALF_W) continue;
      if (!best || distance < best.distance) best = { index: index, y: y, z: z, distance: distance };
    }
    return best;
  }

  window.tensorlens3d = {
    perspective: perspective,
    lookAt: lookAt,
    multiply: multiply,
    project: project,
    layout: layout,
    orbitEye: orbitEye,
    rayThrough: rayThrough,
    pickPlate: pickPlate,
  };

  const app = window.tensorlens;
  const canvas = document.getElementById('m3-canvas');
  if (!app || !app.apiJson || !canvas) return;
  const S = app.state;

  const el = {
    panel: document.getElementById('model3d-panel'),
    stage: document.getElementById('m3-stage'),
    labels: document.getElementById('m3-labels'),
    hover: document.getElementById('m3-hover'),
    title: document.getElementById('m3-title'),
    mode: document.getElementById('m3-mode'),
    play: document.getElementById('m3-play'),
    back: document.getElementById('m3-back'),
    next: document.getElementById('m3-next'),
    scrub: document.getElementById('m3-scrub'),
    ticks: document.getElementById('m3-ticks'),
    now: document.getElementById('m3-now'),
    count: document.getElementById('m3-count'),
    tokens: document.getElementById('m3-tokens'),
    speed: document.getElementById('m3-speed'),
    inspector: document.getElementById('m3-inspector'),
    insToken: document.getElementById('ins-token'),
    insId: document.getElementById('ins-id'),
    insPhase: document.getElementById('ins-phase'),
    insWave: document.getElementById('ins-wave'),
    insWaveNote: document.getElementById('ins-wave-note'),
    insAt: document.getElementById('ins-at'),
    insLensTitle: document.getElementById('ins-lens-title'),
    insLens: document.getElementById('ins-lens'),
    insNext: document.getElementById('ins-next'),
  };

  // -------------------------------------------------------------------------------------------
  // Colours: one meaning each, as in the rest of the dashboard
  // -------------------------------------------------------------------------------------------

  function hex(value, alpha) {
    const n = parseInt(value.slice(1), 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha === undefined ? 1 : alpha];
  }

  function mix(a, b, t) {
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t];
  }

  function withAlpha(colour, alpha) {
    return [colour[0], colour[1], colour[2], alpha];
  }

  const C = {
    teal: hex('#56efe1'),
    sky: hex('#6fb8ff'),
    violet: hex('#a886ff'),
    pink: hex('#f07ad6'),
    gold: hex('#ffbe6f'),
    white: hex('#eef4ff'),
    ablated: hex('#ff5a6e'),
    intervened: hex('#f97848'),
    idle: hex('#3a4a66'),
  };

  const TONE = { teal: '#56efe1', sky: '#6fb8ff', violet: '#a886ff', pink: '#f07ad6', gold: '#ffbe6f' };

  /// The colour of plate `visit`: sky to violet to pink across the layers, bluer for local attention.
  function plateColour(visit) {
    if (visit < 0) return C.teal;
    if (visit >= M.lay.visits) return C.gold;
    const t = M.lay.visits > 1 ? visit / (M.lay.visits - 1) : 0.5;
    let colour = t < 0.5 ? mix(C.sky, C.violet, t * 2) : mix(C.violet, C.pink, (t - 0.5) * 2);
    const entry = info(visit);
    if (entry && entry.local_attention) colour = mix(colour, C.sky, 0.6);
    return colour;
  }

  function css(colour) {
    return 'rgb(' + Math.round(colour[0] * 255) + ',' + Math.round(colour[1] * 255) + ',' + Math.round(colour[2] * 255) + ')';
  }

  /// The same dots every time for the same plate: a small seeded generator.
  function random(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // -------------------------------------------------------------------------------------------
  // Geometry: dots, lines and flat triangles, each vertex with how far along the model it is (s), so the token
  // passing lights it with a uniform and nothing is rebuilt while it plays
  // -------------------------------------------------------------------------------------------

  /// Anything with this s is always lit and never pulses.
  const ALWAYS = -100;

  function Mesh() {
    this.pp = [];
    this.pc = [];
    this.ps = [];
    this.pz = [];
    this.lp = [];
    this.lc = [];
    this.ls = [];
    this.tp = [];
    this.tc = [];
    this.ts = [];
  }

  Mesh.prototype.point = function (p, size, colour, s) {
    this.pp.push(p[0], p[1], p[2]);
    this.pc.push(colour[0], colour[1], colour[2], colour[3]);
    this.ps.push(s);
    this.pz.push(size);
  };

  Mesh.prototype.line = function (a, b, colourA, colourB, sa, sb) {
    this.lp.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    this.lc.push(colourA[0], colourA[1], colourA[2], colourA[3], colourB[0], colourB[1], colourB[2], colourB[3]);
    this.ls.push(sa, sb === undefined ? sa : sb);
  };

  Mesh.prototype.quad = function (a, b, c, d, colour, s) {
    for (const v of [a, b, c, a, c, d]) {
      this.tp.push(v[0], v[1], v[2]);
      this.tc.push(colour[0], colour[1], colour[2], colour[3]);
      this.ts.push(s);
    }
  };

  /// The outline of a plate, or of a rectangle on it (z0..z1 across, y0..y1 up).
  Mesh.prototype.frame = function (x, z0, z1, y0, y1, colour, s) {
    const a = [x, y0, z0];
    const b = [x, y0, z1];
    const c = [x, y1, z1];
    const d = [x, y1, z0];
    this.line(a, b, colour, colour, s);
    this.line(b, c, colour, colour, s);
    this.line(c, d, colour, colour, s);
    this.line(d, a, colour, colour, s);
  };

  /// A bundle of curved threads from points on one plate (or one point) to points on another (or one point),
  /// pinched towards the axis between them.
  Mesh.prototype.threads = function (options) {
    const rng = options.rng;
    const segments = 7;
    for (let index = 0; index < options.count; index += 1) {
      const from = options.from || [options.xa, (rng() * 2 - 1) * HALF_H * 0.94, (rng() * 2 - 1) * HALF_W * 0.94];
      const to = options.to || [options.xb, (rng() * 2 - 1) * HALF_H * 0.94, (rng() * 2 - 1) * HALF_W * 0.94];
      const pinch = options.pinch;
      const wobble = options.wobble || 0;
      const c1 = [
        from[0] + (to[0] - from[0]) * 0.36,
        (options.from ? to[1] * 0.25 : from[1] * pinch) + (rng() - 0.5) * wobble,
        (options.from ? to[2] * 0.25 : from[2] * pinch) + (rng() - 0.5) * wobble,
      ];
      const c2 = [
        from[0] + (to[0] - from[0]) * 0.64,
        (options.to ? from[1] * 0.25 : to[1] * pinch) + (rng() - 0.5) * wobble,
        (options.to ? from[2] * 0.25 : to[2] * pinch) + (rng() - 0.5) * wobble,
      ];
      const alpha = options.alpha * (0.45 + 0.75 * rng());
      let previous = from;
      for (let step = 1; step <= segments; step += 1) {
        const u = step / segments;
        const v = 1 - u;
        const point = [0, 1, 2].map(function (k) {
          return v * v * v * from[k] + 3 * v * v * u * c1[k] + 3 * v * u * u * c2[k] + u * u * u * to[k];
        });
        const u0 = (step - 1) / segments;
        this.line(
          previous,
          point,
          withAlpha(mix(options.colourA, options.colourB, u0), alpha),
          withAlpha(mix(options.colourA, options.colourB, u), alpha),
          options.sa + (options.sb - options.sa) * u0,
          options.sa + (options.sb - options.sa) * u
        );
        previous = point;
      }
    }
  };

  // -------------------------------------------------------------------------------------------
  // WebGL
  // -------------------------------------------------------------------------------------------

  // How lit a vertex is: everything the token has passed is lit, what is ahead is dim, and the front glows.
  const VERTEX = [
    'attribute vec3 aPos;',
    'attribute vec4 aColor;',
    'attribute float aS;',
    'attribute float aSize;',
    'uniform mat4 uViewProj;',
    'uniform float uT;',
    'uniform float uScale;',
    'uniform float uDim;',
    'varying vec4 vColor;',
    'void main() {',
    '  gl_Position = uViewProj * vec4(aPos, 1.0);',
    '  float lit = 1.0 - smoothstep(uT - 0.05, uT + 0.6, aS);',
    '  float front = exp(-pow((aS - uT) * 2.4, 2.0)) * step(-50.0, aS);',
    '  vColor = vec4(aColor.rgb + front * 0.25, aColor.a * (mix(uDim, 1.0, lit) + 0.9 * front));',
    '  gl_PointSize = clamp(aSize * uScale / gl_Position.w, 1.0, 96.0);',
    '}',
  ].join('\n');

  const POINT_FRAGMENT = [
    'precision mediump float;',
    'varying vec4 vColor;',
    'void main() {',
    '  vec2 d = gl_PointCoord * 2.0 - 1.0;',
    '  float r = dot(d, d);',
    '  if (r > 1.0) discard;',
    '  float a = (0.8 * exp(-r * 5.0) + 0.2 * (1.0 - r)) * vColor.a;',
    '  gl_FragColor = vec4(vColor.rgb * a, a);',
    '}',
  ].join('\n');

  const FLAT_FRAGMENT = [
    'precision mediump float;',
    'varying vec4 vColor;',
    'void main() {',
    '  gl_FragColor = vec4(vColor.rgb * vColor.a, vColor.a);',
    '}',
  ].join('\n');

  let gl = null;
  try {
    gl = canvas.getContext('webgl', { antialias: true, alpha: true, premultipliedAlpha: true }) || canvas.getContext('experimental-webgl');
  } catch (error) {
    gl = null;
  }
  if (!gl) {
    const note = document.createElement('p');
    note.className = 'm3-none muted';
    note.textContent = 'This browser cannot draw WebGL, so the 3D view is off. Every other panel works without it.';
    el.stage.replaceChildren(note);
    return;
  }

  function compile(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  }

  const ATTRIBUTES = ['aPos', 'aColor', 'aS', 'aSize'];
  const UNIFORMS = ['uViewProj', 'uT', 'uScale', 'uDim'];

  function program(fragment) {
    const handle = gl.createProgram();
    gl.attachShader(handle, compile(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(handle, compile(gl.FRAGMENT_SHADER, fragment));
    // Attribute 0 must always be an array; the position always is.
    ATTRIBUTES.forEach(function (name, index) {
      gl.bindAttribLocation(handle, index, name);
    });
    gl.linkProgram(handle);
    if (!gl.getProgramParameter(handle, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(handle));
    const out = { handle: handle, a: {}, u: {} };
    for (const name of ATTRIBUTES) out.a[name] = gl.getAttribLocation(handle, name);
    for (const name of UNIFORMS) out.u[name] = gl.getUniformLocation(handle, name);
    return out;
  }

  const pointProgram = program(POINT_FRAGMENT);
  const flatProgram = program(FLAT_FRAGMENT);

  /// GPU copies of one mesh.
  function Buffers() {
    for (const name of ['pp', 'pc', 'ps', 'pz', 'lp', 'lc', 'ls', 'tp', 'tc', 'ts']) this[name] = gl.createBuffer();
    this.points = 0;
    this.lines = 0;
    this.triangles = 0;
  }

  function upload(buffer, data) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
  }

  Buffers.prototype.load = function (mesh) {
    for (const name of ['pp', 'pc', 'ps', 'pz', 'lp', 'lc', 'ls', 'tp', 'tc', 'ts']) upload(this[name], mesh[name]);
    this.points = mesh.pp.length / 3;
    this.lines = mesh.lp.length / 3;
    this.triangles = mesh.tp.length / 3;
  };

  function bind(location, buffer, size) {
    if (location < 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
  }

  function constant(location, value) {
    if (location < 0) return;
    gl.disableVertexAttribArray(location);
    gl.vertexAttrib1f(location, value);
  }

  const staticBuffers = new Buffers();
  const dynamicBuffers = new Buffers();

  // -------------------------------------------------------------------------------------------
  // State
  // -------------------------------------------------------------------------------------------

  const YAW = -0.62;
  const PITCH = 0.13;

  const M = {
    lay: layout(1, 0),
    width: 1,
    height: 1,
    viewProj: null,
    eye: [0, 0, 10],
    camera: { yaw: YAW, pitch: PITCH, distance: 14, target: [0, 0, 0] },
    goal: { yaw: YAW, pitch: PITCH, distance: 14, target: [0, 0, 0] },
    follow: false,
    /// The token shown and how far along it is: -1 is its embedding, `visits` the output head.
    cursor: { position: 0, t: -1 },
    playing: false,
    following: false,
    hold: 0,
    speed: 1,
    hover: null,
    drag: null,
    staticDirty: true,
    visible: true,
    raf: 0,
    last: 0,
    selfSelect: false,
    pinTimer: 0,
    labelPool: [],
    chipsKey: '',
    inspectorKey: '',
  };

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function columns() {
    return S.columns.filter(Boolean);
  }

  function lastPosition() {
    for (let index = S.columns.length - 1; index >= 0; index -= 1) if (S.columns[index]) return index;
    return null;
  }

  function currentColumn() {
    return S.columns[M.cursor.position] || null;
  }

  /// Plates in the schedule the shown token ran under.
  function visitCount() {
    const column = currentColumn();
    if (column && column.visits && column.visits.length) return column.visits.length;
    return S.visits.length || (S.info ? S.info.num_layers : 1) || 1;
  }

  function expertCount() {
    return S.info && S.info.num_experts ? S.info.num_experts : 0;
  }

  function info(visit) {
    return app.visitInfo(currentColumn(), visit);
  }

  function looped() {
    return S.visits.some(function (item) {
      return item.stage === 'core';
    });
  }

  function visitName(visit) {
    const entry = info(visit);
    if (!entry) return 'visit ' + visit;
    return 'Layer ' + entry.layer + (looped() ? ' · ' + app.visitLabel(entry) : '');
  }

  function shortName(visit) {
    const entry = info(visit);
    if (!entry) return 'v' + visit;
    return 'L' + entry.layer + (entry.stage === 'core' ? ' p' + (entry.pass + 1) : '');
  }

  /// The token the model went on with after the shown one.
  function chosenToken(column) {
    if (!column) return null;
    const id = app.chosenTokenId(column.position);
    const after = S.columns[column.position + 1];
    if (after && after.token && after.token.id === id) return after.token;
    const candidate = (column.next || []).find(function (item) {
      return item.token && item.token.id === id;
    });
    return candidate ? candidate.token : null;
  }

  function norm(value, max) {
    return Math.max(0, Math.min(1, (value || 0) / (max || 1)));
  }

  // -------------------------------------------------------------------------------------------
  // Building the scene
  // -------------------------------------------------------------------------------------------

  function relayout() {
    const visits = visitCount();
    const experts = expertCount();
    if (M.lay.visits !== visits || (M.lay.grid ? M.lay.grid.count : 0) !== experts) {
      M.lay = layout(visits, experts);
      M.staticDirty = true;
      return true;
    }
    return false;
  }

  /// A field of dots on one plate: a jittered grid, so it reads as a surface. `bright(y, z)` says how likely a
  /// dot there is to be lit (0..1); the others stay faint.
  function dotField(mesh, x, count, rng, tint, bright, s, skip) {
    const cols = Math.max(4, Math.round(Math.sqrt((count * WIDTH) / HEIGHT)));
    const rows = Math.ceil(count / cols);
    for (let row = 0; row < rows; row += 1) {
      for (let col = 0; col < cols; col += 1) {
        const z = -HALF_W + ((col + 0.15 + 0.7 * rng()) / cols) * WIDTH;
        const y = -HALF_H + ((row + 0.15 + 0.7 * rng()) / rows) * HEIGHT;
        const roll = rng();
        const flicker = rng();
        if (skip && skip(y, z)) continue;
        const colour = tint(y, z);
        const chance = bright(y, z);
        if (roll < chance) {
          mesh.point([x, y, z], 0.05 + 0.035 * flicker, withAlpha(colour, 0.5 + 0.5 * flicker), s);
        } else {
          mesh.point([x, y, z], 0.034, withAlpha(colour, 0.1 + 0.08 * flicker), s);
        }
      }
    }
  }

  /// What stays put while a token plays: the plates with this token's numbers in them, and the threads.
  function buildStatic() {
    const lay = M.lay;
    const mesh = new Mesh();
    const column = currentColumn();
    const max = S.max || { resid: 1, attn: 1, mlp: 1 };
    const visits = lay.visits;
    const perPlate = Math.max(480, Math.min(1600, Math.round(36000 / Math.max(1, visits))));
    const tokenSeed = column && column.token ? column.token.id : 7;

    // The token coming in, fanning out onto its embedding.
    const embedX = lay.x(-1);
    mesh.threads({
      rng: random(11 + tokenSeed),
      count: 150,
      from: [lay.input, 0, 0],
      xb: embedX,
      pinch: 0.5,
      wobble: 0.5,
      colourA: C.teal,
      colourB: C.teal,
      alpha: 0.32,
      sa: -1.4,
      sb: -1,
    });
    dotField(
      mesh,
      embedX,
      Math.round(perPlate * 0.8),
      random(5 + tokenSeed),
      function () {
        return C.teal;
      },
      function () {
        return column ? 0.42 : 0.05;
      },
      -1
    );
    mesh.frame(embedX, -HALF_W, HALF_W, -HALF_H, HALF_H, withAlpha(C.teal, 0.55), -1);
    mesh.quad([embedX, -HALF_H, -HALF_W], [embedX, -HALF_H, HALF_W], [embedX, HALF_H, HALF_W], [embedX, HALF_H, -HALF_W], withAlpha(C.teal, 0.035), -1);

    for (let visit = 0; visit < visits; visit += 1) {
      const x = lay.x(visit);
      const colour = plateColour(visit);
      const trace = column && column.visits ? column.visits[visit] : null;
      const entry = info(visit);
      const rng = random(1009 * (visit + 3) + tokenSeed);
      const attn = trace ? norm(trace.attn_norm, max.attn) : 0;
      const mlp = trace ? norm(trace.mlp_norm, max.mlp) : 0;
      const resid = trace ? norm(trace.resid_norm, max.resid) : 0.3;

      // The stream arriving from the plate before: as many threads as it is big.
      const before = visit === 0 ? -1 : visit - 1;
      mesh.threads({
        rng: rng,
        count: Math.round(18 + 52 * Math.sqrt(resid)),
        xa: lay.x(before),
        xb: x,
        pinch: 0.42,
        wobble: 0.25,
        colourA: plateColour(before),
        colourB: colour,
        alpha: trace ? 0.3 : 0.08,
        sa: before,
        sb: visit,
      });

      const attnTint = mix(colour, C.sky, 0.3);
      const mlpTint = mix(colour, C.violet, 0.25);
      dotField(
        mesh,
        x,
        perPlate,
        rng,
        function (y) {
          return y > SPLIT ? attnTint : mlpTint;
        },
        function (y) {
          if (!trace) return 0;
          return 0.06 + 0.82 * Math.sqrt(y > SPLIT ? attn : mlp);
        },
        visit,
        function (y) {
          // A clear line between attention and the MLP, and no dots where the experts' grid goes.
          return Math.abs(y - SPLIT) < 0.06 || (lay.grid && y < SPLIT);
        }
      );

      if (lay.grid && entry) {
        const grid = lay.grid;
        const routed = new Map();
        if (trace && trace.experts) {
          trace.experts.forEach(function (hit, rank) {
            routed.set(hit.expert, { rank: rank, weight: hit.weight });
          });
        }
        const top = trace && trace.experts && trace.experts[0] ? trace.experts[0].weight || 1 : 1;
        const each = Math.max(1, Math.min(6, Math.round((perPlate * 0.5) / grid.count)));
        for (let expert = 0; expert < grid.count; expert += 1) {
          const key = entry.layer + ':' + expert;
          const centre = grid.centre(expert);
          const used = Math.pow((S.expertCounts.get(key) || 0) / (S.expertMax || 1), 0.6);
          const hit = routed.get(expert);
          let tint = mix(C.idle, mlpTint, 0.35 + 0.65 * used);
          let alpha = 0.1 + 0.3 * used;
          let size = 0.034;
          if (hit) {
            tint = hit.rank === 0 ? C.gold : C.violet;
            alpha = 0.55 + 0.45 * Math.max(0, hit.weight / top);
            size = 0.065;
          }
          if (S.ablated.has(key)) {
            tint = C.ablated;
            alpha = 0.8;
          }
          for (let k = 0; k < each; k += 1) {
            const z = centre[0] + (rng() - 0.5) * grid.cw * 0.7;
            const y = centre[1] + (rng() - 0.5) * grid.ch * 0.7;
            mesh.point([x, y, z], size, withAlpha(tint, alpha), visit);
          }
        }
      }

      const edge = trace && trace.intervened ? withAlpha(C.intervened, 0.95) : withAlpha(colour, 0.5);
      mesh.frame(x, -HALF_W, HALF_W, -HALF_H, HALF_H, edge, visit);
      mesh.line([x, SPLIT, -HALF_W], [x, SPLIT, HALF_W], withAlpha(colour, 0.22), withAlpha(colour, 0.22), visit);
      mesh.quad([x, -HALF_H, -HALF_W], [x, -HALF_H, HALF_W], [x, HALF_H, HALF_W], [x, HALF_H, -HALF_W], withAlpha(colour, 0.03), visit);
    }

    // The output head, and the next token leaving it.
    const headX = lay.x(visits);
    const last = column && column.visits ? column.visits[visits - 1] : null;
    mesh.threads({
      rng: random(31 + tokenSeed),
      count: Math.round(20 + 40 * (last ? norm(last.resid_norm, max.resid) : 0.3)),
      xa: lay.x(visits - 1),
      xb: headX,
      pinch: 0.45,
      wobble: 0.3,
      colourA: plateColour(visits - 1),
      colourB: C.gold,
      alpha: 0.17,
      sa: visits - 1,
      sb: visits,
    });
    const confidence = column && column.next && column.next[0] ? column.next[0].prob : 0.2;
    dotField(
      mesh,
      headX,
      Math.round(perPlate * 0.8),
      random(17 + tokenSeed),
      function () {
        return C.gold;
      },
      function () {
        return column ? 0.15 + 0.6 * confidence : 0.05;
      },
      visits
    );
    mesh.frame(headX, -HALF_W, HALF_W, -HALF_H, HALF_H, withAlpha(C.gold, 0.55), visits);
    mesh.quad([headX, -HALF_H, -HALF_W], [headX, -HALF_H, HALF_W], [headX, HALF_H, HALF_W], [headX, HALF_H, -HALF_W], withAlpha(C.gold, 0.03), visits);
    mesh.threads({
      rng: random(41 + tokenSeed),
      count: 150,
      xa: headX,
      to: [lay.output, 0, 0],
      pinch: 0.5,
      wobble: 0.5,
      colourA: C.gold,
      colourB: C.gold,
      alpha: 0.32,
      sa: visits,
      sb: visits,
    });

    staticBuffers.load(mesh);
    M.staticDirty = false;
  }

  /// What moves: the token, its trail, and the outlines of the pinned and hovered plates.
  function buildDynamic() {
    const lay = M.lay;
    const mesh = new Mesh();
    const column = currentColumn();
    const t = M.cursor.t;
    // The ends of the model always glow: the token coming in, and the next token once it is reached.
    mesh.point([lay.input, 0, 0], 0.9, withAlpha(C.teal, 0.5), ALWAYS);
    mesh.point([lay.input, 0, 0], 0.28, withAlpha(C.white, 0.9), ALWAYS);
    if (column && t >= lay.visits - 0.02) {
      mesh.point([lay.output, 0, 0], 1.0, withAlpha(C.gold, 0.6), ALWAYS);
      mesh.point([lay.output, 0, 0], 0.3, withAlpha(C.white, 0.95), ALWAYS);
    }
    if (column) {
      const x = lay.at(t);
      const colour = plateColour(Math.round(Math.max(-1, Math.min(lay.visits, t))));
      const pulse = 1 + 0.08 * Math.sin(M.last / 200);
      mesh.point([x, 0, 0], 1.5 * pulse, withAlpha(colour, 0.38), ALWAYS);
      mesh.point([x, 0, 0], 0.45 * pulse, withAlpha(C.white, 0.85), ALWAYS);
      if (M.playing && !reducedMotion) {
        for (let step = 1; step <= 6; step += 1) {
          const back = lay.at(t - step * 0.18);
          if (back >= x) break;
          mesh.point([back, 0, 0], 0.6 * (1 - step * 0.12), withAlpha(colour, 0.32 - step * 0.045), ALWAYS);
        }
      }
    }
    const selected = S.selected;
    if (selected && column && selected.position === column.position && selected.visit < lay.visits) {
      const x = lay.x(selected.visit);
      mesh.frame(x, -HALF_W - 0.06, HALF_W + 0.06, -HALF_H - 0.06, HALF_H + 0.06, withAlpha(C.gold, 1), ALWAYS);
    }
    const hover = M.hover;
    if (hover && hover.visit >= -1 && hover.visit <= lay.visits) {
      const x = lay.x(hover.visit);
      const soft = withAlpha(C.white, 0.75);
      if (hover.kind === 'expert') {
        const centre = lay.grid.centre(hover.expert);
        const cw = lay.grid.cw / 2;
        const ch = lay.grid.ch / 2;
        mesh.frame(x, centre[0] - cw, centre[0] + cw, centre[1] - ch, centre[1] + ch, soft, ALWAYS);
      } else if (hover.kind === 'attn') {
        mesh.frame(x, -HALF_W, HALF_W, SPLIT, HALF_H, soft, ALWAYS);
      } else if (hover.kind === 'mlp') {
        mesh.frame(x, -HALF_W, HALF_W, -HALF_H, SPLIT, soft, ALWAYS);
      } else {
        mesh.frame(x, -HALF_W - 0.03, HALF_W + 0.03, -HALF_H - 0.03, HALF_H + 0.03, soft, ALWAYS);
      }
    }
    dynamicBuffers.load(mesh);
  }

  // -------------------------------------------------------------------------------------------
  // Drawing
  // -------------------------------------------------------------------------------------------

  function resize() {
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(1, canvas.clientWidth);
    const height = Math.max(1, canvas.clientHeight);
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const changed = M.width !== width || M.height !== height;
    M.width = width;
    M.height = height;
    // The stage is as tall as the inspector beside it, which grows as it fills: a camera still where the last
    // fit put it is fitted again, one the reader has moved is left alone.
    if (changed && M.lay && atFit()) fitCamera(false);
  }

  /// Whether the camera is still headed where the last fit sent it.
  function atFit() {
    const fit = M.fit;
    const goal = M.goal;
    if (!fit || !goal || M.follow) return false;
    return goal.yaw === fit.yaw && goal.pitch === fit.pitch && goal.distance === fit.distance &&
      goal.target[0] === fit.target[0] && goal.target[1] === fit.target[1] && goal.target[2] === fit.target[2];
  }

  function draw(buffers) {
    if (buffers.triangles || buffers.lines) {
      gl.useProgram(flatProgram.handle);
      setUniforms(flatProgram);
      constant(flatProgram.a.aSize, 0);
      if (buffers.triangles) {
        bind(flatProgram.a.aPos, buffers.tp, 3);
        bind(flatProgram.a.aColor, buffers.tc, 4);
        bind(flatProgram.a.aS, buffers.ts, 1);
        gl.drawArrays(gl.TRIANGLES, 0, buffers.triangles);
      }
      if (buffers.lines) {
        bind(flatProgram.a.aPos, buffers.lp, 3);
        bind(flatProgram.a.aColor, buffers.lc, 4);
        bind(flatProgram.a.aS, buffers.ls, 1);
        gl.drawArrays(gl.LINES, 0, buffers.lines);
      }
    }
    if (buffers.points) {
      gl.useProgram(pointProgram.handle);
      setUniforms(pointProgram);
      bind(pointProgram.a.aPos, buffers.pp, 3);
      bind(pointProgram.a.aColor, buffers.pc, 4);
      bind(pointProgram.a.aS, buffers.ps, 1);
      bind(pointProgram.a.aSize, buffers.pz, 1);
      gl.drawArrays(gl.POINTS, 0, buffers.points);
    }
  }

  function setUniforms(handle) {
    const ratio = canvas.height / Math.max(1, M.height);
    gl.uniformMatrix4fv(handle.u.uViewProj, false, M.viewProj);
    gl.uniform1f(handle.u.uT, currentColumn() ? M.cursor.t : -1.2);
    gl.uniform1f(handle.u.uScale, (M.height * ratio) / (2 * Math.tan(FOV / 2)));
    gl.uniform1f(handle.u.uDim, 0.32);
  }

  function render() {
    resize();
    const cam = M.camera;
    M.eye = orbitEye(cam.target, cam.yaw, cam.pitch, cam.distance);
    const view = lookAt(M.eye, cam.target, [0, 1, 0]);
    const proj = perspective(FOV, M.width / M.height, 0.1, 400);
    M.viewProj = multiply(proj, view);
    if (M.staticDirty) buildStatic();
    buildDynamic();

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    // Light adds up, like the glow it is meant to be: no order to sort, nothing hides anything.
    gl.blendFunc(gl.ONE, gl.ONE);
    draw(staticBuffers);
    draw(dynamicBuffers);
    renderLabels();
    renderHover();
  }

  // -------------------------------------------------------------------------------------------
  // Labels: the parts of the model above it, the lens under each plate, and the two tokens at the ends
  // -------------------------------------------------------------------------------------------

  function label(index) {
    let entry = M.labelPool[index];
    if (!entry) {
      entry = document.createElement('div');
      el.labels.append(entry);
      M.labelPool[index] = entry;
    }
    return entry;
  }

  function pct(prob) {
    return (prob * 100).toFixed(prob >= 0.1 ? 0 : 1) + '%';
  }

  /// A token short enough for a label.
  function shortToken(token, most) {
    const text = app.displayToken(token) || ' ';
    return text.length > most ? text.slice(0, most - 1) + '…' : text;
  }

  /// Fill a label from parts: [tag, text, className] triples, only touching the DOM when they change.
  function fill(entry, className, parts, tint) {
    const key = className + '|' + JSON.stringify(parts) + '|' + tint;
    if (entry.dataset.key !== key) {
      entry.dataset.key = key;
      entry.className = className;
      entry.textContent = '';
      for (const part of parts) {
        const node = document.createElement(part[0]);
        if (part[1]) node.textContent = part[1];
        if (part[2]) node.className = part[2];
        entry.append(node);
      }
      entry.style.setProperty('--tint', tint);
    }
    entry.hidden = false;
  }

  function place(entry, point, transform) {
    entry.style.transform = 'translate(' + point[0].toFixed(1) + 'px,' + point[1].toFixed(1) + 'px) ' + (transform || '');
  }

  function onScreen(point) {
    return point && point[0] > -40 && point[0] < M.width + 40 && point[1] > -20 && point[1] < M.height + 20;
  }

  function renderLabels() {
    const mode = el.mode ? el.mode.value : 'lens';
    const column = currentColumn();
    const lay = M.lay;
    let used = 0;
    const t = M.cursor.t;

    // The parts of the model, above it.
    const middle = Math.floor((lay.visits - 1) / 2);
    const parts = [
      [-1, 'Embedding', '', TONE.teal],
      [middle, looped() ? 'Layer visits' : 'Layers', '× ' + lay.visits, css(plateColour(middle))],
      [lay.visits, 'Output head', '', TONE.gold],
    ];
    for (const part of parts) {
      const point = project(M.viewProj, [lay.x(part[0]), HALF_H + 0.38, 0], M.width, M.height);
      if (!onScreen(point)) continue;
      const entry = label(used);
      used += 1;
      const pieces = [['i'], ['span', part[1]]];
      if (part[2]) pieces.push(['b', part[2]]);
      fill(entry, 'm3-label part', pieces, part[3]);
      place(entry, point, 'translate(-50%, -100%)');
    }

    // The two tokens at the ends: what came in, and what the model went on with.
    if (column) {
      const input = project(M.viewProj, [lay.input, 0, 0], M.width, M.height);
      if (onScreen(input)) {
        const entry = label(used);
        used += 1;
        fill(entry, 'm3-label word', [['strong', shortToken(column.token, 14)], ['span', column.phase === 'generated' ? 'Generated token' : 'Prompt token']], TONE.teal);
        place(entry, [input[0] - 18, input[1]], 'translate(-100%, -50%)');
      }
      const output = project(M.viewProj, [lay.output, 0, 0], M.width, M.height);
      const reached = t >= lay.visits - 0.02;
      const next = chosenToken(column);
      if (onScreen(output)) {
        const entry = label(used);
        used += 1;
        fill(
          entry,
          'm3-label word' + (reached ? '' : ' waiting'),
          [['strong', reached && next ? shortToken(next, 14) : '…'], ['span', S.columns[column.position + 1] && S.columns[column.position + 1].phase === 'prompt' ? 'Next in the prompt' : 'Next token']],
          TONE.gold
        );
        place(entry, [output[0] + 18, output[1]], 'translate(0, -50%)');
      }
    }

    // The lens under each plate, thinned when the plates crowd together on screen.
    if (mode !== 'none' && column && column.visits) {
      const a = project(M.viewProj, [lay.x(0), -HALF_H, 0], M.width, M.height);
      const b = project(M.viewProj, [lay.x(Math.min(lay.visits - 1, 1)), -HALF_H, 0], M.width, M.height);
      const spacing = a && b && lay.visits > 1 ? Math.hypot(a[0] - b[0], a[1] - b[1]) : 80;
      const every = Math.max(1, Math.ceil(32 / Math.max(1, spacing)));
      const current = Math.max(-1, Math.min(lay.visits - 1, Math.round(t)));
      for (let visit = 0; visit < lay.visits; visit += 1) {
        const hovered = M.hover && M.hover.visit === visit;
        const keep = visit === current || hovered || visit === lay.visits - 1 || visit % every === 0;
        if (!keep) continue;
        const trace = column.visits[visit];
        if (!trace) continue;
        const point = project(M.viewProj, [lay.x(visit), -HALF_H - 0.14, HALF_W], M.width, M.height);
        if (!onScreen(point)) continue;
        const entry = label(used);
        used += 1;
        let text;
        if (mode === 'lens' && trace.lens && trace.lens.length) {
          text = shortToken(trace.lens[0].token, 10) + ' ' + pct(trace.lens[0].prob);
        } else {
          text = '|x| ' + app.fmt(trace.resid_norm);
        }
        fill(
          entry,
          'm3-label lens' + (visit > t + 0.01 ? ' ahead' : '') + (visit === current ? ' now' : '') + (hovered ? ' hovered' : ''),
          [['b', shortName(visit)], ['span', text]],
          css(plateColour(visit))
        );
        place(entry, point, 'rotate(55deg)');
      }
    }
    for (let index = used; index < M.labelPool.length; index += 1) M.labelPool[index].hidden = true;
  }

  // -------------------------------------------------------------------------------------------
  // The hover card, tied to what it describes by a line
  // -------------------------------------------------------------------------------------------

  function hoverPoint(hover) {
    const lay = M.lay;
    const x = lay.x(hover.visit);
    if (hover.kind === 'expert') {
      const centre = lay.grid.centre(hover.expert);
      return [x, centre[1], centre[0]];
    }
    if (hover.kind === 'attn') return [x, (SPLIT + HALF_H) / 2, hover.z];
    if (hover.kind === 'mlp') return [x, (SPLIT - HALF_H) / 2, hover.z];
    return [x, hover.y, hover.z];
  }

  function lensLine(trace) {
    if (!trace || !trace.lens || !trace.lens.length) return null;
    return 'The lens here: ' + trace.lens.slice(0, 3).map(function (candidate) {
      return app.displayToken(candidate.token) + ' ' + pct(candidate.prob);
    }).join(', ');
  }

  function hoverText(hover) {
    const column = currentColumn();
    const trace = column && column.visits ? column.visits[hover.visit] : null;
    const max = S.max || { resid: 1, attn: 1, mlp: 1 };
    const out = { tone: TONE.teal, meta: '', side: '', title: '', lines: [], fact: '' };
    const tokenText = column ? app.displayToken(column.token) : '';
    out.side = column ? 'token ' + column.position + ' ' + tokenText : '';
    if (hover.visit === -1) {
      out.meta = 'Embedding';
      out.title = tokenText || 'no token yet';
      out.lines.push('The token’s first vector, read from the embedding table. Every layer after it adds to it.');
      if (column && column.visits && column.visits[0]) out.lines.push('Its size entering layer ' + (info(0) ? info(0).layer : 0) + ': ' + app.fmt(column.visits[0].resid_norm));
      return out;
    }
    if (hover.visit === M.lay.visits) {
      out.meta = 'Output head';
      out.tone = TONE.gold;
      out.title = 'What comes next';
      if (column && column.next) {
        for (const candidate of column.next.slice(0, 5)) out.lines.push(app.displayToken(candidate.token) + '  ' + pct(candidate.prob));
      }
      out.fact = 'The more sure the model is, the more of this plate is lit.';
      return out;
    }
    out.meta = visitName(hover.visit);
    out.tone = css(plateColour(hover.visit));
    if (!trace) {
      out.title = 'not reached yet';
      return out;
    }
    if (hover.kind === 'expert') {
      const entry = info(hover.visit);
      const key = (entry ? entry.layer : 0) + ':' + hover.expert;
      const hits = trace.experts || [];
      const rank = hits.findIndex(function (hit) {
        return hit.expert === hover.expert;
      });
      out.tone = rank === 0 ? TONE.gold : TONE.violet;
      out.title = 'Expert ' + hover.expert;
      out.lines.push(
        rank >= 0
          ? 'Routed for this token with weight ' + app.fmt(hits[rank].weight) + ', ' + ordinal(rank + 1) + ' of ' + hits.length + '.'
          : 'Not routed for this token.'
      );
      out.lines.push('Used by ' + (S.expertCounts.get(key) || 0) + ' token visits of this request.');
      if (S.ablated.has(key)) out.lines.push('Switched off by an intervention.');
      out.fact = 'Switch it off from the experts panel, then Generate again.';
      return out;
    }
    if (hover.kind === 'attn') {
      out.tone = TONE.sky;
      out.title = 'Attention wrote ' + app.fmt(trace.attn_norm);
      out.lines.push('Information moved in from other tokens. ' +
        pct(norm(trace.attn_norm, max.attn)) + ' of the most any attention wrote in this request: the more, the more dots are lit.');
    } else {
      out.tone = TONE.violet;
      out.title = (M.lay.grid ? 'The experts wrote ' : 'The MLP wrote ') + app.fmt(trace.mlp_norm);
      out.lines.push('Knowledge recalled for this token. ' +
        pct(norm(trace.mlp_norm, max.mlp)) + ' of the most any MLP wrote in this request: the more, the more dots are lit.');
    }
    const lens = lensLine(trace);
    if (lens) out.lines.push(lens);
    if (trace.intervened) out.lines.push('An intervention changed this visit.');
    out.fact = 'Click to pin · double-click to fly here';
    return out;
  }

  function ordinal(n) {
    const tail = n % 10 === 1 && n % 100 !== 11 ? 'st' : n % 10 === 2 && n % 100 !== 12 ? 'nd' : n % 10 === 3 && n % 100 !== 13 ? 'rd' : 'th';
    return n + tail;
  }

  let hoverKey = '';

  function renderHover() {
    const hover = M.hover;
    if (!hover || M.drag) {
      el.hover.hidden = true;
      hoverKey = '';
      return;
    }
    const point = project(M.viewProj, hoverPoint(hover), M.width, M.height);
    if (!point) {
      el.hover.hidden = true;
      return;
    }
    const text = hoverText(hover);
    const key = JSON.stringify(text);
    let card = el.hover.querySelector('.m3-card');
    if (key !== hoverKey || !card) {
      const fresh = hoverKey === '';
      hoverKey = key;
      el.hover.textContent = '';
      el.hover.classList.toggle('instant', !fresh);
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('class', 'tether');
      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      path.setAttribute('pathLength', '1');
      const pin = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      pin.setAttribute('class', 'pin-halo');
      pin.setAttribute('r', '5');
      const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      dot.setAttribute('class', 'pin');
      dot.setAttribute('r', '2');
      svg.append(path, pin, dot);
      card = document.createElement('div');
      card.className = 'm3-card tip-card';
      const meta = document.createElement('div');
      meta.className = 'tip-meta';
      const left = document.createElement('span');
      left.textContent = text.meta;
      const right = document.createElement('span');
      right.textContent = text.side;
      meta.append(left, right);
      const strong = document.createElement('strong');
      strong.textContent = text.title;
      card.append(meta, strong);
      for (const line of text.lines) {
        const p = document.createElement('p');
        p.textContent = line;
        card.append(p);
      }
      if (text.fact) {
        const fact = document.createElement('div');
        fact.className = 'tip-fact';
        fact.textContent = text.fact;
        card.append(fact);
      }
      el.hover.style.setProperty('--tone', text.tone);
      el.hover.append(svg, card);
    }
    el.hover.hidden = false;
    // The card sits off to the side of the point, on whichever side has room, and the line runs to it.
    const width = card.offsetWidth || 270;
    const height = card.offsetHeight || 120;
    const toRight = point[0] + 60 + width < M.width - 8;
    const x = toRight ? point[0] + 56 : Math.max(8, point[0] - 56 - width);
    const y = Math.max(8, Math.min(M.height - height - 8, point[1] - height / 2 - 30));
    card.style.left = x.toFixed(0) + 'px';
    card.style.top = y.toFixed(0) + 'px';
    card.style.setProperty('--fly', (toRight ? -30 : 30) + 'px');
    const endX = toRight ? x : x + width;
    const endY = y + Math.min(height / 2, 34);
    const midX = point[0] + (endX - point[0]) * 0.45;
    const svg = el.hover.querySelector('svg');
    svg.querySelector('path').setAttribute(
      'd',
      'M' + point[0].toFixed(1) + ' ' + point[1].toFixed(1) + ' L' + midX.toFixed(1) + ' ' + endY.toFixed(1) + ' L' + endX.toFixed(1) + ' ' + endY.toFixed(1)
    );
    for (const circle of svg.querySelectorAll('circle')) {
      circle.setAttribute('cx', point[0].toFixed(1));
      circle.setAttribute('cy', point[1].toFixed(1));
    }
  }

  // -------------------------------------------------------------------------------------------
  // The token inspector beside the stage
  // -------------------------------------------------------------------------------------------

  /// One row of a probability list: the token, a bar, the number.
  function chance(list, token, prob, kind) {
    const row = document.createElement('div');
    row.className = 'chance' + (kind ? ' ' + kind : '');
    const name = document.createElement('span');
    name.className = 'chance-token';
    name.textContent = app.displayToken(token) || ' ';
    const bar = document.createElement('span');
    bar.className = 'prob-bar';
    const inner = document.createElement('span');
    inner.style.width = Math.max(1.5, prob * 100).toFixed(1) + '%';
    bar.append(inner);
    const value = document.createElement('span');
    value.className = 'chance-value';
    value.textContent = (prob * 100).toFixed(1) + '%';
    row.append(name, bar, value);
    list.append(row);
  }

  function renderInspector() {
    if (!el.inspector) return;
    const column = currentColumn();
    const lay = M.lay;
    const t = Math.round(M.cursor.t);
    const arrived = column && column.visits ? column.visits.length : 0;
    const key = [
      column ? column.position : '-', t, lay.visits, arrived, column && column.next ? column.next.length : 0,
      S.selected ? S.selected.position + ':' + S.selected.visit : '', S.columns.length, M.width,
    ].join('|');
    if (key === M.inspectorKey) return;
    M.inspectorKey = key;
    if (!column) {
      el.insToken.textContent = '…';
      el.insId.textContent = '';
      el.insPhase.textContent = '';
      el.insLensTitle.textContent = 'The lens';
      el.insLens.textContent = '';
      el.insNext.textContent = '';
      el.insAt.textContent = '';
      el.insWaveNote.textContent = 'press Generate';
      drawWave(null);
      return;
    }
    el.insToken.textContent = app.displayToken(column.token) || ' ';
    el.insId.textContent = column.token ? 'ID ' + column.token.id : '';
    el.insPhase.textContent = column.phase === 'generated' ? 'Generated' : 'Prompt';
    el.insWaveNote.textContent = lay.visits + (looped() ? ' visits' : ' layers');
    const visit = Math.max(0, Math.min(lay.visits - 1, t));
    el.insAt.textContent = t < 0 ? 'embedding' : t >= lay.visits ? 'output head' : shortName(visit);
    drawWave(column);

    el.insLens.textContent = '';
    const trace = column.visits ? column.visits[visit] : null;
    if (t < 0) {
      el.insLensTitle.textContent = 'The lens';
      const note = document.createElement('p');
      note.className = 'ins-note';
      note.textContent = 'The token has not reached a layer yet.';
      el.insLens.append(note);
    } else {
      el.insLensTitle.textContent = 'The lens at ' + visitName(visit).toLowerCase();
      if (trace && trace.lens && trace.lens.length) {
        trace.lens.slice(0, 4).forEach(function (candidate) {
          chance(el.insLens, candidate.token, candidate.prob, 'lens');
        });
      } else {
        const note = document.createElement('p');
        note.className = 'ins-note';
        note.textContent = trace ? 'No lens for this visit.' : 'Not computed yet.';
        el.insLens.append(note);
      }
    }

    el.insNext.textContent = '';
    const chosen = app.chosenTokenId(column.position);
    const candidates = column.next || [];
    candidates.slice(0, 4).forEach(function (candidate) {
      chance(el.insNext, candidate.token, candidate.prob, candidate.token && candidate.token.id === chosen ? 'chosen' : '');
    });
    const shown = candidates.slice(0, 4).some(function (candidate) {
      return candidate.token && candidate.token.id === chosen;
    });
    const later = candidates.slice(4).find(function (candidate) {
      return candidate.token && candidate.token.id === chosen;
    });
    if (!shown && later) chance(el.insNext, later.token, later.prob, 'chosen');
    else if (!shown && chosenToken(column)) {
      const note = document.createElement('p');
      note.className = 'ins-note chosen-note';
      note.textContent = 'Then came ' + app.displayToken(chosenToken(column)) + ', not among the model’s top ' + candidates.length + '.';
      el.insNext.append(note);
    }
    el.insNext.classList.toggle('ahead', M.cursor.t < lay.visits - 0.02);
  }

  /// What each layer wrote for this token: attention up, the MLP down, the shown layer marked.
  function drawWave(column) {
    const canvasWave = el.insWave;
    if (!canvasWave) return;
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(1, canvasWave.clientWidth);
    const height = Math.max(1, canvasWave.clientHeight);
    if (canvasWave.width !== Math.round(width * ratio)) canvasWave.width = Math.round(width * ratio);
    if (canvasWave.height !== Math.round(height * ratio)) canvasWave.height = Math.round(height * ratio);
    const ctx = canvasWave.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const mid = Math.round(height / 2);
    ctx.fillStyle = '#2b3545';
    ctx.fillRect(0, mid, width, 1);
    if (!column || !column.visits) return;
    const visits = M.lay.visits;
    // Scaled to this token's own largest, so its shape shows even next to a much louder token.
    const max = { attn: 1e-9, mlp: 1e-9 };
    for (const trace of column.visits) {
      if (!trace) continue;
      max.attn = Math.max(max.attn, trace.attn_norm || 0);
      max.mlp = Math.max(max.mlp, trace.mlp_norm || 0);
    }
    const step = width / visits;
    const barWidth = Math.max(1, step - (step > 4 ? 1.5 : 0.5));
    const t = M.cursor.t;
    const up = ctx.createLinearGradient(0, mid, 0, 0);
    up.addColorStop(0, '#3fb6c9');
    up.addColorStop(1, TONE.teal);
    const down = ctx.createLinearGradient(0, mid, 0, height);
    down.addColorStop(0, '#6c5bd6');
    down.addColorStop(1, TONE.violet);
    for (let visit = 0; visit < visits; visit += 1) {
      const trace = column.visits[visit];
      if (!trace) continue;
      ctx.globalAlpha = visit <= t + 0.01 ? 1 : 0.32;
      const x = visit * step;
      const attn = norm(trace.attn_norm, max.attn) * (mid - 2);
      const mlp = norm(trace.mlp_norm, max.mlp) * (height - mid - 2);
      ctx.fillStyle = up;
      ctx.fillRect(x, mid - attn, barWidth, attn);
      ctx.fillStyle = down;
      ctx.fillRect(x, mid + 1, barWidth, mlp);
    }
    ctx.globalAlpha = 1;
    const selected = S.selected;
    if (selected && selected.position === column.position && selected.visit < visits) {
      ctx.fillStyle = TONE.gold;
      ctx.fillRect(selected.visit * step, height - 2, barWidth, 2);
    }
    if (t >= 0 && t < visits) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(Math.round(Math.round(t) * step + barWidth / 2), 0, 1, height);
    }
  }

  if (el.insWave) {
    el.insWave.addEventListener('click', function (event) {
      const column = currentColumn();
      if (!column) return;
      const box = el.insWave.getBoundingClientRect();
      const visit = Math.floor(((event.clientX - box.left) / box.width) * M.lay.visits);
      M.playing = false;
      M.following = false;
      setCursor(column.position, Math.max(0, Math.min(M.lay.visits - 1, visit)));
      pin(visit);
    });
  }

  // -------------------------------------------------------------------------------------------
  // The loop: one frame whenever something moves, none while nothing does
  // -------------------------------------------------------------------------------------------

  function wake() {
    if (!M.raf && M.visible) M.raf = window.requestAnimationFrame(frame);
  }

  function ease(current, goal, rate) {
    return current + (goal - current) * rate;
  }

  function frame(now) {
    M.raf = 0;
    const dt = M.last ? Math.min(0.1, (now - M.last) / 1000) : 0.016;
    M.last = now;
    let moving = false;
    if (relayout()) fitCamera(false);
    // Camera.
    const cam = M.camera;
    const goal = M.goal;
    if (M.follow) goal.target = [M.lay.at(M.cursor.t), 0, 0];
    const rate = reducedMotion ? 1 : 1 - Math.pow(0.0005, dt);
    cam.yaw = ease(cam.yaw, goal.yaw, rate);
    cam.pitch = ease(cam.pitch, goal.pitch, rate);
    cam.distance = ease(cam.distance, goal.distance, rate);
    cam.target = [ease(cam.target[0], goal.target[0], rate), ease(cam.target[1], goal.target[1], rate), ease(cam.target[2], goal.target[2], rate)];
    if (
      Math.abs(cam.yaw - goal.yaw) > 1e-4 ||
      Math.abs(cam.pitch - goal.pitch) > 1e-4 ||
      Math.abs(cam.distance - goal.distance) > 1e-3 ||
      Math.abs(cam.target[0] - goal.target[0]) > 1e-3
    ) {
      moving = true;
    }
    // Playback, and the token's glow breathing while it is shown.
    if (M.playing) {
      moving = true;
      advance(dt);
    }
    render();
    renderPlayer();
    renderInspector();
    if (moving) wake();
  }

  /// Plates a second: every token takes about the same time, however deep the model.
  function rate() {
    return Math.max(3.2, M.lay.visits / 2.4) * M.speed;
  }

  function advance(dt) {
    const visits = M.lay.visits;
    const column = currentColumn();
    const available = column && column.visits ? column.visits.length : 0;
    if (M.cursor.t < visits) {
      // A token still being computed cannot go past the visits that have arrived.
      const ceiling = available >= visits ? visits : available - 0.5;
      M.cursor.t = Math.min(Math.max(M.cursor.t, Math.min(ceiling, M.cursor.t + dt * rate())), visits);
      M.hold = 0;
      return;
    }
    M.hold += dt;
    if (M.hold < 0.7 / M.speed) return;
    const last = lastPosition();
    if (last === null) return stopPlaying();
    let next = null;
    if (M.following) next = last > M.cursor.position ? last : null;
    else next = M.cursor.position < last ? nextPosition(M.cursor.position) : null;
    if (next === null) {
      if (!M.following) stopPlaying();
      return;
    }
    M.cursor.position = next;
    M.cursor.t = -1;
    M.hold = 0;
    M.staticDirty = true;
  }

  function nextPosition(position) {
    for (let index = position + 1; index < S.columns.length; index += 1) if (S.columns[index]) return index;
    return null;
  }

  function previousPosition(position) {
    for (let index = position - 1; index >= 0; index -= 1) if (S.columns[index]) return index;
    return null;
  }

  function stopPlaying() {
    M.playing = false;
    renderPlayer();
    schedulePin(0);
  }

  // -------------------------------------------------------------------------------------------
  // Camera
  // -------------------------------------------------------------------------------------------

  /// Back to a view of the whole model, token to token: find the distance and the point to look at that fit
  /// the two end tokens, the plates and their labels into the stage, by trying and correcting.
  function fitCamera(animate) {
    const lay = M.lay;
    const width = M.width || 800;
    const height = M.height || 500;
    // The token chips at the ends are drawn beside their points: leave them room in pixels.
    const chip = 130;
    const points = [[lay.input, 0, 0], [lay.output, 0, 0]];
    for (const index of [-1, lay.visits]) {
      for (const y of [-HALF_H, HALF_H + 0.75]) {
        for (const z of [-HALF_W, HALF_W]) points.push([lay.x(index), y, z]);
      }
    }
    points.push([lay.x(0), -HALF_H - 0.9, HALF_W], [lay.x(lay.visits - 1), -HALF_H - 0.9, HALF_W]);
    const target = [(lay.input + lay.output) / 2, 0, 0];
    let distance = 30;
    for (let attempt = 0; attempt < 60; attempt += 1) {
      const eye = orbitEye(target, YAW, PITCH, distance);
      const matrix = multiply(perspective(FOV, width / height, 0.1, 400), lookAt(eye, target, [0, 1, 0]));
      let x0 = Infinity;
      let x1 = -Infinity;
      let y0 = Infinity;
      let y1 = -Infinity;
      points.forEach(function (point, index) {
        const screen = project(matrix, point, width, height);
        if (!screen) {
          x0 = -1e6;
          return;
        }
        x0 = Math.min(x0, screen[0] - (index === 0 ? chip : 0));
        x1 = Math.max(x1, screen[0] + (index === 1 ? chip : 0));
        y0 = Math.min(y0, screen[1]);
        y1 = Math.max(y1, screen[1]);
      });
      const scale = Math.max((x1 - x0) / (width * 0.96), (y1 - y0) / (height * 0.86));
      const units = (distance * 2 * Math.tan(FOV / 2)) / height;
      target[0] += (((x0 + x1) / 2 - width / 2) * units) / Math.cos(YAW);
      target[1] -= ((y0 + y1) / 2 - height * 0.47) * units;
      distance = Math.max(4, Math.min(200, distance * Math.pow(scale, 0.8)));
    }
    M.goal = { yaw: YAW, pitch: PITCH, distance: distance, target: target };
    M.fit = { yaw: YAW, pitch: PITCH, distance: distance, target: target.slice() };
    M.follow = false;
    if (!animate) {
      M.camera = { yaw: M.goal.yaw, pitch: M.goal.pitch, distance: M.goal.distance, target: M.goal.target.slice() };
    }
    wake();
  }

  function flyTo(visit) {
    M.goal.target = [M.lay.x(visit), 0, 0];
    M.goal.distance = Math.min(M.goal.distance, 10);
    M.follow = false;
    wake();
  }

  function zoom(factor) {
    const lay = M.lay;
    const far = Math.max(16, (lay.output - lay.input) * 2.6);
    M.goal.distance = Math.max(3, Math.min(far, M.goal.distance * factor));
    wake();
  }

  // -------------------------------------------------------------------------------------------
  // Pointer and keys
  // -------------------------------------------------------------------------------------------

  function pick(event) {
    if (!M.viewProj) return null;
    const box = canvas.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    const ray = rayThrough(M.eye, M.camera.target, px, py, M.width, M.height);
    const hit = pickPlate(ray, M.lay);
    if (!hit) return null;
    const lay = M.lay;
    const out = { visit: hit.index, y: hit.y, z: hit.z, kind: 'plate' };
    if (hit.index < 0 || hit.index >= lay.visits) return out;
    if (hit.y > SPLIT) out.kind = 'attn';
    else if (lay.grid) {
      const expert = lay.grid.at(hit.z, hit.y);
      out.kind = 'mlp';
      if (expert !== null) {
        out.kind = 'expert';
        out.expert = expert;
      }
    } else out.kind = 'mlp';
    return out;
  }

  function sameHover(a, b) {
    if (!a || !b) return a === b;
    return a.visit === b.visit && a.kind === b.kind && a.expert === b.expert && (a.kind !== 'plate' || (Math.abs(a.y - b.y) < 0.3 && Math.abs(a.z - b.z) < 0.3));
  }

  canvas.addEventListener('pointerdown', function (event) {
    if (event.button !== 0 && event.button !== 2) return;
    M.drag = { x: event.clientX, y: event.clientY, moved: false, pan: event.button === 2 || event.shiftKey };
    try {
      canvas.setPointerCapture(event.pointerId);
    } catch (error) {
      // A pointer the browser does not know (a synthetic event): dragging still works inside the canvas.
    }
  });

  canvas.addEventListener('pointermove', function (event) {
    if (M.drag) {
      const dx = event.clientX - M.drag.x;
      const dy = event.clientY - M.drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) M.drag.moved = true;
      M.drag.x = event.clientX;
      M.drag.y = event.clientY;
      if (M.drag.moved) {
        if (M.drag.pan) {
          // Along the model.
          const lay = M.lay;
          const units = (M.camera.distance * 2 * Math.tan(FOV / 2)) / M.height;
          const x = M.goal.target[0] - (dx / Math.max(0.3, Math.cos(M.camera.yaw))) * units;
          M.goal.target = [Math.max(lay.input, Math.min(lay.output, x)), M.goal.target[1], 0];
          M.camera.target = M.goal.target.slice();
          M.follow = false;
        } else {
          M.goal.yaw -= dx * 0.008;
          M.goal.pitch = Math.max(-0.6, Math.min(1.2, M.goal.pitch + dy * 0.006));
          M.camera.yaw = M.goal.yaw;
          M.camera.pitch = M.goal.pitch;
        }
        M.hover = null;
        wake();
      }
      return;
    }
    const hover = pick(event);
    if (!sameHover(hover, M.hover)) {
      M.hover = hover;
      canvas.style.cursor = hover ? 'pointer' : 'grab';
      wake();
    }
  });

  canvas.addEventListener('pointerup', function (event) {
    const drag = M.drag;
    M.drag = null;
    if (drag && !drag.moved && event.button === 0) {
      const hit = pick(event);
      if (hit && hit.visit >= 0 && hit.visit < M.lay.visits) {
        M.playing = false;
        M.cursor.t = hit.visit;
        pin(hit.visit);
      }
    }
    wake();
  });

  canvas.addEventListener('pointerleave', function () {
    if (M.drag) return;
    M.hover = null;
    wake();
  });

  canvas.addEventListener('contextmenu', function (event) {
    event.preventDefault();
  });

  canvas.addEventListener('dblclick', function (event) {
    const hit = pick(event);
    if (hit) flyTo(hit.visit);
  });

  canvas.addEventListener(
    'wheel',
    function (event) {
      event.preventDefault();
      zoom(Math.exp(event.deltaY * 0.0012));
    },
    { passive: false }
  );

  canvas.addEventListener('keydown', function (event) {
    let handled = true;
    if (event.key === 'ArrowRight') step(0, 1);
    else if (event.key === 'ArrowLeft') step(0, -1);
    else if (event.key === 'ArrowDown') step(1, 0);
    else if (event.key === 'ArrowUp') step(-1, 0);
    else if (event.key === ' ') togglePlay();
    else if (event.key === 'r' || event.key === 'R') fitCamera(true);
    else if (event.key === 'f' || event.key === 'F') {
      M.follow = !M.follow;
      if (M.follow) M.goal.distance = Math.min(M.goal.distance, 10);
    } else if (event.key === '+' || event.key === '=') zoom(0.8);
    else if (event.key === '-' || event.key === '_') zoom(1.25);
    else if (event.key === 'Home') {
      const first = nextPosition(-1);
      if (first !== null) setCursor(first, -1);
    } else handled = false;
    if (handled) {
      event.preventDefault();
      wake();
    }
  });

  /// Move by tokens and plates from where the cursor is.
  function step(tokens, plates) {
    M.playing = false;
    M.following = false;
    if (tokens) {
      const target = tokens > 0 ? nextPosition(M.cursor.position) : previousPosition(M.cursor.position);
      if (target !== null) setCursor(target, Math.round(M.cursor.t));
    }
    if (plates) setCursor(M.cursor.position, Math.round(M.cursor.t) + plates);
    schedulePin(260);
  }

  function setCursor(position, t) {
    const changed = position !== M.cursor.position;
    M.cursor.position = position;
    relayout();
    M.cursor.t = Math.max(-1, Math.min(M.lay.visits, t));
    if (changed) M.staticDirty = true;
    wake();
  }

  /// Pin the cell under the token, so the other panels follow it.
  function pin(visit) {
    const column = currentColumn();
    if (!column) return;
    const clamped = Math.max(0, Math.min(M.lay.visits - 1, visit));
    const selected = S.selected;
    if (selected && selected.position === column.position && selected.visit === clamped) return;
    M.selfSelect = true;
    app.selectCell(column.position, clamped);
  }

  function schedulePin(delay) {
    window.clearTimeout(M.pinTimer);
    M.pinTimer = window.setTimeout(function () {
      if (!M.playing) pin(Math.round(M.cursor.t));
    }, delay);
  }

  // -------------------------------------------------------------------------------------------
  // The player under the stage
  // -------------------------------------------------------------------------------------------

  function togglePlay() {
    if (M.playing) {
      stopPlaying();
      return;
    }
    if (lastPosition() === null) return;
    // From the end of the last token, start again at the first.
    if (M.cursor.t >= M.lay.visits && nextPosition(M.cursor.position) === null) {
      setCursor(nextPosition(-1), -1);
    } else if (M.cursor.t >= M.lay.visits) {
      setCursor(nextPosition(M.cursor.position), -1);
    }
    M.playing = true;
    M.following = false;
    M.hold = 0;
    wake();
  }

  /// The scrubber walks every token and every plate: (visits + 2) steps a token, embedding to output head.
  function scrubSteps() {
    return M.lay.visits + 2;
  }

  function scrubValue() {
    const list = columns();
    const index = list.findIndex(function (column) {
      return column.position === M.cursor.position;
    });
    return Math.max(0, index) * scrubSteps() + Math.round(M.cursor.t + 1);
  }

  let playerKey = '';
  let ticksKey = '';

  function renderPlayer() {
    const list = columns();
    const steps = scrubSteps();
    const max = Math.max(0, list.length * steps - 1);
    if (Number(el.scrub.max) !== max) el.scrub.max = String(max);
    if (document.activeElement !== el.scrub) el.scrub.value = String(scrubValue());
    const fillPct = max ? (scrubValue() / max) * 100 : 0;
    el.scrub.style.setProperty('--fill', fillPct.toFixed(2) + '%');
    el.play.setAttribute('aria-label', M.playing ? 'Pause' : 'Play');
    el.play.title = M.playing ? 'Pause (space)' : 'Play (space)';
    el.play.classList.toggle('on', M.playing);
    renderTicks(list.length, steps, max);
    const column = currentColumn();
    const lay = M.lay;
    let now = 'nothing yet: press Generate';
    if (column) {
      const t = Math.round(M.cursor.t);
      now = t < 0 ? 'Embedding' : t >= lay.visits ? 'Output head' : visitName(t);
    }
    const index = column ? list.indexOf(column) : -1;
    const key = now + '|' + list.length + '|' + M.cursor.position + '|' + (S.selected ? S.selected.position + ':' + S.selected.visit : '');
    if (key === playerKey) return;
    playerKey = key;
    el.now.textContent = now;
    if (el.count) el.count.textContent = list.length ? index + 1 + ' / ' + list.length + ' tokens' : '';
    if (el.title) {
      el.title.textContent = list.length
        ? 'left to right: the token, its embedding, ' + lay.visits + (looped() ? ' layer visits' : ' layers') + ', the output head, the next token'
        : '';
    }
    renderChips(list);
  }

  /// A dot on the timeline where each token starts.
  function renderTicks(count, steps, max) {
    if (!el.ticks) return;
    const key = count + ':' + steps;
    if (key === ticksKey) return;
    ticksKey = key;
    el.ticks.textContent = '';
    if (!max) return;
    for (let index = 1; index < count; index += 1) {
      const tick = document.createElement('i');
      tick.style.left = ((index * steps) / max) * 100 + '%';
      el.ticks.append(tick);
    }
  }

  function renderChips(list) {
    const key = list.length + ':' + (list.length ? list[list.length - 1].position : '') + ':' + M.cursor.position;
    if (key === M.chipsKey) return;
    M.chipsKey = key;
    el.tokens.textContent = '';
    for (const column of list) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'chip' + (column.phase === 'generated' ? ' made' : '') + (column.position === M.cursor.position ? ' on' : '');
      chip.textContent = app.displayToken(column.token) || ' ';
      chip.title = 'token ' + column.position + (column.phase === 'generated' ? ', generated' : ', prompt');
      chip.addEventListener('click', function () {
        M.following = false;
        if (M.playing) {
          // A journey that is running starts again at this token.
          setCursor(column.position, -1);
          M.hold = 0;
          wake();
          return;
        }
        // Paused stays paused: the same plate of the token chosen, as the arrow keys move.
        setCursor(column.position, Math.round(M.cursor.t));
        schedulePin(0);
      });
      el.tokens.append(chip);
      if (column.position === M.cursor.position && el.tokens.scrollWidth > el.tokens.clientWidth) {
        el.tokens.scrollLeft = Math.max(0, chip.offsetLeft - el.tokens.clientWidth / 2);
      }
    }
  }

  el.play.addEventListener('click', togglePlay);
  el.back.addEventListener('click', function () {
    step(-1, 0);
  });
  el.next.addEventListener('click', function () {
    step(1, 0);
  });
  el.scrub.addEventListener('input', function () {
    const list = columns();
    if (!list.length) return;
    const steps = scrubSteps();
    const value = Number(el.scrub.value);
    const column = list[Math.min(list.length - 1, Math.floor(value / steps))];
    M.playing = false;
    M.following = false;
    setCursor(column.position, (value % steps) - 1);
  });
  el.scrub.addEventListener('change', function () {
    schedulePin(0);
  });
  if (el.speed) {
    el.speed.addEventListener('change', function () {
      M.speed = Number(el.speed.value) || 1;
    });
  }
  if (el.mode) el.mode.addEventListener('change', wake);
  for (const button of el.panel.querySelectorAll('[data-m3]')) {
    button.addEventListener('click', function () {
      const action = button.dataset.m3;
      if (action === 'plus') zoom(0.8);
      if (action === 'minus') zoom(1.25);
      if (action === 'reset') fitCamera(true);
      if (action === 'follow') {
        M.follow = !M.follow;
        button.setAttribute('aria-pressed', M.follow ? 'true' : 'false');
        if (M.follow) M.goal.distance = Math.min(M.goal.distance, 10);
        wake();
      }
    });
  }

  // -------------------------------------------------------------------------------------------
  // Following app.js
  // -------------------------------------------------------------------------------------------

  function update(kind) {
    if (kind === 'reset') {
      M.following = true;
      M.playing = true;
      M.cursor = { position: 0, t: -1 };
      M.hold = 0;
      M.hover = null;
      M.staticDirty = true;
      M.chipsKey = '';
      M.inspectorKey = '';
      playerKey = '';
    }
    if (kind === 'token') {
      // The engine's counts and the newest token changed. The first token of a run starts the journey.
      M.staticDirty = true;
      M.inspectorKey = '';
      if (M.following && !currentColumn()) {
        const first = nextPosition(-1);
        if (first !== null) M.cursor = { position: first, t: -1 };
      }
    }
    if (kind === 'done') {
      M.following = false;
      M.staticDirty = true;
      M.inspectorKey = '';
    }
    if (kind === 'select') {
      if (M.selfSelect) {
        M.selfSelect = false;
      } else if (M.playing && S.selected && S.selected.position >= M.cursor.position) {
        // The end of a run pins its last token: let the journey finish rather than jump to it.
      } else if (S.selected && S.columns[S.selected.position]) {
        M.playing = false;
        M.following = false;
        setCursor(S.selected.position, S.selected.visit);
      }
    }
    if (kind === 'interventions') M.staticDirty = true;
    wake();
  }

  // views.js and circuits.js own the hook app.js calls; stand behind them.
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

  if (window.IntersectionObserver) {
    new window.IntersectionObserver(function (entries) {
      M.visible = entries.some(function (entry) {
        return entry.isIntersecting;
      });
      if (M.visible) wake();
    }).observe(el.stage);
  }
  if (window.ResizeObserver) {
    new window.ResizeObserver(function () {
      M.inspectorKey = '';
      wake();
    }).observe(canvas);
  } else {
    window.addEventListener('resize', wake);
  }

  /// Where a point of plate `visit` is in the canvas, in pixels: for tests and recordings that point at it.
  window.tensorlens3d.screenPoint = function (visit, y, z) {
    if (!M.viewProj) return null;
    return project(M.viewProj, [M.lay.x(visit), y || 0, z || 0], M.width, M.height);
  };

  canvas.style.cursor = 'grab';
  resize();
  relayout();
  fitCamera(false);
  // The model's shape arrives with app.js's first /lens/info: lay out again then.
  app.apiJson('/lens/info').then(
    function () {
      window.setTimeout(function () {
        if (relayout()) fitCamera(false);
        wake();
      }, 50);
    },
    function () {}
  );
  wake();
})();
