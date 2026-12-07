// tensorlens CUDA kernels for the Inkling 2 Mini forward pass.
//
// One kernel per mechanism, written to be read: each mirrors a function of the CPU reference
// (crates/tl-engine/src/inkling/*.rs, ops.rs, quant.rs) and is checked against it. All activations are
// f32, row major. This file is compiled at start-up by NVRTC with fused multiply-add contraction off, so
// the discontinuous activation quantisers round exactly as the reference does.
//
// Launch shapes are fixed by the host (cuda/model.rs): the comment on each kernel says what one block
// and one thread stand for. Block reductions assume a power-of-two block size of at most 256.

#define TL_KERNEL extern "C" __global__
#define TL_BLOCK 256
// No headers are included, so infinity is spelled by its bit pattern.
#define TL_INFINITY __int_as_float(0x7f800000)

// The eight e2m1 magnitudes, then the same with the sign bit set.
__device__ const float TL_E2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ inline float tl_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Sum `buffer[0..blockDim.x)` into `buffer[0]`. Call with every thread having written its cell.
#define TL_REDUCE_SUM(buffer)                                                                     \
  __syncthreads();                                                                                \
  for (int stride_ = blockDim.x >> 1; stride_ > 0; stride_ >>= 1) {                               \
    if (threadIdx.x < stride_) buffer[threadIdx.x] += buffer[threadIdx.x + stride_];              \
    __syncthreads();                                                                              \
  }

#define TL_REDUCE_MAX(buffer)                                                                     \
  __syncthreads();                                                                                \
  for (int stride_ = blockDim.x >> 1; stride_ > 0; stride_ >>= 1) {                               \
    if (threadIdx.x < stride_)                                                                    \
      buffer[threadIdx.x] = fmaxf(buffer[threadIdx.x], buffer[threadIdx.x + stride_]);            \
    __syncthreads();                                                                              \
  }

// ---------------------------------------------------------------------------------------------------
// Dense primitives
// ---------------------------------------------------------------------------------------------------

// Sum a value over the 32 lanes of a warp; every lane gets the total.
__device__ inline float tl_warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  return value;
}

#define TL_MATMUL_ROWS 8

// out = x * w^T. x is [rows, inner], w is [outdim, inner].
// One warp per (output, group of 8 rows): its 32 lanes share the dot products, so one row costs
// inner / 32 steps, and a weight row is read once for 8 input rows.
// Grid (outdim / warps per block, rows / 8).
TL_KERNEL void tl_matmul_nt(float* out, const float* x, const float* w, int rows, int inner,
                            int outdim) {
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int first = blockIdx.y * TL_MATMUL_ROWS;
  if (o >= outdim || first >= rows) return;
  int count = rows - first < TL_MATMUL_ROWS ? rows - first : TL_MATMUL_ROWS;
  const float* b = w + (size_t)o * inner;
  const float* a = x + (size_t)first * inner;
  if (count == 1) {
    // A single row (every generated token): one accumulator, nothing else.
    float sum = 0.0f;
    for (int i = lane; i < inner; i += 32) sum += a[i] * b[i];
    sum = tl_warp_sum(sum);
    if (lane == 0) out[(size_t)first * outdim + o] = sum;
    return;
  }
  float acc[TL_MATMUL_ROWS];
  for (int r = 0; r < TL_MATMUL_ROWS; r++) acc[r] = 0.0f;
  if (count == TL_MATMUL_ROWS) {
    for (int i = lane; i < inner; i += 32) {
      float weight = b[i];
      for (int r = 0; r < TL_MATMUL_ROWS; r++) acc[r] += a[(size_t)r * inner + i] * weight;
    }
  } else {
    for (int i = lane; i < inner; i += 32) {
      float weight = b[i];
      for (int r = 0; r < count; r++) acc[r] += a[(size_t)r * inner + i] * weight;
    }
  }
  for (int r = 0; r < count; r++) {
    float sum = tl_warp_sum(acc[r]);
    if (lane == 0) out[(size_t)(first + r) * outdim + o] = sum;
  }
}

// RMS norm over the last axis with an optional gain. One block per row.
TL_KERNEL void tl_rms_norm(float* out, const float* x, const float* gain, int rows, int dim,
                           float eps) {
  __shared__ float partial[TL_BLOCK];
  int row = blockIdx.x;
  if (row >= rows) return;
  const float* src = x + (size_t)row * dim;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += src[i] * src[i];
  partial[threadIdx.x] = sum;
  TL_REDUCE_SUM(partial)
  float scale = 1.0f / sqrtf(partial[0] / (float)dim + eps);
  float* dst = out + (size_t)row * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    dst[i] = gain ? src[i] * scale * gain[i] : src[i] * scale;
}

// out[row] = L2 norm of x[row]. One block per row.
TL_KERNEL void tl_row_l2(float* out, const float* x, int rows, int dim) {
  __shared__ float partial[TL_BLOCK];
  int row = blockIdx.x;
  if (row >= rows) return;
  const float* src = x + (size_t)row * dim;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += src[i] * src[i];
  partial[threadIdx.x] = sum;
  TL_REDUCE_SUM(partial)
  if (threadIdx.x == 0) out[row] = sqrtf(partial[0]);
}

// Elementwise kernels: one thread per element, grid (n/B, 1).
TL_KERNEL void tl_add(float* out, const float* a, const float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

TL_KERNEL void tl_scale(float* x, int n, float factor) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= factor;
}

// x[row][index] *= factor. One thread per row.
TL_KERNEL void tl_scale_dim(float* x, int rows, int dim, int index, float factor) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) x[(size_t)row * dim + index] *= factor;
}

// x[row] += v. One thread per element of x.
TL_KERNEL void tl_add_vector(float* x, const float* v, int rows, int dim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * dim) x[i] += v[i % dim];
}

TL_KERNEL void tl_sigmoid_in_place(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tl_sigmoid(x[i]);
}

// out = a * sigmoid(gate).
TL_KERNEL void tl_mul_sigmoid(float* out, const float* a, const float* gate, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] * tl_sigmoid(gate[i]);
}

// x = tanh(x / cap) * cap.
TL_KERNEL void tl_soft_cap(float* x, int n, float cap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

// out[row] = src[row][index], for src laid out [rows][count][dim]. One thread per output element.
TL_KERNEL void tl_gather_stream(float* out, const float* src, int rows, int count, int index,
                                int dim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * dim) return;
  int row = i / dim;
  int d = i % dim;
  out[i] = src[((size_t)row * count + index) * dim + d];
}

// out[row] = [a[row], b[row]]. One thread per element of a.
TL_KERNEL void tl_concat2(float* out, const float* a, const float* b, int rows, int dim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * dim) return;
  int row = i / dim;
  int d = i % dim;
  out[(size_t)row * 2 * dim + d] = a[i];
  out[(size_t)row * 2 * dim + dim + d] = b[i];
}

// The `k` largest logits of each row, strongest first, with their softmax probabilities over the whole
// row. Equal logits keep the lower index first; entries of -infinity are never picked. ids and probs
// are [rows][k]; a slot with nothing left to pick gets id -1. One block per row.
TL_KERNEL void tl_top_k(int* ids, float* probs, const float* logits, int rows, int cols, int k) {
  __shared__ float values[TL_BLOCK];
  __shared__ int indices[TL_BLOCK];
  int row = blockIdx.x;
  if (row >= rows) return;
  const float* src = logits + (size_t)row * cols;
  float best = -TL_INFINITY;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) best = fmaxf(best, src[i]);
  values[threadIdx.x] = best;
  TL_REDUCE_MAX(values)
  float top = values[0];
  __syncthreads();
  float sum = 0.0f;
  if (isfinite(top))
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += expf(src[i] - top);
  values[threadIdx.x] = sum;
  TL_REDUCE_SUM(values)
  float mass = values[0];
  __syncthreads();
  // Pick k times: each pick is the best entry that comes after the previous pick in
  // (logit descending, index ascending) order.
  float last_value = TL_INFINITY;
  int last_index = -1;
  for (int pick = 0; pick < k; pick++) {
    float value = -TL_INFINITY;
    int index = -1;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
      float v = src[i];
      bool after = v < last_value || (v == last_value && i > last_index);
      if (after && v > value) {
        value = v;
        index = i;
      }
    }
    values[threadIdx.x] = value;
    indices[threadIdx.x] = index;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        float other = values[threadIdx.x + stride];
        int other_index = indices[threadIdx.x + stride];
        bool better = other_index >= 0 &&
                      (indices[threadIdx.x] < 0 || other > values[threadIdx.x] ||
                       (other == values[threadIdx.x] && other_index < indices[threadIdx.x]));
        if (better) {
          values[threadIdx.x] = other;
          indices[threadIdx.x] = other_index;
        }
      }
      __syncthreads();
    }
    last_value = values[0];
    last_index = indices[0];
    if (threadIdx.x == 0) {
      ids[(size_t)row * k + pick] = last_index;
      probs[(size_t)row * k + pick] =
          last_index >= 0 && mass > 0.0f ? expf(last_value - top) / mass : 0.0f;
    }
    __syncthreads();
    if (last_index < 0) last_value = -TL_INFINITY;
  }
}

// ---------------------------------------------------------------------------------------------------
// Short convolutions (inkling/sconv.rs)
// ---------------------------------------------------------------------------------------------------

// The history is [tail; x]: `keep` rows from the previous call, then this call's rows.
#define TL_HISTORY(i, c) ((i) < keep ? tail[(size_t)(i) * dim + (c)] : x[(size_t)((i)-keep) * dim + (c)])

// One thread per (row, channel); grid (dim/B, rows). `change` is null for a static convolution.
TL_KERNEL void tl_sconv(float* out, const float* x, const float* tail, const float* weight,
                        const float* change, int rows, int dim, int taps, int heads,
                        float divisor) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (c >= dim || t >= rows) return;
  int keep = taps - 1;
  float acc = 0.0f;
  if (!change) {
    for (int j = 0; j < taps; j++) acc += TL_HISTORY(t + j, c) * weight[(size_t)j * dim + c];
  } else {
    int head = c / (dim / heads);
    int stride = heads * taps;
    for (int lag = 0; lag < taps; lag++) {
      int index = t + keep - lag;
      float coefficient =
          weight[(size_t)lag * dim + c] + change[(size_t)t * stride + head * taps + lag];
      acc += TL_HISTORY(index, c) * coefficient;
    }
  }
  out[(size_t)t * dim + c] = (x[(size_t)t * dim + c] + acc) / divisor;
}

// The next tail: the last `keep` rows of [tail; x]. One thread per (row of the tail, channel).
TL_KERNEL void tl_sconv_tail(float* next, const float* x, const float* tail, int rows, int dim,
                             int keep) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y;
  if (c >= dim || j >= keep) return;
  next[(size_t)j * dim + c] = TL_HISTORY(rows + j, c);
}

// ---------------------------------------------------------------------------------------------------
// Attention (inkling/attention.rs)
// ---------------------------------------------------------------------------------------------------

// Scale, clip to an L2 norm of `limit`, and optionally apply the position scale. x is
// [rows][groups][width]. One block per (row, group).
TL_KERNEL void tl_clip_heads(float* out, const float* x, const float* scale, int rows, int groups,
                             int width, float limit, int use_tau, float tau_alpha,
                             float tau_floor, int offset) {
  __shared__ float partial[TL_BLOCK];
  int flat = blockIdx.x;
  if (flat >= rows * groups) return;
  int group = flat % groups;
  int row = flat / groups;
  const float* src = x + (size_t)flat * width;
  float* dst = out + (size_t)flat * width;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float value = scale ? src[i] * scale[group * width + i] : src[i];
    sum += value * value;
  }
  partial[threadIdx.x] = sum;
  TL_REDUCE_SUM(partial)
  float factor = fminf(limit / (sqrtf(partial[0]) + 1e-6f), 1.0f);
  float tau = 1.0f;
  if (use_tau)
    tau = 1.0f + tau_alpha * logf(fmaxf((float)(offset + row + 1) / tau_floor, 1.0f));
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float value = scale ? src[i] * scale[group * width + i] : src[i];
    value *= factor;
    if (use_tau) value *= tau;
    dst[i] = value;
  }
}

// profiles[n][d] = sum_i rel[n][i] * basis[i][d]. One thread per (n, d); grid (extent/B, n).
TL_KERNEL void tl_rel_profiles(float* out, const float* rel, const float* basis, int count,
                               int d_rel, int extent) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int n = blockIdx.y;
  if (d >= extent || n >= count) return;
  float acc = 0.0f;
  for (int i = 0; i < d_rel; i++) acc += rel[(size_t)n * d_rel + i] * basis[(size_t)i * extent + d];
  out[(size_t)n * extent + d] = acc;
}

// One block per (row, head). keys/values are [position][kv head][dim]; `scores` is scratch of
// [rows * heads][keys_len]. The sink is one extra logit whose value vector is zero.
TL_KERNEL void tl_attention(float* out, float* scores, const float* q, const float* profiles,
                            const float* sink, const float* keys, const float* values, int rows,
                            int heads, int kv_heads, int dim, int group, int keys_len, int offset,
                            int window, int extent, float scale) {
  __shared__ float partial[TL_BLOCK];
  int flat = blockIdx.x;
  if (flat >= rows * heads) return;
  int row = flat / heads;
  int head = flat % heads;
  int kv_head = head / group;
  int absolute = offset + row;
  int high = absolute < keys_len - 1 ? absolute : keys_len - 1;
  int low = 0;
  if (window != 0 && absolute - window + 1 > 0) low = absolute - window + 1;
  float* sc = scores + (size_t)flat * keys_len;
  const float* q_row = q + (size_t)flat * dim;
  const float* profile = profiles + (size_t)flat * extent;
  float sink_logit = sink[flat];

  // 1. Logits, and their maximum.
  float best = -TL_INFINITY;
  for (int index = low + threadIdx.x; index <= high; index += blockDim.x) {
    const float* key = keys + ((size_t)index * kv_heads + kv_head) * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; d++) dot += q_row[d] * key[d];
    int distance = absolute - index;
    float bias = distance >= extent ? 0.0f : profile[distance];
    float logit = dot * scale + bias;
    sc[index] = logit;
    best = fmaxf(best, logit);
  }
  partial[threadIdx.x] = best;
  TL_REDUCE_MAX(partial)
  float top = fmaxf(partial[0], sink_logit);
  __syncthreads();
  if (!isfinite(top)) {
    for (int d = threadIdx.x; d < dim; d += blockDim.x) out[(size_t)flat * dim + d] = 0.0f;
    return;
  }

  // 2. Exponentials, and their sum (the sink included).
  float sum = 0.0f;
  for (int index = low + threadIdx.x; index <= high; index += blockDim.x) {
    float e = expf(sc[index] - top);
    sc[index] = e;
    sum += e;
  }
  partial[threadIdx.x] = sum;
  TL_REDUCE_SUM(partial)
  float total = partial[0] + expf(sink_logit - top);
  __syncthreads();

  // 3. The weighted sum of the values, one output dimension per thread.
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = 0.0f;
    if (total > 0.0f) {
      for (int index = low; index <= high; index++) {
        float p = sc[index] / total;
        acc += p * values[((size_t)index * kv_heads + kv_head) * dim + d];
      }
    }
    out[(size_t)flat * dim + d] = acc;
  }
}

// ---------------------------------------------------------------------------------------------------
// AttnRes reads and loop messages (inkling/attn_res.rs, inkling/loop_messages.rs)
// ---------------------------------------------------------------------------------------------------

#define TL_MAX_SOURCES 8

// Softmax over `count` logits in place, by one thread.
__device__ inline void tl_small_softmax(float* p, int count) {
  float top = -TL_INFINITY;
  for (int s = 0; s < count; s++) top = fmaxf(top, p[s]);
  if (!isfinite(top)) {
    for (int s = 0; s < count; s++) p[s] = 0.0f;
    return;
  }
  float sum = 0.0f;
  for (int s = 0; s < count; s++) {
    p[s] = expf(p[s] - top);
    sum += p[s];
  }
  if (sum > 0.0f)
    for (int s = 0; s < count; s++) p[s] /= sum;
}

// Read `blocks + partial` with `count` queries. blocks is [nblocks][rows][dim], partial [rows][dim],
// queries [count][dim], out [rows][count][dim]. One block per (row, query).
TL_KERNEL void tl_attn_res_read(float* out, const float* blocks, const float* partial,
                                const float* queries, int count, int rows, int dim, int nblocks,
                                float eps, int normalize_values) {
  __shared__ float squares[TL_BLOCK];
  __shared__ float dots[TL_BLOCK];
  __shared__ float p[TL_MAX_SOURCES];
  __shared__ float rms[TL_MAX_SOURCES];
  int flat = blockIdx.x;
  if (flat >= rows * count) return;
  int row = flat / count;
  const float* query = queries + (size_t)(flat % count) * dim;
  int sources = nblocks + 1;
  float scale = 1.0f / sqrtf((float)dim);
  for (int s = 0; s < sources; s++) {
    const float* src =
        s < nblocks ? blocks + ((size_t)s * rows + row) * dim : partial + (size_t)row * dim;
    float sq = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
      sq += src[d] * src[d];
      dot += query[d] * src[d];
    }
    squares[threadIdx.x] = sq;
    dots[threadIdx.x] = dot;
    TL_REDUCE_SUM(squares)
    TL_REDUCE_SUM(dots)
    if (threadIdx.x == 0) {
      rms[s] = 1.0f / sqrtf(squares[0] / (float)dim + eps);
      p[s] = dots[0] * rms[s] * scale;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) tl_small_softmax(p, sources);
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < sources; s++) {
      const float* src =
          s < nblocks ? blocks + ((size_t)s * rows + row) * dim : partial + (size_t)row * dim;
      float value = normalize_values ? src[d] * rms[s] : src[d];
      acc += p[s] * value;
    }
    out[(size_t)flat * dim + d] = acc;
  }
}

// bank[row][source] = blocks[first + source][row] for source < nblocks, then x[row].
// One thread per element of the bank.
TL_KERNEL void tl_stack_bank(float* out, const float* blocks, const float* x, int first,
                             int nblocks, int rows, int dim) {
  int sources = nblocks + 1;
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)rows * sources * dim) return;
  int d = i % dim;
  int source = (i / dim) % sources;
  int row = i / ((long)dim * sources);
  out[i] = source < nblocks ? blocks[((size_t)(first + source) * rows + row) * dim + d]
                            : x[(size_t)row * dim + d];
}

// Read a normalised bank [rows][sources][dim] with `count` queries into [rows][count][dim].
// One block per (row, query).
TL_KERNEL void tl_stock_messages(float* out, const float* queries, const float* bank, int count,
                                 int rows, int sources, int dim) {
  __shared__ float dots[TL_BLOCK];
  __shared__ float p[TL_MAX_SOURCES];
  int flat = blockIdx.x;
  if (flat >= rows * count) return;
  int row = flat / count;
  const float* query = queries + (size_t)(flat % count) * dim;
  const float* states = bank + (size_t)row * sources * dim;
  float scale = 1.0f / sqrtf((float)dim);
  for (int s = 0; s < sources; s++) {
    float dot = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) dot += query[d] * states[(size_t)s * dim + d];
    dots[threadIdx.x] = dot;
    TL_REDUCE_SUM(dots)
    if (threadIdx.x == 0) p[s] = dots[0] * scale;
    __syncthreads();
  }
  if (threadIdx.x == 0) tl_small_softmax(p, sources);
  __syncthreads();
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < sources; s++) acc += p[s] * states[(size_t)s * dim + d];
    out[(size_t)flat * dim + d] = acc;
  }
}

// out = (1 - tanh(forget)) * dest + tanh(gain) * message.
TL_KERNEL void tl_controller_blend(float* out, const float* forget, const float* gain,
                                   const float* dest, const float* message, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (1.0f - tanhf(forget[i])) * dest[i] + tanhf(gain[i]) * message[i];
}

// ---------------------------------------------------------------------------------------------------
// Activation quantisers (quant.rs)
// ---------------------------------------------------------------------------------------------------

// Round to the nearest float8_e4m3 value: clamp to 448, step set by the binary exponent.
__device__ inline float tl_round_e4m3(float x) {
  if (isnan(x)) return x;
  float magnitude = fminf(fabsf(x), 448.0f);
  int exponent = ilogbf(fmaxf(magnitude, 0.015625f)) - 3;
  if (exponent < -9) exponent = -9;
  float unit = scalbnf(1.0f, exponent);
  float rounded = rintf(magnitude / unit) * unit;
  return signbit(x) ? -rounded : rounded;
}

// Round to the nearest e2m1 value (ties to even, saturating at 6).
__device__ inline float tl_round_e2m1(float x) {
  float a = fabsf(x);
  int code = 0;
  if (a > 0.25f) code++;
  if (a >= 0.75f) code++;
  if (a > 1.25f) code++;
  if (a >= 1.75f) code++;
  if (a > 2.5f) code++;
  if (a >= 3.5f) code++;
  if (a > 5.0f) code++;
  float value = TL_E2M1[code];
  return signbit(x) ? -value : value;
}

// Encode one 16-value block with a `limit`-based block scale; returns the summed absolute error.
__device__ inline float tl_nvfp4_block(float* candidate, const float* values, float limit,
                                       float high, float encoder, float row_outer) {
  float scale = tl_round_e4m3(high * (encoder / limit));
  float divisor = scale * row_outer;
  float rounder = divisor != 0.0f ? divisor : 1.0f;
  float error = 0.0f;
  for (int i = 0; i < 16; i++) {
    float rounded = tl_round_e2m1(values[i] / rounder) * scale;
    candidate[i] = rounded;
    error += fabsf(rounded * row_outer - values[i]);
  }
  return error;
}

// NVFP4 activations: a row scale of peak / 1536, then per 16 values the better of a 6- and a 4-based
// block scale (the 6-based one on a tie). One block per row, one thread per 16-value block.
TL_KERNEL void tl_quant_nvfp4(float* out, float* outer, const float* x, int rows, int cols) {
  __shared__ float peaks[TL_BLOCK];
  int row = blockIdx.x;
  if (row >= rows) return;
  int blocks = cols / 16;
  const float* src = x + (size_t)row * cols;
  float high = 0.0f;
  for (int b = threadIdx.x; b < blocks; b += blockDim.x)
    for (int i = 0; i < 16; i++) high = fmaxf(high, fabsf(src[b * 16 + i]));
  peaks[threadIdx.x] = high;
  TL_REDUCE_MAX(peaks)
  float peak = peaks[0];
  float row_outer = peak / 1536.0f;
  float encoder = peak > 0.0f ? 1536.0f / peak : 0.0f;
  if (threadIdx.x == 0) outer[row] = row_outer;
  for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
    const float* values = src + b * 16;
    float block_high = 0.0f;
    for (int i = 0; i < 16; i++) block_high = fmaxf(block_high, fabsf(values[i]));
    float four[16], six[16];
    float error4 = tl_nvfp4_block(four, values, 4.0f, block_high, encoder, row_outer);
    float error6 = tl_nvfp4_block(six, values, 6.0f, block_high, encoder, row_outer);
    bool keep_six = !(error4 < error6);
    float* dst = out + (size_t)row * cols + b * 16;
    for (int i = 0; i < 16; i++) dst[i] = keep_six ? six[i] : four[i];
  }
}

// MXFP8 activations: one power-of-two scale per 32 values, rounded up so the peak never saturates.
// One block per row, one thread per 32-value group.
TL_KERNEL void tl_quant_mxfp8(float* out, float* outer, const float* x, int rows, int cols) {
  int row = blockIdx.x;
  if (row >= rows) return;
  int groups = cols / 32;
  const float* src = x + (size_t)row * cols;
  if (threadIdx.x == 0) outer[row] = 1.0f;
  for (int g = threadIdx.x; g < groups; g += blockDim.x) {
    const float* values = src + g * 32;
    float high = 0.0f;
    for (int i = 0; i < 32; i++) high = fmaxf(high, fabsf(values[i]));
    float scale = 1.0f;
    if (high > 0.0f) {
      // ceil(log2(high / 448)), exactly: frexp gives ratio = m * 2^e with m in [0.5, 1).
      int e;
      float m = frexpf(high / 448.0f, &e);
      scale = scalbnf(1.0f, m == 0.5f ? e - 1 : e);
    }
    float* dst = out + (size_t)row * cols + g * 32;
    for (int i = 0; i < 32; i++) dst[i] = tl_round_e4m3(values[i] / scale) * scale;
  }
}

// ---------------------------------------------------------------------------------------------------
// Routed experts (inkling/moe.rs): the stored 4- and 8-bit weights are decoded inside the product.
// ---------------------------------------------------------------------------------------------------

// One lane's share of dot(a, w) for an NVFP4 weight row: two e2m1 codes per byte (even column in the
// low nibble), one e4m3 block scale per 16 columns. Lane l takes blocks l, l + 32, ...
__device__ inline float tl_dot_fp4(const float* a, const unsigned char* codes,
                                   const unsigned char* scales, int cols, const float* e4m3,
                                   int lane) {
  float sum = 0.0f;
  for (int b = lane; b < cols / 16; b += 32) {
    const unsigned char* c = codes + b * 8;
    const float* ab = a + b * 16;
    float part = 0.0f;
    for (int k = 0; k < 8; k++) {
      unsigned char byte = c[k];
      part += ab[2 * k] * TL_E2M1[byte & 15];
      part += ab[2 * k + 1] * TL_E2M1[byte >> 4];
    }
    sum += part * e4m3[scales[b]];
  }
  return sum;
}

// One lane's share of dot(a, w) for an MXFP8 weight row: one e4m3 byte per column, one power-of-two
// scale per 32 columns. Lane l takes groups l, l + 32, ...
__device__ inline float tl_dot_fp8(const float* a, const unsigned char* codes,
                                   const unsigned char* scales, int cols, const float* e4m3,
                                   const float* ue8m0, int lane) {
  float sum = 0.0f;
  for (int g = lane; g < cols / 32; g += 32) {
    const unsigned char* c = codes + g * 32;
    const float* ag = a + g * 32;
    float part = 0.0f;
    for (int k = 0; k < 32; k++) part += ag[k] * e4m3[c[k]];
    sum += part * ue8m0[scales[g]];
  }
  return sum;
}

// One lane's share of dot(a, row `weight_row` of an expert tensor). Sum over the warp for the dot.
__device__ inline float tl_dot_expert(const float* a, const unsigned char* codes,
                                      const unsigned char* scales, size_t weight_row, int cols,
                                      int fp8, const float* e4m3, const float* ue8m0, int lane) {
  if (fp8)
    return tl_dot_fp8(a, codes + weight_row * cols, scales + weight_row * (cols / 32), cols, e4m3,
                      ue8m0, lane);
  return tl_dot_fp4(a, codes + weight_row * (cols / 2), scales + weight_row * (cols / 16), cols,
                    e4m3, lane);
}

// The gate/up projection and the activation, for every (row, routed expert) pair.
// xq is the quantised expert input [rows][hidden]; pair p belongs to row p / top_k and expert
// pair_expert[p] (negative: an empty slot). act is [pairs][inter].
// One warp per (pair, intermediate unit); grid (inter / warps per block, pairs).
TL_KERNEL void tl_expert_gate_up(float* act, const float* xq, const float* row_outer,
                                 const int* pair_expert, const unsigned char* codes,
                                 const unsigned char* scales, const float* expert_outer,
                                 const float* e4m3, const float* ue8m0, int pairs, int top_k,
                                 int hidden, int inter, int fp8, float gate_cap, float up_cap) {
  int lane = threadIdx.x & 31;
  int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int p = blockIdx.y;
  if (i >= inter || p >= pairs) return;
  int expert = pair_expert[p];
  if (expert < 0) {
    if (lane == 0) act[(size_t)p * inter + i] = 0.0f;
    return;
  }
  int row = p / top_k;
  const float* a = xq + (size_t)row * hidden;
  // The gate and up branches are interleaved along the projection's output axis.
  size_t weight_row = (size_t)expert * 2 * inter + 2 * i;
  float gate =
      tl_warp_sum(tl_dot_expert(a, codes, scales, weight_row, hidden, fp8, e4m3, ue8m0, lane));
  float up =
      tl_warp_sum(tl_dot_expert(a, codes, scales, weight_row + 1, hidden, fp8, e4m3, ue8m0, lane));
  if (lane != 0) return;
  float scale = row_outer[row] * expert_outer[expert];
  gate *= scale;
  up *= scale;
  act[(size_t)p * inter + i] =
      gate_cap * tanhf(gate / gate_cap) * tl_sigmoid(gate) * (up_cap * tanhf(up / up_cap));
}

// The down projection, weighted by the routing probability and summed over a row's experts.
// actq is the quantised activation [pairs][inter].
// One warp per (row, hidden unit); grid (hidden / warps per block, rows).
TL_KERNEL void tl_expert_down(float* out, const float* actq, const float* act_outer,
                              const int* pair_expert, const float* pair_prob,
                              const unsigned char* codes, const unsigned char* scales,
                              const float* expert_outer, const float* e4m3, const float* ue8m0,
                              int rows, int top_k, int hidden, int inter, int fp8) {
  int lane = threadIdx.x & 31;
  int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int row = blockIdx.y;
  if (h >= hidden || row >= rows) return;
  float acc = 0.0f;
  for (int k = 0; k < top_k; k++) {
    int p = row * top_k + k;
    int expert = pair_expert[p];
    if (expert < 0) continue;
    size_t weight_row = (size_t)expert * hidden + h;
    float dot = tl_dot_expert(actq + (size_t)p * inter, codes, scales, weight_row, inter, fp8,
                              e4m3, ue8m0, lane);
    float scale = act_outer[p] * expert_outer[expert] * pair_prob[p];
    acc += dot * scale;
  }
  acc = tl_warp_sum(acc);
  if (lane == 0) out[(size_t)row * hidden + h] = acc;
}
