// An example replacement kernel: the matrix product with one thread doing each sum alone.
//
// Start the engine with `--kernel-dir kernels`, then pick `plain` for the `matmul_nt` slot in the
// dashboard (or POST /lens/kernels). It is about ten times slower than the built-in. It adds the same
// products in a different order, and this model is sensitive to the last bit (see the README), so a long
// continuation can differ in places. It is here to show the shape of a replacement, not to be used.
//
// A replacement is compiled after the engine's own kernels.cu, so every helper and macro there is
// available. It must define the slot's entry point with the built-in kernel's exact parameters, and it is
// launched with the built-in's grid: here one warp per (output, group of TL_MATMUL_ROWS input rows).
TL_KERNEL void tl_matmul_nt(float* out, const float* x, const float* w, int rows, int inner,
                            int outdim) {
  int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if ((threadIdx.x & 31) != 0 || o >= outdim) return;
  int first = blockIdx.y * TL_MATMUL_ROWS;
  for (int r = first; r < rows && r < first + TL_MATMUL_ROWS; r++) {
    float sum = 0.0f;
    for (int i = 0; i < inner; i++) sum += x[(size_t)r * inner + i] * w[(size_t)o * inner + i];
    out[(size_t)r * outdim + o] = sum;
  }
}
