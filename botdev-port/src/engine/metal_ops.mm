// Runtime-compiled MSL kernels + dispatch for the Qwen4 engine (full GPU path).
// Tensor data in the bot.dev checkpoint is not word-aligned (unpadded safetensors
// header), so the affine kernels read the bitstream with a bit shift.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine/metal_ops.hpp"
#include "mem/prefault.hpp"

#include <cstdio>
#include <cstring>

namespace botdev {
namespace {

const char* kMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct AffineParams {
  uint64_t w_word;
  uint64_t s_word;
  uint64_t b_word;
  uint64_t w_len;
  uint64_t s_len;
  uint64_t b_len;
  int w_bitsh;
  int s_bitsh;
  int b_bitsh;
  int rows;
  int in_dim;
  int words;
  int groups;
  int bits;
  int group;
  int lpg;
};

static inline float bf2f(ushort b) { return as_type<float>((uint)b << 16); }

static inline uint32_t rd32(device const uint32_t* buf, uint64_t i, uint64_t n) {
  return i < n ? buf[i] : 0u;
}

static inline uint32_t ld_u32_sh(device const uint32_t* buf, uint64_t i, uint32_t sh, uint64_t n) {
  uint32_t lo = rd32(buf, i, n);
  if (sh == 0u) return lo;
  uint32_t hi = rd32(buf, i + 1ULL, n);
  return (lo >> sh) | (hi << (32u - sh));
}

static inline ushort ld_bf16(device const uint32_t* buf, uint64_t base, int shift0, int g,
                             uint64_t n) {
  uint32_t bit = (uint32_t)shift0 + (uint32_t)g * 16u;
  uint64_t idx = base + (uint64_t)(bit >> 5);
  uint32_t sh = bit & 31u;
  return (ushort)(ld_u32_sh(buf, idx, sh, n) & 0xffffu);
}

static inline float affine_dot_row(device const uint32_t* wbuf, device const uint32_t* sbuf,
                                   device const uint32_t* bbuf, AffineParams P,
                                   uint64_t row_idx, device const float* x) {
  uint64_t wbase = P.w_word + row_idx * (uint64_t)P.words;
  uint64_t sbase = P.s_word + ((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  uint64_t bbase = P.b_word + ((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  uint32_t mask = (1u << (uint32_t)P.bits) - 1u;
  float acc = 0.0f;
  int c = 0;
  for (int g = 0; g < P.groups; ++g) {
    float s = 0.0f;
    float xs = 0.0f;
    for (int i = 0; i < P.group; ++i, ++c) {
      uint32_t pos = (uint32_t)P.w_bitsh + (uint32_t)c * (uint32_t)P.bits;
      uint32_t wi = pos >> 5;
      uint32_t sh = pos & 31u;
      uint64_t idx = wbase + (uint64_t)wi;
      uint64_t v = (uint64_t)rd32(wbuf, idx, P.w_len);
      if (sh + (uint32_t)P.bits > 32u)
        v |= (uint64_t)rd32(wbuf, idx + 1ULL, P.w_len) << 32;
      uint32_t q = (uint32_t)((v >> sh) & (uint64_t)mask);
      float xv = x[c];
      s += xv * (float)q;
      xs += xv;
    }
    uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
    uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
    uint32_t ssh = sbit & 31u;
    uint64_t sv = (uint64_t)rd32(sbuf, sidx, P.s_len);
    if (ssh + 16u > 32u) sv |= (uint64_t)rd32(sbuf, sidx + 1ULL, P.s_len) << 32;
    ushort sbits = (ushort)((sv >> ssh) & 0xffffu);
    uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
    uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
    uint32_t bsh = bbit & 31u;
    uint64_t bv = (uint64_t)rd32(bbuf, bidx, P.b_len);
    if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, P.b_len) << 32;
    ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
    acc += bf2f(sbits) * s + bf2f(bbits) * xs;
  }
  return acc;
}

kernel void affine_gemv(device const uint32_t* wbuf [[buffer(0)]],
                        device const uint32_t* sbuf [[buffer(1)]],
                        device const uint32_t* bbuf [[buffer(2)]],
                        device const float* x [[buffer(3)]],
                        device float* y [[buffer(4)]],
                        constant AffineParams& P [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
  int m = (int)gid;
  if (m >= P.rows) return;
  y[m] = affine_dot_row(wbuf, sbuf, bbuf, P, (uint64_t)m, x);
}

struct Bf16Params {
  uint64_t w_word;
  uint64_t w_len;
  int w_bitsh;
  int rows;
  int in_dim;
};

static inline float bf16_row_dot(device const uint32_t* wbuf, Bf16Params P,
                                 uint64_t row_idx, device const float* x) {
  float acc = 0.0f;
  for (int c = 0; c < P.in_dim; ++c) {
    uint64_t vidx = row_idx * (uint64_t)P.in_dim + (uint64_t)c;
    uint64_t pos = (uint64_t)P.w_bitsh + vidx * 16ULL;
    uint64_t widx = P.w_word + (pos >> 5);
    uint32_t sh = (uint32_t)(pos & 31ULL);
    uint64_t v = (uint64_t)rd32(wbuf, widx, P.w_len);
    if (sh + 16u > 32u) v |= (uint64_t)rd32(wbuf, widx + 1ULL, P.w_len) << 32;
    ushort b = (ushort)((v >> sh) & 0xffffu);
    acc += bf2f(b) * x[c];
  }
  return acc;
}

kernel void bf16_gemv(device const uint32_t* wbuf [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]],
                      constant Bf16Params& P [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
  int m = (int)gid;
  if (m >= P.rows) return;
  y[m] = bf16_row_dot(wbuf, P, (uint64_t)m, x);
}

struct NormParams {
  int n;
  int group;
  float eps;
  int has_w;
  int has_inject;
};

kernel void rmsnorm_kernel(device float* x [[buffer(0)]],
                           device const float* w [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant NormParams& P [[buffer(3)]],
                           device const float* inj_y [[buffer(4)]],
                           device const float* inj_w [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int kThreads = 128;
  int g = (int)tg;
  int g0 = g * P.group;
  if (g0 >= P.n) return;
  threadgroup float sbuf[4];
  float ss = 0.0f;
  for (int i = (int)tid; i < P.group; i += kThreads) {
    int idx = g0 + i;
    float v = x[idx];
    if (P.has_inject != 0) {
      v += inj_y[i] * inj_w[g];
      x[idx] = v;
    }
    ss += v * v;
  }
  float ssum = simd_sum(ss);
  if (lane == 0) sbuf[sgid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float r = 1.0f / sqrt(tot / (float)P.group + P.eps);
  for (int i = (int)tid; i < P.group; i += kThreads) {
    int idx = g0 + i;
    float v = x[idx] * r;
    if (P.has_w != 0) v *= w[idx];
    out[idx] = v;
  }
}

struct ExpertParams {
  uint64_t w_word;
  uint64_t s_word;
  uint64_t b_word;
  uint64_t w_len;
  uint64_t s_len;
  uint64_t b_len;
  int w_bitsh;
  int s_bitsh;
  int b_bitsh;
  int rows;
  int slots;
  int in_dim;
  int words;
  int groups;
  int bits;
  int group;
  int x_slot_stride;
  int lpg;
};

kernel void affine_expert(device const uint32_t* wbuf [[buffer(0)]],
                          device const uint32_t* sbuf [[buffer(1)]],
                          device const uint32_t* bbuf [[buffer(2)]],
                          device const int* ids [[buffer(3)]],
                          device const float* x [[buffer(4)]],
                          device float* y [[buffer(5)]],
                          constant ExpertParams& P [[buffer(6)]],
                          uint gid [[thread_position_in_grid]]) {
  int total = P.slots * P.rows;
  if ((int)gid >= total) return;
  int s = (int)gid / P.rows;
  int m = (int)gid - s * P.rows;
  int e = ids[s];
  AffineParams A;
  A.w_word = P.w_word; A.s_word = P.s_word; A.b_word = P.b_word;
  A.w_len = P.w_len; A.s_len = P.s_len; A.b_len = P.b_len;
  A.w_bitsh = P.w_bitsh; A.s_bitsh = P.s_bitsh; A.b_bitsh = P.b_bitsh;
  A.rows = P.rows; A.in_dim = P.in_dim; A.words = P.words;
  A.groups = P.groups; A.bits = P.bits; A.group = P.group;
  uint64_t row_idx = (uint64_t)e * (uint64_t)P.rows + (uint64_t)m;
  y[s * P.rows + m] = affine_dot_row(wbuf, sbuf, bbuf, A, row_idx, x + s * P.x_slot_stride);
}

kernel void affine_gemv_coop(device const uint32_t* wbuf [[buffer(0)]],
                             device const uint32_t* sbuf [[buffer(1)]],
                             device const uint32_t* bbuf [[buffer(2)]],
                             device const float* x [[buffer(3)]],
                             device float* y [[buffer(4)]],
                             constant AffineParams& P [[buffer(5)]],
                             uint sgid [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint tg [[threadgroup_position_in_grid]]) {
  int rows_per_tg = 4;
  int m = (int)tg * rows_per_tg + (int)sgid;
  if (m >= P.rows) return;
  AffineParams A = P;
  A.rows = P.rows;
  uint64_t wbase = A.w_word + (uint64_t)m * (uint64_t)A.words;
  uint64_t sbase = A.s_word + ((uint64_t)A.s_bitsh + (uint64_t)m * (uint64_t)A.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)A.s_bitsh + (uint64_t)m * (uint64_t)A.groups * 16ULL) & 31ULL);
  uint64_t bbase = A.b_word + ((uint64_t)A.b_bitsh + (uint64_t)m * (uint64_t)A.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)A.b_bitsh + (uint64_t)m * (uint64_t)A.groups * 16ULL) & 31ULL);
  uint32_t mask = (1u << (uint32_t)A.bits) - 1u;
  float acc = 0.0f;
  for (int g = (int)lane; g < A.groups; g += 32) {
    float s = 0.0f;
    float xs = 0.0f;
    int c0 = g * A.group;
    for (int i = 0; i < A.group; ++i) {
      int c = c0 + i;
      uint32_t pos = (uint32_t)A.w_bitsh + (uint32_t)c * (uint32_t)A.bits;
      uint32_t wi = pos >> 5;
      uint32_t sh = pos & 31u;
      uint64_t idx = wbase + (uint64_t)wi;
      uint64_t v = (uint64_t)rd32(wbuf, idx, A.w_len);
      if (sh + (uint32_t)A.bits > 32u)
        v |= (uint64_t)rd32(wbuf, idx + 1ULL, A.w_len) << 32;
      uint32_t q = (uint32_t)((v >> sh) & (uint64_t)mask);
      float xv = x[c];
      s += xv * (float)q;
      xs += xv;
    }
    uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
    uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
    uint32_t ssh = sbit & 31u;
    uint64_t sv = (uint64_t)rd32(sbuf, sidx, A.s_len);
    if (ssh + 16u > 32u) sv |= (uint64_t)rd32(sbuf, sidx + 1ULL, A.s_len) << 32;
    ushort sbits = (ushort)((sv >> ssh) & 0xffffu);
    uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
    uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
    uint32_t bsh = bbit & 31u;
    uint64_t bv = (uint64_t)rd32(bbuf, bidx, A.b_len);
    if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, A.b_len) << 32;
    ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
    acc += bf2f(sbits) * s + bf2f(bbits) * xs;
  }
  float total = simd_sum(acc);
  if (lane == 0) y[m] = total;
}

kernel void bf16_gemv_coop(device const uint32_t* wbuf [[buffer(0)]],
                           device const float* x [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           constant Bf16Params& P [[buffer(3)]],
                           uint sgid [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint tg [[threadgroup_position_in_grid]]) {
  int m = (int)tg * 4 + (int)sgid;
  if (m >= P.rows) return;
  float acc = 0.0f;
  uint64_t row_off = (uint64_t)m * (uint64_t)P.in_dim;
  if ((P.in_dim & 31) == 0) {
    int chunk = P.in_dim / 32;
    int c0 = (int)lane * chunk;
    uint64_t pos0 = (uint64_t)P.w_bitsh + (row_off + (uint64_t)c0) * 16ULL;
    uint64_t widx = P.w_word + (pos0 >> 5);
    uint32_t sh = (uint32_t)(pos0 & 31ULL);
    uint64_t buf = (uint64_t)rd32(wbuf, widx, P.w_len) >> sh;
    int have = 32 - (int)sh;
    uint64_t nw = widx + 1ULL;
    int c = c0;
    for (int i = 0; i < chunk; ++i, ++c) {
      if (have < 16) {
        buf |= (uint64_t)rd32(wbuf, nw, P.w_len) << have;
        ++nw;
        have += 32;
      }
      ushort b = (ushort)(buf & 0xffffu);
      buf >>= 16;
      have -= 16;
      acc += bf2f(b) * x[c];
    }
  } else {
    for (int c = (int)lane; c < P.in_dim; c += 32) {
      uint64_t pos = (uint64_t)P.w_bitsh + (row_off + (uint64_t)c) * 16ULL;
      uint64_t widx = P.w_word + (pos >> 5);
      uint32_t sh = (uint32_t)(pos & 31ULL);
      uint64_t v = (uint64_t)rd32(wbuf, widx, P.w_len);
      if (sh + 16u > 32u) v |= (uint64_t)rd32(wbuf, widx + 1ULL, P.w_len) << 32;
      ushort b = (ushort)((v >> sh) & 0xffffu);
      acc += bf2f(b) * x[c];
    }
  }
  float total = simd_sum(acc);
  if (lane == 0) y[m] = total;
}

kernel void affine_expert_coop(device const uint32_t* wbuf [[buffer(0)]],
                               device const uint32_t* sbuf [[buffer(1)]],
                               device const uint32_t* bbuf [[buffer(2)]],
                               device const int* ids [[buffer(3)]],
                               device const float* x [[buffer(4)]],
                               device float* y [[buffer(5)]],
                               constant ExpertParams& P [[buffer(6)]],
                               uint sgid [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint tg [[threadgroup_position_in_grid]]) {
  int flat = (int)tg * 4 + (int)sgid;
  int total_rows = P.slots * P.rows;
  if (flat >= total_rows) return;
  int s = flat / P.rows;
  int m = flat - s * P.rows;
  int e = ids[s];
  AffineParams A;
  A.w_word = P.w_word; A.s_word = P.s_word; A.b_word = P.b_word;
  A.w_len = P.w_len; A.s_len = P.s_len; A.b_len = P.b_len;
  A.w_bitsh = P.w_bitsh; A.s_bitsh = P.s_bitsh; A.b_bitsh = P.b_bitsh;
  A.rows = P.rows; A.in_dim = P.in_dim; A.words = P.words;
  A.groups = P.groups; A.bits = P.bits; A.group = P.group;
  uint64_t row_idx = (uint64_t)e * (uint64_t)P.rows + (uint64_t)m;
  uint64_t wbase = A.w_word + row_idx * (uint64_t)A.words;
  uint64_t sbase = A.s_word + ((uint64_t)A.s_bitsh + row_idx * (uint64_t)A.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)A.s_bitsh + row_idx * (uint64_t)A.groups * 16ULL) & 31ULL);
  uint64_t bbase = A.b_word + ((uint64_t)A.b_bitsh + row_idx * (uint64_t)A.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)A.b_bitsh + row_idx * (uint64_t)A.groups * 16ULL) & 31ULL);
  uint32_t mask = (1u << (uint32_t)A.bits) - 1u;
  const device float* xs = x + s * P.x_slot_stride;
  float acc = 0.0f;
  for (int g = (int)lane; g < A.groups; g += 32) {
    float sv = 0.0f;
    float xsum = 0.0f;
    int c0 = g * A.group;
    for (int i = 0; i < A.group; ++i) {
      int c = c0 + i;
      uint32_t pos = (uint32_t)A.w_bitsh + (uint32_t)c * (uint32_t)A.bits;
      uint32_t wi = pos >> 5;
      uint32_t sh = pos & 31u;
      uint64_t idx = wbase + (uint64_t)wi;
      uint64_t v = (uint64_t)rd32(wbuf, idx, A.w_len);
      if (sh + (uint32_t)A.bits > 32u)
        v |= (uint64_t)rd32(wbuf, idx + 1ULL, A.w_len) << 32;
      uint32_t q = (uint32_t)((v >> sh) & (uint64_t)mask);
      float xv = xs[c];
      sv += xv * (float)q;
      xsum += xv;
    }
    uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
    uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
    uint32_t ssh = sbit & 31u;
    uint64_t ssv = (uint64_t)rd32(sbuf, sidx, A.s_len);
    if (ssh + 16u > 32u) ssv |= (uint64_t)rd32(sbuf, sidx + 1ULL, A.s_len) << 32;
    ushort sbits = (ushort)((ssv >> ssh) & 0xffffu);
    uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
    uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
    uint32_t bsh = bbit & 31u;
    uint64_t bv = (uint64_t)rd32(bbuf, bidx, A.b_len);
    if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, A.b_len) << 32;
    ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
    acc += bf2f(sbits) * sv + bf2f(bbits) * xsum;
  }
  float total = simd_sum(acc);
  if (lane == 0) y[s * P.rows + m] = total;
}

// Specialized lane function: fixed BITS/GROUP, sequential bit-buffer reads
// (one 32-bit load per ~32/BITS elements) and LPG lanes per group when there
// are fewer groups than lanes.
template <int BITS, int GROUP>
static inline float affine_lane_spec(device const uint32_t* wbuf,
                                     device const uint32_t* sbuf,
                                     device const uint32_t* bbuf, AffineParams P,
                                     uint64_t row_idx, device const float* x, int lane) {
  uint64_t wbase = P.w_word + row_idx * (uint64_t)P.words;
  uint64_t sbase = P.s_word + ((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  uint64_t bbase = P.b_word + ((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  int lpg = P.lpg;
  int npass = 32 / lpg;
  int k = lane / lpg;
  int sub = lane - k * lpg;
  int chunk = GROUP / lpg;
  float acc = 0.0f;
  for (int g = k; g < P.groups; g += npass) {
    int c0 = g * GROUP + sub * chunk;
    uint32_t p0 = (uint32_t)P.w_bitsh + (uint32_t)c0 * (uint32_t)BITS;
    uint32_t wi = p0 >> 5;
    uint32_t sh = p0 & 31u;
    float s = 0.0f;
    float xs = 0.0f;
    if (BITS == 8 && (chunk & 3) == 0 && (sh & 7u) == 0u) {
      uint64_t widx = wbase + (uint64_t)wi;
      const uint32_t nw = (uint32_t)(chunk >> 2);
      const bool fast = (widx + (uint64_t)nw < P.w_len);
      if (fast && sh == 0u) {
        for (int i = 0; i < chunk; i += 4, ++widx) {
          uint32_t w = wbuf[widx];
          float4 xv = *((device const float4*)(x + c0 + i));
          float4 qv = float4((float)(w & 0xffu), (float)((w >> 8) & 0xffu),
                             (float)((w >> 16) & 0xffu), (float)(w >> 24));
          s += dot(xv, qv);
          xs += xv.x + xv.y + xv.z + xv.w;
        }
      } else if (fast) {
        uint32_t prev = wbuf[widx];
        uint32_t rsh = 32u - sh;
        for (int i = 0; i < chunk; i += 4, ++widx) {
          uint32_t nxt = wbuf[widx + 1ULL];
          uint32_t w = (prev >> sh) | (nxt << rsh);
          prev = nxt;
          float4 xv = *((device const float4*)(x + c0 + i));
          float4 qv = float4((float)(w & 0xffu), (float)((w >> 8) & 0xffu),
                             (float)((w >> 16) & 0xffu), (float)(w >> 24));
          s += dot(xv, qv);
          xs += xv.x + xv.y + xv.z + xv.w;
        }
      } else {
        for (int i = 0; i < chunk; i += 4, ++widx) {
          uint32_t w = ld_u32_sh(wbuf, widx, sh, P.w_len);
          float4 xv = *((device const float4*)(x + c0 + i));
          float4 qv = float4((float)(w & 0xffu), (float)((w >> 8) & 0xffu),
                             (float)((w >> 16) & 0xffu), (float)(w >> 24));
          s += dot(xv, qv);
          xs += xv.x + xv.y + xv.z + xv.w;
        }
      }
    } else if (BITS == 4 && (chunk & 7) == 0 && (sh & 3u) == 0u) {
      uint64_t widx = wbase + (uint64_t)wi;
      const uint32_t nw = (uint32_t)(chunk >> 3);
      const bool fast = (widx + (uint64_t)nw < P.w_len);
      if (fast && sh == 0u) {
        for (int i = 0; i < chunk; i += 8, ++widx) {
          uint32_t w = wbuf[widx];
          float4 xv0 = *((device const float4*)(x + c0 + i));
          float4 xv1 = *((device const float4*)(x + c0 + i + 4));
          float4 qv0 = float4((float)(w & 0xfu), (float)((w >> 4) & 0xfu),
                              (float)((w >> 8) & 0xfu), (float)((w >> 12) & 0xfu));
          float4 qv1 = float4((float)((w >> 16) & 0xfu), (float)((w >> 20) & 0xfu),
                              (float)((w >> 24) & 0xfu), (float)(w >> 28));
          s += dot(xv0, qv0) + dot(xv1, qv1);
          xs += (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
        }
      } else if (fast) {
        uint32_t prev = wbuf[widx];
        uint32_t rsh = 32u - sh;
        for (int i = 0; i < chunk; i += 8, ++widx) {
          uint32_t nxt = wbuf[widx + 1ULL];
          uint32_t w = (prev >> sh) | (nxt << rsh);
          prev = nxt;
          float4 xv0 = *((device const float4*)(x + c0 + i));
          float4 xv1 = *((device const float4*)(x + c0 + i + 4));
          float4 qv0 = float4((float)(w & 0xfu), (float)((w >> 4) & 0xfu),
                              (float)((w >> 8) & 0xfu), (float)((w >> 12) & 0xfu));
          float4 qv1 = float4((float)((w >> 16) & 0xfu), (float)((w >> 20) & 0xfu),
                              (float)((w >> 24) & 0xfu), (float)(w >> 28));
          s += dot(xv0, qv0) + dot(xv1, qv1);
          xs += (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
        }
      } else {
        for (int i = 0; i < chunk; i += 8, ++widx) {
          uint32_t w = ld_u32_sh(wbuf, widx, sh, P.w_len);
          float4 xv0 = *((device const float4*)(x + c0 + i));
          float4 xv1 = *((device const float4*)(x + c0 + i + 4));
          float4 qv0 = float4((float)(w & 0xfu), (float)((w >> 4) & 0xfu),
                              (float)((w >> 8) & 0xfu), (float)((w >> 12) & 0xfu));
          float4 qv1 = float4((float)((w >> 16) & 0xfu), (float)((w >> 20) & 0xfu),
                              (float)((w >> 24) & 0xfu), (float)(w >> 28));
          s += dot(xv0, qv0) + dot(xv1, qv1);
          xs += (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w);
        }
      }
    } else if (BITS == 6 && (chunk & 3) == 0 && (sh & 7u) == 0u) {
      for (int i = 0; i < chunk; i += 4) {
        uint32_t pi = p0 + (uint32_t)i * 6u;
        uint32_t w = ld_u32_sh(wbuf, wbase + (uint64_t)(pi >> 5), pi & 31u, P.w_len);
        float4 xv = *((device const float4*)(x + c0 + i));
        float4 qv = float4((float)(w & 0x3fu), (float)((w >> 6) & 0x3fu),
                           (float)((w >> 12) & 0x3fu), (float)((w >> 18) & 0x3fu));
        s += dot(xv, qv);
        xs += xv.x + xv.y + xv.z + xv.w;
      }
    } else {
      uint64_t buf = (uint64_t)rd32(wbuf, wbase + (uint64_t)wi, P.w_len) >> sh;
      int have = 32 - (int)sh;
      uint32_t nwi = wi + 1u;
      int c = c0;
      for (int i = 0; i < chunk; ++i, ++c) {
        if (have < BITS) {
          buf |= (uint64_t)rd32(wbuf, wbase + (uint64_t)nwi, P.w_len) << have;
          ++nwi;
          have += 32;
        }
        uint32_t q = (uint32_t)(buf & (uint64_t)((1u << BITS) - 1u));
        buf >>= BITS;
        have -= BITS;
        float xv = x[c];
        s += xv * (float)q;
        xs += xv;
      }
    }
    if (lpg > 1) {
      for (int off = 1; off < lpg; off <<= 1) {
        s += simd_shuffle_xor(s, (uint)off);
        xs += simd_shuffle_xor(xs, (uint)off);
      }
    }
    if (sub == 0) {
      uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
      uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
      uint32_t ssh = sbit & 31u;
      uint64_t sv = (uint64_t)rd32(sbuf, sidx, P.s_len);
      if (ssh + 16u > 32u) sv |= (uint64_t)rd32(sbuf, sidx + 1ULL, P.s_len) << 32;
      ushort sbits = (ushort)((sv >> ssh) & 0xffffu);
      uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
      uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
      uint32_t bsh = bbit & 31u;
      uint64_t bv = (uint64_t)rd32(bbuf, bidx, P.b_len);
      if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, P.b_len) << 32;
      ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
      acc += bf2f(sbits) * s + bf2f(bbits) * xs;
    }
  }
  return acc;
}

// Wide-row variant: one threadgroup of 128 threads per row; each thread
// handles whole groups g = tid, tid+128, ... Good when there are few rows
// and many groups (e.g. hc down: 260 rows x 8192 in).
template <int BITS, int GROUP>
static inline float affine_wide_lane(device const uint32_t* wbuf,
                                     device const uint32_t* sbuf,
                                     device const uint32_t* bbuf, AffineParams P,
                                     uint64_t row_idx, device const float* x, int tid) {
  uint64_t wbase = P.w_word + row_idx * (uint64_t)P.words;
  uint64_t sbase = P.s_word + ((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  uint64_t bbase = P.b_word + ((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  float acc = 0.0f;
  for (int g = tid; g < P.groups; g += 128) {
    int c0 = g * GROUP;
    uint32_t p0 = (uint32_t)P.w_bitsh + (uint32_t)c0 * (uint32_t)BITS;
    uint32_t wi = p0 >> 5;
    uint32_t sh = p0 & 31u;
    uint64_t buf = (uint64_t)rd32(wbuf, wbase + (uint64_t)wi, P.w_len) >> sh;
    int have = 32 - (int)sh;
    uint32_t nwi = wi + 1u;
    float s = 0.0f;
    float xs = 0.0f;
    int c = c0;
    for (int i = 0; i < GROUP; ++i, ++c) {
      if (have < BITS) {
        buf |= (uint64_t)rd32(wbuf, wbase + (uint64_t)nwi, P.w_len) << have;
        ++nwi;
        have += 32;
      }
      uint32_t q = (uint32_t)(buf & (uint64_t)((1u << BITS) - 1u));
      buf >>= BITS;
      have -= BITS;
      float xv = x[c];
      s += xv * (float)q;
      xs += xv;
    }
    uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
    uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
    uint32_t ssh = sbit & 31u;
    uint64_t sv = (uint64_t)rd32(sbuf, sidx, P.s_len);
    if (ssh + 16u > 32u) sv |= (uint64_t)rd32(sbuf, sidx + 1ULL, P.s_len) << 32;
    ushort sbits = (ushort)((sv >> ssh) & 0xffffu);
    uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
    uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
    uint32_t bsh = bbit & 31u;
    uint64_t bv = (uint64_t)rd32(bbuf, bidx, P.b_len);
    if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, P.b_len) << 32;
    ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
    acc += bf2f(sbits) * s + bf2f(bbits) * xs;
  }
  return acc;
}

#define DEFINE_AFFINE_WIDE_SPEC(SFX, BITS, GROUP) \
  kernel void affine_gemv_wide_##SFX(device const uint32_t* wbuf [[buffer(0)]], \
                                     device const uint32_t* sbuf [[buffer(1)]], \
                                     device const uint32_t* bbuf [[buffer(2)]], \
                                     device const float* x [[buffer(3)]], \
                                     device float* y [[buffer(4)]], \
                                     constant AffineParams& P [[buffer(5)]], \
                                     uint tg [[threadgroup_position_in_grid]], \
                                     uint tid [[thread_position_in_threadgroup]], \
                                     uint lane [[thread_index_in_simdgroup]], \
                                     uint sgid [[simdgroup_index_in_threadgroup]]) { \
    int m = (int)tg; \
    if (m >= P.rows) return; \
    threadgroup float red[4]; \
    float acc = affine_wide_lane<BITS, GROUP>(wbuf, sbuf, bbuf, P, (uint64_t)m, x, (int)tid); \
    float total = simd_sum(acc); \
    if (lane == 0) red[sgid] = total; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (tid == 0) y[m] = red[0] + red[1] + red[2] + red[3]; \
  }

DEFINE_AFFINE_WIDE_SPEC(b3_g64, 3, 64)
DEFINE_AFFINE_WIDE_SPEC(b3_g128, 3, 128)
DEFINE_AFFINE_WIDE_SPEC(b4_g64, 4, 64)
DEFINE_AFFINE_WIDE_SPEC(b4_g128, 4, 128)
DEFINE_AFFINE_WIDE_SPEC(b5_g128, 5, 128)
DEFINE_AFFINE_WIDE_SPEC(b6_g64, 6, 64)
DEFINE_AFFINE_WIDE_SPEC(b8_g64, 8, 64)
DEFINE_AFFINE_WIDE_SPEC(b8_g128, 8, 128)

#define DEFINE_AFFINE_SPEC(SFX, BITS, GROUP) \
  kernel void affine_gemv_##SFX(device const uint32_t* wbuf [[buffer(0)]], \
                                device const uint32_t* sbuf [[buffer(1)]], \
                                device const uint32_t* bbuf [[buffer(2)]], \
                                device const float* x [[buffer(3)]], \
                                device float* y [[buffer(4)]], \
                                constant AffineParams& P [[buffer(5)]], \
                                uint sgid [[simdgroup_index_in_threadgroup]], \
                                uint lane [[thread_index_in_simdgroup]], \
                                uint tg [[threadgroup_position_in_grid]]) { \
    int m = (int)tg * 4 + (int)sgid; \
    if (m >= P.rows) return; \
    float acc = affine_lane_spec<BITS, GROUP>(wbuf, sbuf, bbuf, P, (uint64_t)m, x, (int)lane); \
    float total = simd_sum(acc); \
    if (lane == 0) y[m] = total; \
  } \
  kernel void affine_expert_##SFX(device const uint32_t* wbuf [[buffer(0)]], \
                                  device const uint32_t* sbuf [[buffer(1)]], \
                                  device const uint32_t* bbuf [[buffer(2)]], \
                                  device const int* ids [[buffer(3)]], \
                                  device const float* x [[buffer(4)]], \
                                  device float* y [[buffer(5)]], \
                                  constant ExpertParams& P [[buffer(6)]], \
                                  uint sgid [[simdgroup_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]], \
                                  uint tg [[threadgroup_position_in_grid]]) { \
    int flat = (int)tg * 4 + (int)sgid; \
    int total_rows = P.slots * P.rows; \
    if (flat >= total_rows) return; \
    int s = flat / P.rows; \
    int m = flat - s * P.rows; \
    int e = ids[s]; \
    AffineParams A; \
    A.w_word = P.w_word; A.s_word = P.s_word; A.b_word = P.b_word; \
    A.w_len = P.w_len; A.s_len = P.s_len; A.b_len = P.b_len; \
    A.w_bitsh = P.w_bitsh; A.s_bitsh = P.s_bitsh; A.b_bitsh = P.b_bitsh; \
    A.rows = P.rows; A.in_dim = P.in_dim; A.words = P.words; \
    A.groups = P.groups; A.bits = P.bits; A.group = P.group; A.lpg = P.lpg; \
    uint64_t row_idx = (uint64_t)e * (uint64_t)P.rows + (uint64_t)m; \
    float acc = affine_lane_spec<BITS, GROUP>(wbuf, sbuf, bbuf, A, row_idx, \
                                              x + s * P.x_slot_stride, (int)lane); \
    float total = simd_sum(acc); \
    if (lane == 0) y[s * P.rows + m] = total; \
  }

DEFINE_AFFINE_SPEC(b3_g64, 3, 64)
DEFINE_AFFINE_SPEC(b3_g128, 3, 128)
DEFINE_AFFINE_SPEC(b4_g64, 4, 64)
DEFINE_AFFINE_SPEC(b4_g128, 4, 128)
DEFINE_AFFINE_SPEC(b5_g128, 5, 128)
DEFINE_AFFINE_SPEC(b6_g64, 6, 64)
DEFINE_AFFINE_SPEC(b8_g64, 8, 64)
DEFINE_AFFINE_SPEC(b8_g128, 8, 128)

// Batched GEMV: up to 4 input vectors share one weight read (x0..x3, y0..y3).
// BT is the compile-time batch size (2 or 4) to avoid wasted compute.
template <int BITS, int GROUP, int BT>
static inline void affine_lane_spec_batch(device const uint32_t* wbuf,
                                          device const uint32_t* sbuf,
                                          device const uint32_t* bbuf, AffineParams P,
                                          uint64_t row_idx, device const float* x0,
                                          device const float* x1, device const float* x2,
                                          device const float* x3, float out[4], int lane) {
  uint64_t wbase = P.w_word + row_idx * (uint64_t)P.words;
  uint64_t sbase = P.s_word + ((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  uint64_t bbase = P.b_word + ((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  int lpg = P.lpg;
  int npass = 32 / lpg;
  int k = lane / lpg;
  int sub = lane - k * lpg;
  int chunk = GROUP / lpg;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int g = k; g < P.groups; g += npass) {
    int c0 = g * GROUP + sub * chunk;
    uint32_t p0 = (uint32_t)P.w_bitsh + (uint32_t)c0 * (uint32_t)BITS;
    uint32_t wi = p0 >> 5;
    uint32_t sh = p0 & 31u;
    uint64_t buf = (uint64_t)rd32(wbuf, wbase + (uint64_t)wi, P.w_len) >> sh;
    int have = 32 - (int)sh;
    uint32_t nwi = wi + 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float xs0 = 0.0f, xs1 = 0.0f, xs2 = 0.0f, xs3 = 0.0f;
    int c = c0;
    for (int i = 0; i < chunk; ++i, ++c) {
      if (have < BITS) {
        buf |= (uint64_t)rd32(wbuf, wbase + (uint64_t)nwi, P.w_len) << have;
        ++nwi;
        have += 32;
      }
      uint32_t q = (uint32_t)(buf & (uint64_t)((1u << BITS) - 1u));
      buf >>= BITS;
      have -= BITS;
      float qf = (float)q;
      float v0 = x0[c];
      s0 += v0 * qf;
      xs0 += v0;
      if (BT >= 2) {
        float v1 = x1[c];
        s1 += v1 * qf;
        xs1 += v1;
      }
      if (BT >= 4) {
        float v2 = x2[c];
        float v3 = x3[c];
        s2 += v2 * qf;
        xs2 += v2;
        s3 += v3 * qf;
        xs3 += v3;
      }
    }
    if (lpg > 1) {
      for (int off = 1; off < lpg; off <<= 1) {
        s0 += simd_shuffle_xor(s0, (uint)off);
        xs0 += simd_shuffle_xor(xs0, (uint)off);
        if (BT >= 2) {
          s1 += simd_shuffle_xor(s1, (uint)off);
          xs1 += simd_shuffle_xor(xs1, (uint)off);
        }
        if (BT >= 4) {
          s2 += simd_shuffle_xor(s2, (uint)off);
          xs2 += simd_shuffle_xor(xs2, (uint)off);
          s3 += simd_shuffle_xor(s3, (uint)off);
          xs3 += simd_shuffle_xor(xs3, (uint)off);
        }
      }
    }
    if (sub == 0) {
      uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
      uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
      uint32_t ssh = sbit & 31u;
      uint64_t sv = (uint64_t)rd32(sbuf, sidx, P.s_len);
      if (ssh + 16u > 32u) sv |= (uint64_t)rd32(sbuf, sidx + 1ULL, P.s_len) << 32;
      ushort sbits = (ushort)((sv >> ssh) & 0xffffu);
      uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
      uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
      uint32_t bsh = bbit & 31u;
      uint64_t bv = (uint64_t)rd32(bbuf, bidx, P.b_len);
      if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, P.b_len) << 32;
      ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
      float sc = bf2f(sbits), bi = bf2f(bbits);
      acc0 += sc * s0 + bi * xs0;
      if (BT >= 2) acc1 += sc * s1 + bi * xs1;
      if (BT >= 4) {
        acc2 += sc * s2 + bi * xs2;
        acc3 += sc * s3 + bi * xs3;
      }
    }
  }
  out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

#define DEFINE_AFFINE_BATCH_SPEC_IMPL(SFX, BITS, GROUP, BT, TAG) \
  kernel void affine_gemv_batch##TAG##_##SFX(device const uint32_t* wbuf [[buffer(0)]], \
                                      device const uint32_t* sbuf [[buffer(1)]], \
                                      device const uint32_t* bbuf [[buffer(2)]], \
                                      device const float* x0 [[buffer(3)]], \
                                      device const float* x1 [[buffer(4)]], \
                                      device const float* x2 [[buffer(5)]], \
                                      device const float* x3 [[buffer(6)]], \
                                      device float* y0 [[buffer(7)]], \
                                      device float* y1 [[buffer(8)]], \
                                      device float* y2 [[buffer(9)]], \
                                      device float* y3 [[buffer(10)]], \
                                      constant AffineParams& P [[buffer(11)]], \
                                      constant int* nt [[buffer(12)]], \
                                      uint sgid [[simdgroup_index_in_threadgroup]], \
                                      uint lane [[thread_index_in_simdgroup]], \
                                      uint tg [[threadgroup_position_in_grid]]) { \
    int m = (int)tg * 4 + (int)sgid; \
    if (m >= P.rows) return; \
    float a[4]; \
    affine_lane_spec_batch<BITS, GROUP, BT>(wbuf, sbuf, bbuf, P, (uint64_t)m, x0, x1, x2, x3, \
                                            a, (int)lane); \
    float t0 = simd_sum(a[0]); \
    float t1 = (BT >= 2) ? simd_sum(a[1]) : 0.0f; \
    float t2 = (BT >= 4) ? simd_sum(a[2]) : 0.0f; \
    float t3 = (BT >= 4) ? simd_sum(a[3]) : 0.0f; \
    if (lane == 0) { \
      int n = nt[0]; \
      y0[m] = t0; \
      if (BT >= 2 && n > 1) y1[m] = t1; \
      if (BT >= 4 && n > 2) y2[m] = t2; \
      if (BT >= 4 && n > 3) y3[m] = t3; \
    } \
  }

#define DEFINE_AFFINE_BATCH_SPEC(SFX, BITS, GROUP) \
  DEFINE_AFFINE_BATCH_SPEC_IMPL(SFX, BITS, GROUP, 2, 2) \
  DEFINE_AFFINE_BATCH_SPEC_IMPL(SFX, BITS, GROUP, 4, 4)

DEFINE_AFFINE_BATCH_SPEC(b3_g64, 3, 64)
DEFINE_AFFINE_BATCH_SPEC(b3_g128, 3, 128)
DEFINE_AFFINE_BATCH_SPEC(b4_g64, 4, 64)
DEFINE_AFFINE_BATCH_SPEC(b4_g128, 4, 128)
DEFINE_AFFINE_BATCH_SPEC(b5_g128, 5, 128)
DEFINE_AFFINE_BATCH_SPEC(b6_g64, 6, 64)
DEFINE_AFFINE_BATCH_SPEC(b8_g64, 8, 64)
DEFINE_AFFINE_BATCH_SPEC(b8_g128, 8, 128)

kernel void bf16_gemv_batch(device const uint32_t* wbuf [[buffer(0)]], \
                            device const float* x0 [[buffer(1)]], \
                            device const float* x1 [[buffer(2)]], \
                            device const float* x2 [[buffer(3)]], \
                            device const float* x3 [[buffer(4)]], \
                            device float* y0 [[buffer(5)]], \
                            device float* y1 [[buffer(6)]], \
                            device float* y2 [[buffer(7)]], \
                            device float* y3 [[buffer(8)]], \
                            constant Bf16Params& P [[buffer(9)]], \
                            constant int* nt [[buffer(10)]], \
                            uint sgid [[simdgroup_index_in_threadgroup]], \
                            uint lane [[thread_index_in_simdgroup]], \
                            uint tg [[threadgroup_position_in_grid]]) { \
  int m = (int)tg * 4 + (int)sgid; \
  if (m >= P.rows) return; \
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f; \
  uint64_t row_off = (uint64_t)m * (uint64_t)P.in_dim; \
  if ((P.in_dim & 31) == 0) { \
    int chunk = P.in_dim / 32; \
    int c0 = (int)lane * chunk; \
    uint64_t pos0 = (uint64_t)P.w_bitsh + (row_off + (uint64_t)c0) * 16ULL; \
    uint64_t widx = P.w_word + (pos0 >> 5); \
    uint32_t sh = (uint32_t)(pos0 & 31ULL); \
    uint64_t buf = (uint64_t)rd32(wbuf, widx, P.w_len) >> sh; \
    int have = 32 - (int)sh; \
    uint64_t nw = widx + 1ULL; \
    int c = c0; \
    for (int i = 0; i < chunk; ++i, ++c) { \
      if (have < 16) { \
        buf |= (uint64_t)rd32(wbuf, nw, P.w_len) << have; \
        ++nw; \
        have += 32; \
      } \
      ushort b = (ushort)(buf & 0xffffu); \
      buf >>= 16; \
      have -= 16; \
      float bf = bf2f(b); \
      a0 += bf * x0[c]; a1 += bf * x1[c]; a2 += bf * x2[c]; a3 += bf * x3[c]; \
    } \
  } else { \
    for (int c = (int)lane; c < P.in_dim; c += 32) { \
      uint64_t pos = (uint64_t)P.w_bitsh + (row_off + (uint64_t)c) * 16ULL; \
      uint64_t widx = P.w_word + (pos >> 5); \
      uint32_t sh = (uint32_t)(pos & 31ULL); \
      uint64_t v = (uint64_t)rd32(wbuf, widx, P.w_len); \
      if (sh + 16u > 32u) v |= (uint64_t)rd32(wbuf, widx + 1ULL, P.w_len) << 32; \
      ushort b = (ushort)((v >> sh) & 0xffffu); \
      float bf = bf2f(b); \
      a0 += bf * x0[c]; a1 += bf * x1[c]; a2 += bf * x2[c]; a3 += bf * x3[c]; \
    } \
  } \
  float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3); \
  if (lane == 0) { \
    int n = nt[0]; \
    y0[m] = t0; \
    if (n > 1) y1[m] = t1; \
    if (n > 2) y2[m] = t2; \
    if (n > 3) y3[m] = t3; \
  } \
}

kernel void copy_f32(device const float* src [[buffer(0)]], \
                     device float* dst [[buffer(1)]], \
                     constant int* prm [[buffer(2)]], \
                     uint gid [[thread_position_in_grid]]) { \
  int n = prm[0]; \
  if ((int)gid >= n) return; \
  dst[gid] = src[gid]; \
}

kernel void add_bcast4(device float* h [[buffer(0)]], \
                       device const float* e [[buffer(1)]], \
                       constant int* prm [[buffer(2)]], \
                       uint gid [[thread_position_in_grid]]) { \
  int d = prm[0]; \
  int hc = prm[1]; \
  if ((int)gid >= d * hc) return; \
  int i = (int)gid % d; \
  h[gid] += e[i]; \
}

#define DEFINE_AFFINE_FUSED3_SPEC(SFX, BITS, GROUP) \
  kernel void affine_gemv_fused3_##SFX(device const uint32_t* w0 [[buffer(0)]], \
                               device const uint32_t* s0 [[buffer(1)]], \
                               device const uint32_t* b0 [[buffer(2)]], \
                               device const uint32_t* w1 [[buffer(3)]], \
                               device const uint32_t* s1 [[buffer(4)]], \
                               device const uint32_t* b1 [[buffer(5)]], \
                               device const uint32_t* w2 [[buffer(6)]], \
                               device const uint32_t* s2 [[buffer(7)]], \
                               device const uint32_t* b2 [[buffer(8)]], \
                               device const float* x [[buffer(9)]], \
                               device float* y0 [[buffer(10)]], \
                               device float* y1 [[buffer(11)]], \
                               device float* y2 [[buffer(12)]], \
                               constant AffineParams* P [[buffer(13)]], \
                               uint sgid [[simdgroup_index_in_threadgroup]], \
                               uint lane [[thread_index_in_simdgroup]], \
                               uint tg [[threadgroup_position_in_grid]]) { \
    int r0 = P[0].rows; int r1 = P[1].rows; int r2 = P[2].rows; \
    int t1 = r0; int t2 = r0 + r1; int total = t2 + r2; \
    int flat = (int)tg * 4 + (int)sgid; \
    if (flat >= total) return; \
    device const uint32_t* wbuf; device const uint32_t* sbuf; device const uint32_t* bbuf; \
    device float* yout; AffineParams A; int local; \
    if (flat < t1) { wbuf=w0; sbuf=s0; bbuf=b0; yout=y0; A=P[0]; local=flat; } \
    else if (flat < t2) { wbuf=w1; sbuf=s1; bbuf=b1; yout=y1; A=P[1]; local=flat-t1; } \
    else { wbuf=w2; sbuf=s2; bbuf=b2; yout=y2; A=P[2]; local=flat-t2; } \
    float acc = affine_lane_spec<BITS, GROUP>(wbuf, sbuf, bbuf, A, (uint64_t)local, x, (int)lane); \
    float totalv = simd_sum(acc); \
    if (lane == 0) yout[local] = totalv; \
  }

DEFINE_AFFINE_FUSED3_SPEC(b3_g64, 3, 64)
DEFINE_AFFINE_FUSED3_SPEC(b3_g128, 3, 128)
DEFINE_AFFINE_FUSED3_SPEC(b4_g64, 4, 64)
DEFINE_AFFINE_FUSED3_SPEC(b4_g128, 4, 128)
DEFINE_AFFINE_FUSED3_SPEC(b5_g128, 5, 128)
DEFINE_AFFINE_FUSED3_SPEC(b6_g64, 6, 64)
DEFINE_AFFINE_FUSED3_SPEC(b8_g64, 8, 64)
DEFINE_AFFINE_FUSED3_SPEC(b8_g128, 8, 128)

kernel void silu_mul(device const float* g [[buffer(0)]],
                     device const float* u [[buffer(1)]],
                     device float* o [[buffer(2)]],
                     constant int& n [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
  if ((int)gid >= n) return;
  float x = g[gid];
  o[gid] = (x / (1.0f + exp(-x))) * u[gid];
}

struct SiluScaleParams {
  int n;
  float scale;
};

kernel void silu_scale(device const float* in [[buffer(0)]],
                       device float* o [[buffer(1)]],
                       constant SiluScaleParams& P [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
  if ((int)gid >= P.n) return;
  float x = in[gid] / P.scale;
  o[gid] = x / (1.0f + exp(-x));
}

kernel void hc_mix(device const float* up [[buffer(0)]],
                   device const float* normed [[buffer(1)]],
                   device float* out [[buffer(2)]],
                   constant int* prm [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  int d = prm[0];
  int hc = prm[1];
  if ((int)gid >= d) return;
  float acc = 0.0f;
  for (int c = 0; c < hc; ++c)
    acc += (1.0f / (1.0f + exp(-up[c * d + (int)gid]))) * normed[c * d + (int)gid];
  out[gid] = acc / (float)hc;
}

kernel void hc_inject(device const float* down [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant int* prm [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  int lowrank = prm[0];
  int hc = prm[1];
  if ((int)gid >= hc) return;
  out[gid] = 2.0f / (1.0f + exp(-down[lowrank + (int)gid] / (float)hc));
}

kernel void hc_combine(device const float* down [[buffer(0)]],
                       device const float* up [[buffer(1)]],
                       device const float* normed [[buffer(2)]],
                       device float* x [[buffer(3)]],
                       device float* inject [[buffer(4)]],
                       constant int* prm [[buffer(5)]],
                       device const float* inject_raw [[buffer(6)]],
                       uint gid [[thread_position_in_grid]]) {
  int d = prm[0];
  int hc = prm[1];
  int lowrank = prm[2];
  int has_inject = prm[3];
  if ((int)gid < d) {
    int i = (int)gid;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c)
      acc += (1.0f / (1.0f + exp(-up[c * d + i]))) * normed[c * d + i];
    x[i] = acc / (float)hc;
  } else if (has_inject != 0 && (int)gid < d + hc) {
    int c = (int)gid - d;
    float raw = (has_inject == 2) ? inject_raw[c] : down[lowrank + c];
    inject[c] = 2.0f / (1.0f + exp(-raw / (float)hc));
  }
}

kernel void inject_add(device float* h [[buffer(0)]],
                       device const float* y [[buffer(1)]],
                       device const float* inj [[buffer(2)]],
                       constant int* prm [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  int d = prm[0];
  int hc = prm[1];
  if ((int)gid >= d * hc) return;
  int c = (int)gid / d;
  h[gid] += y[(int)gid - c * d] * inj[c];
}

kernel void affine_gemv_fused3(device const uint32_t* w0 [[buffer(0)]],
                               device const uint32_t* s0 [[buffer(1)]],
                               device const uint32_t* b0 [[buffer(2)]],
                               device const uint32_t* w1 [[buffer(3)]],
                               device const uint32_t* s1 [[buffer(4)]],
                               device const uint32_t* b1 [[buffer(5)]],
                               device const uint32_t* w2 [[buffer(6)]],
                               device const uint32_t* s2 [[buffer(7)]],
                               device const uint32_t* b2 [[buffer(8)]],
                               device const float* x [[buffer(9)]],
                               device float* y0 [[buffer(10)]],
                               device float* y1 [[buffer(11)]],
                               device float* y2 [[buffer(12)]],
                               constant AffineParams* P [[buffer(13)]],
                               uint sgid [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint tg [[threadgroup_position_in_grid]]) {
  int r0 = P[0].rows;
  int r1 = P[1].rows;
  int r2 = P[2].rows;
  int t1 = r0;
  int t2 = r0 + r1;
  int total = t2 + r2;
  int flat = (int)tg * 4 + (int)sgid;
  if (flat >= total) return;
  device const uint32_t* wbuf;
  device const uint32_t* sbuf;
  device const uint32_t* bbuf;
  device float* yout;
  AffineParams A;
  int local;
  if (flat < t1) {
    wbuf = w0; sbuf = s0; bbuf = b0; yout = y0; A = P[0]; local = flat;
  } else if (flat < t2) {
    wbuf = w1; sbuf = s1; bbuf = b1; yout = y1; A = P[1]; local = flat - t1;
  } else {
    wbuf = w2; sbuf = s2; bbuf = b2; yout = y2; A = P[2]; local = flat - t2;
  }
  uint64_t wbase = A.w_word + (uint64_t)local * (uint64_t)A.words;
  uint64_t sbase = A.s_word + ((uint64_t)A.s_bitsh + (uint64_t)local * (uint64_t)A.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)A.s_bitsh + (uint64_t)local * (uint64_t)A.groups * 16ULL) & 31ULL);
  uint64_t bbase = A.b_word + ((uint64_t)A.b_bitsh + (uint64_t)local * (uint64_t)A.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)A.b_bitsh + (uint64_t)local * (uint64_t)A.groups * 16ULL) & 31ULL);
  uint32_t mask = (1u << (uint32_t)A.bits) - 1u;
  float acc = 0.0f;
  for (int g = (int)lane; g < A.groups; g += 32) {
    float s = 0.0f;
    float xs = 0.0f;
    int c0 = g * A.group;
    for (int i = 0; i < A.group; ++i) {
      int c = c0 + i;
      uint32_t pos = (uint32_t)A.w_bitsh + (uint32_t)c * (uint32_t)A.bits;
      uint32_t wi = pos >> 5;
      uint32_t sh = pos & 31u;
      uint64_t idx = wbase + (uint64_t)wi;
      uint64_t v = (uint64_t)rd32(wbuf, idx, A.w_len);
      if (sh + (uint32_t)A.bits > 32u)
        v |= (uint64_t)rd32(wbuf, idx + 1ULL, A.w_len) << 32;
      uint32_t q = (uint32_t)((v >> sh) & (uint64_t)mask);
      float xv = x[c];
      s += xv * (float)q;
      xs += xv;
    }
    uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
    uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
    uint32_t ssh = sbit & 31u;
    uint64_t sv = (uint64_t)rd32(sbuf, sidx, A.s_len);
    if (ssh + 16u > 32u) sv |= (uint64_t)rd32(sbuf, sidx + 1ULL, A.s_len) << 32;
    ushort sbits = (ushort)((sv >> ssh) & 0xffffu);
    uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
    uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
    uint32_t bsh = bbit & 31u;
    uint64_t bv = (uint64_t)rd32(bbuf, bidx, A.b_len);
    if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, A.b_len) << 32;
    ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
    acc += bf2f(sbits) * s + bf2f(bbits) * xs;
  }
  float totalv = simd_sum(acc);
  if (lane == 0) yout[local] = totalv;
}

kernel void gdn_conv(device const float* qkv [[buffer(0)]],
                     device float* state [[buffer(1)]],
                     device const float* cw [[buffer(2)]],
                     device float* out [[buffer(3)]],
                     constant int* prm [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
  int conv_dim = prm[0];
  int k = prm[1];
  if ((int)gid >= conv_dim) return;
  int ch = (int)gid;
  float sum = 0.0f;
  for (int j = 0; j < k; ++j) {
    float xv = (j < k - 1) ? state[j * conv_dim + ch] : qkv[ch];
    sum += cw[ch * k + j] * xv;
  }
  out[ch] = sum / (1.0f + exp(-sum));
  for (int j = 0; j < k - 2; ++j) state[j * conv_dim + ch] = state[(j + 1) * conv_dim + ch];
  state[(k - 2) * conv_dim + ch] = qkv[ch];
}

kernel void gdn_norm_qk(device const float* conv_out [[buffer(0)]],
                        device float* qout [[buffer(1)]],
                        device float* kout [[buffer(2)]],
                        constant int* prm [[buffer(3)]],
                        constant float* fprm [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int kThreads = 128;
  int nk = prm[0];
  int dk = prm[1];
  int key_dim = prm[2];
  float inv_scale = fprm[0];
  float rms_eps = fprm[1];
  int gid = (int)tg;
  if (gid >= 2 * nk) return;
  bool is_k = gid >= nk;
  int h = is_k ? gid - nk : gid;
  int src_off = is_k ? key_dim : 0;
  threadgroup float sbuf[4];
  float ss = 0.0f;
  for (int i = (int)tid; i < dk; i += kThreads) {
    float v = conv_out[src_off + h * dk + i];
    ss += v * v;
  }
  float ssum = simd_sum(ss);
  if (lane == 0) sbuf[sgid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float scale = is_k ? inv_scale : inv_scale * inv_scale;
  float r = scale / sqrt(tot / (float)dk + rms_eps);
  device float* dst = is_k ? kout : qout;
  for (int i = (int)tid; i < dk; i += kThreads)
    dst[h * dk + i] = conv_out[src_off + h * dk + i] * r;
}

kernel void gdn_gates(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device const float* alog [[buffer(2)]],
                      device const float* dtb [[buffer(3)]],
                      device float* g [[buffer(4)]],
                      device float* beta [[buffer(5)]],
                      constant int& nv [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
  if ((int)gid >= nv) return;
  beta[gid] = 1.0f / (1.0f + exp(-b[gid]));
  float x = a[gid] + dtb[gid];
  float sp = x > 20.0f ? x : (x < -20.0f ? exp(x) : log(1.0f + exp(x)));
  g[gid] = exp(-exp(alog[gid]) * sp);
}

kernel void gdn_step(device const float* q [[buffer(0)]],
                     device const float* k [[buffer(1)]],
                     device const float* conv_out [[buffer(2)]],
                     device const float* g [[buffer(3)]],
                     device const float* beta [[buffer(4)]],
                     device float* state [[buffer(5)]],
                     device float* y [[buffer(6)]],
                     constant int* prm [[buffer(7)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint sgid [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  int nk = prm[0];
  int nv = prm[1];
  int dk = prm[2];
  int dv = prm[3];
  int v_off = prm[4];
  int row_id = (int)tg * 4 + (int)sgid;
  if (row_id >= nv * dv) return;
  int hv = row_id / dv;
  int dvv = row_id - hv * dv;
  int repeat = nv / nk;
  int kh = hv / repeat;
  device float* row = state + ((uint64_t)hv * dv + dvv) * dk;
  const device float* kp = k + kh * dk;
  const device float* qp = q + kh * dk;
  float gs = g[hv];
  float bt = beta[hv];
  float vval = conv_out[v_off + hv * dv + dvv];
  if (dk == 128) {
    device float4* row4 = (device float4*)row;
    const device float4* kp4 = (const device float4*)kp;
    const device float4* qp4 = (const device float4*)qp;
    float4 r = row4[lane] * gs;
    float4 k4 = kp4[lane];
    float kv = simd_sum(dot(r, k4));
    float delta = (vval - kv) * bt;
    r += k4 * delta;
    row4[lane] = r;
    float yy = simd_sum(dot(r, qp4[lane]));
    if (lane == 0) y[row_id] = yy;
    return;
  }
  float kv = 0.0f;
  for (int i = (int)lane; i < dk; i += 32) {
    float r = row[i] * gs;
    row[i] = r;
    kv += r * kp[i];
  }
  kv = simd_sum(kv);
  float delta = (vval - kv) * bt;
  float yy = 0.0f;
  for (int i = (int)lane; i < dk; i += 32) {
    float r = row[i] + kp[i] * delta;
    row[i] = r;
    yy += r * qp[i];
  }
  yy = simd_sum(yy);
  if (lane == 0) y[row_id] = yy;
}

kernel void gdn_out_norm(device const float* y [[buffer(0)]],
                         device const float* z [[buffer(1)]],
                         device const float* nw [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant int* prm [[buffer(4)]],
                         constant float* fprm [[buffer(5)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int kThreads = 128;
  int nv = prm[0];
  int dv = prm[1];
  float eps = fprm[0];
  int h = (int)tg;
  if (h >= nv) return;
  threadgroup float sbuf[4];
  float ss = 0.0f;
  for (int i = (int)tid; i < dv; i += kThreads) {
    float v = y[h * dv + i];
    ss += v * v;
  }
  float ssum = simd_sum(ss);
  if (lane == 0) sbuf[sgid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float r = 1.0f / sqrt(tot / (float)dv + eps);
  for (int i = (int)tid; i < dv; i += kThreads) {
    float v = y[h * dv + i] * r * nw[i];
    out[h * dv + i] = v / (1.0f + exp(-z[h * dv + i]));
  }
}

static inline void rope_inplace(thread float* tmp, int hd, int rd, int pos, float base) {
  int hf = rd / 2;
  for (int i = 0; i < hf; ++i) {
    float inv = pow(base, -(2.0f * (float)i) / (float)rd);
    float ang = (float)pos * inv;
    float c = cos(ang);
    float s = sin(ang);
    float x1 = tmp[i];
    float x2 = tmp[i + hf];
    tmp[i] = x1 * c - x2 * s;
    tmp[i + hf] = x1 * s + x2 * c;
  }
  (void)hd;
}
)MSL";

const char* kMslSourceBatch8 = R"MSL(
template <int BITS, int GROUP>
static inline void affine_lane_spec_batch8(device const uint32_t* wbuf,
                                           device const uint32_t* sbuf,
                                           device const uint32_t* bbuf, AffineParams P,
                                           uint64_t row_idx,
                                           device const float* x0, device const float* x1,
                                           device const float* x2, device const float* x3,
                                           device const float* x4, device const float* x5,
                                           device const float* x6, device const float* x7,
                                           float out[8], int lane) {
  uint64_t wbase = P.w_word + row_idx * (uint64_t)P.words;
  uint64_t sbase = P.s_word + ((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int sshift0 = (int)(((uint64_t)P.s_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  uint64_t bbase = P.b_word + ((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) / 32ULL;
  int bshift0 = (int)(((uint64_t)P.b_bitsh + row_idx * (uint64_t)P.groups * 16ULL) & 31ULL);
  int lpg = P.lpg;
  int npass = 32 / lpg;
  int k = lane / lpg;
  int sub = lane - k * lpg;
  int chunk = GROUP / lpg;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int g = k; g < P.groups; g += npass) {
    int c0 = g * GROUP + sub * chunk;
    uint32_t p0 = (uint32_t)P.w_bitsh + (uint32_t)c0 * (uint32_t)BITS;
    uint32_t wi = p0 >> 5;
    uint32_t sh = p0 & 31u;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float xs0 = 0, xs1 = 0, xs2 = 0, xs3 = 0, xs4 = 0, xs5 = 0, xs6 = 0, xs7 = 0;
    if (BITS == 8 && (chunk & 3) == 0 && (sh & 7u) == 0u) {
      uint64_t widx = wbase + (uint64_t)wi;
      for (int i = 0; i < chunk; i += 4, ++widx) {
        uint32_t w = ld_u32_sh(wbuf, widx, sh, P.w_len);
        float4 qv = float4((float)(w & 0xffu), (float)((w >> 8) & 0xffu),
                           (float)((w >> 16) & 0xffu), (float)(w >> 24));
        int ci = c0 + i;
        #define ACC8_PG_B8(K) { \
          float4 v = *((device const float4*)(x##K + ci)); \
          s##K += dot(v, qv); xs##K += v.x+v.y+v.z+v.w; \
        }
        ACC8_PG_B8(0) ACC8_PG_B8(1) ACC8_PG_B8(2) ACC8_PG_B8(3)
        ACC8_PG_B8(4) ACC8_PG_B8(5) ACC8_PG_B8(6) ACC8_PG_B8(7)
        #undef ACC8_PG_B8
      }
    } else if (BITS == 4 && (chunk & 7) == 0 && (sh & 3u) == 0u) {
      uint64_t widx = wbase + (uint64_t)wi;
      for (int i = 0; i < chunk; i += 8, ++widx) {
        uint32_t w = ld_u32_sh(wbuf, widx, sh, P.w_len);
        float4 q0 = float4((float)(w & 0xfu), (float)((w >> 4) & 0xfu),
                           (float)((w >> 8) & 0xfu), (float)((w >> 12) & 0xfu));
        float4 q1 = float4((float)((w >> 16) & 0xfu), (float)((w >> 20) & 0xfu),
                           (float)((w >> 24) & 0xfu), (float)(w >> 28));
        int ci = c0 + i;
        #define ACC8_PG_B4(K) { \
          float4 va = *((device const float4*)(x##K + ci)); \
          float4 vb = *((device const float4*)(x##K + ci + 4)); \
          s##K += dot(va, q0) + dot(vb, q1); \
          xs##K += (va.x+va.y+va.z+va.w) + (vb.x+vb.y+vb.z+vb.w); \
        }
        ACC8_PG_B4(0) ACC8_PG_B4(1) ACC8_PG_B4(2) ACC8_PG_B4(3)
        ACC8_PG_B4(4) ACC8_PG_B4(5) ACC8_PG_B4(6) ACC8_PG_B4(7)
        #undef ACC8_PG_B4
      }
    } else if (BITS == 6 && (chunk & 3) == 0 && (sh & 7u) == 0u) {
      for (int i = 0; i < chunk; i += 4) {
        uint32_t pi = p0 + (uint32_t)i * 6u;
        uint32_t w = ld_u32_sh(wbuf, wbase + (uint64_t)(pi >> 5), pi & 31u, P.w_len);
        float4 qv = float4((float)(w & 0x3fu), (float)((w >> 6) & 0x3fu),
                           (float)((w >> 12) & 0x3fu), (float)((w >> 18) & 0x3fu));
        int ci = c0 + i;
        #define ACC8_PG_B6(K) { \
          float4 v = *((device const float4*)(x##K + ci)); \
          s##K += dot(v, qv); xs##K += v.x+v.y+v.z+v.w; \
        }
        ACC8_PG_B6(0) ACC8_PG_B6(1) ACC8_PG_B6(2) ACC8_PG_B6(3)
        ACC8_PG_B6(4) ACC8_PG_B6(5) ACC8_PG_B6(6) ACC8_PG_B6(7)
        #undef ACC8_PG_B6
      }
    } else {
      uint64_t buf = (uint64_t)rd32(wbuf, wbase + (uint64_t)wi, P.w_len) >> sh;
      int have = 32 - (int)sh;
      uint32_t nwi = wi + 1u;
      int c = c0;
      for (int i = 0; i < chunk; ++i, ++c) {
        if (have < BITS) {
          buf |= (uint64_t)rd32(wbuf, wbase + (uint64_t)nwi, P.w_len) << have;
          ++nwi;
          have += 32;
        }
        uint32_t q = (uint32_t)(buf & (uint64_t)((1u << BITS) - 1u));
        buf >>= BITS;
        have -= BITS;
        float qf = (float)q;
        float v0 = x0[c]; s0 += v0 * qf; xs0 += v0;
        float v1 = x1[c]; s1 += v1 * qf; xs1 += v1;
        float v2 = x2[c]; s2 += v2 * qf; xs2 += v2;
        float v3 = x3[c]; s3 += v3 * qf; xs3 += v3;
        float v4 = x4[c]; s4 += v4 * qf; xs4 += v4;
        float v5 = x5[c]; s5 += v5 * qf; xs5 += v5;
        float v6 = x6[c]; s6 += v6 * qf; xs6 += v6;
        float v7 = x7[c]; s7 += v7 * qf; xs7 += v7;
      }
    }
    if (lpg > 1) {
      for (int off = 1; off < lpg; off <<= 1) {
        s0 += simd_shuffle_xor(s0, (uint)off); xs0 += simd_shuffle_xor(xs0, (uint)off);
        s1 += simd_shuffle_xor(s1, (uint)off); xs1 += simd_shuffle_xor(xs1, (uint)off);
        s2 += simd_shuffle_xor(s2, (uint)off); xs2 += simd_shuffle_xor(xs2, (uint)off);
        s3 += simd_shuffle_xor(s3, (uint)off); xs3 += simd_shuffle_xor(xs3, (uint)off);
        s4 += simd_shuffle_xor(s4, (uint)off); xs4 += simd_shuffle_xor(xs4, (uint)off);
        s5 += simd_shuffle_xor(s5, (uint)off); xs5 += simd_shuffle_xor(xs5, (uint)off);
        s6 += simd_shuffle_xor(s6, (uint)off); xs6 += simd_shuffle_xor(xs6, (uint)off);
        s7 += simd_shuffle_xor(s7, (uint)off); xs7 += simd_shuffle_xor(xs7, (uint)off);
      }
    }
    if (sub == 0) {
      uint32_t sbit = (uint32_t)sshift0 + (uint32_t)g * 16u;
      uint64_t sidx = sbase + (uint64_t)(sbit >> 5);
      uint32_t ssh = sbit & 31u;
      uint64_t sv = (uint64_t)rd32(sbuf, sidx, P.s_len);
      if (ssh + 16u > 32u) sv |= (uint64_t)rd32(sbuf, sidx + 1ULL, P.s_len) << 32;
      ushort sbits = (ushort)((sv >> ssh) & 0xffffu);
      uint32_t bbit = (uint32_t)bshift0 + (uint32_t)g * 16u;
      uint64_t bidx = bbase + (uint64_t)(bbit >> 5);
      uint32_t bsh = bbit & 31u;
      uint64_t bv = (uint64_t)rd32(bbuf, bidx, P.b_len);
      if (bsh + 16u > 32u) bv |= (uint64_t)rd32(bbuf, bidx + 1ULL, P.b_len) << 32;
      ushort bbits = (ushort)((bv >> bsh) & 0xffffu);
      float sc = bf2f(sbits), bi = bf2f(bbits);
      a0 += sc * s0 + bi * xs0; a1 += sc * s1 + bi * xs1;
      a2 += sc * s2 + bi * xs2; a3 += sc * s3 + bi * xs3;
      a4 += sc * s4 + bi * xs4; a5 += sc * s5 + bi * xs5;
      a6 += sc * s6 + bi * xs6; a7 += sc * s7 + bi * xs7;
    }
  }
  out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
  out[4] = a4; out[5] = a5; out[6] = a6; out[7] = a7;
}

#define DEFINE_AFFINE_BATCH8_SPEC(SFX, BITS, GROUP) \
  kernel void affine_gemv_batch8_##SFX(device const uint32_t* wbuf [[buffer(0)]], \
                                       device const uint32_t* sbuf [[buffer(1)]], \
                                       device const uint32_t* bbuf [[buffer(2)]], \
                                       device const float* x0 [[buffer(3)]], \
                                       device const float* x1 [[buffer(4)]], \
                                       device const float* x2 [[buffer(5)]], \
                                       device const float* x3 [[buffer(6)]], \
                                       device const float* x4 [[buffer(7)]], \
                                       device const float* x5 [[buffer(8)]], \
                                       device const float* x6 [[buffer(9)]], \
                                       device const float* x7 [[buffer(10)]], \
                                       device float* y0 [[buffer(11)]], \
                                       device float* y1 [[buffer(12)]], \
                                       device float* y2 [[buffer(13)]], \
                                       device float* y3 [[buffer(14)]], \
                                       device float* y4 [[buffer(15)]], \
                                       device float* y5 [[buffer(16)]], \
                                       device float* y6 [[buffer(17)]], \
                                       device float* y7 [[buffer(18)]], \
                                       constant AffineParams& P [[buffer(19)]], \
                                       constant int* nt [[buffer(20)]], \
                                       uint sgid [[simdgroup_index_in_threadgroup]], \
                                       uint lane [[thread_index_in_simdgroup]], \
                                       uint tg [[threadgroup_position_in_grid]]) { \
    int m = (int)tg * 4 + (int)sgid; \
    if (m >= P.rows) return; \
    float a[8]; \
    affine_lane_spec_batch8<BITS, GROUP>(wbuf, sbuf, bbuf, P, (uint64_t)m, \
                                         x0, x1, x2, x3, x4, x5, x6, x7, a, (int)lane); \
    float t0 = simd_sum(a[0]); float t1 = simd_sum(a[1]); \
    float t2 = simd_sum(a[2]); float t3 = simd_sum(a[3]); \
    float t4 = simd_sum(a[4]); float t5 = simd_sum(a[5]); \
    float t6 = simd_sum(a[6]); float t7 = simd_sum(a[7]); \
    if (lane == 0) { \
      int n = nt[0]; \
      y0[m] = t0; \
      if (n > 1) y1[m] = t1; if (n > 2) y2[m] = t2; if (n > 3) y3[m] = t3; \
      if (n > 4) y4[m] = t4; if (n > 5) y5[m] = t5; if (n > 6) y6[m] = t6; \
      if (n > 7) y7[m] = t7; \
    } \
  }

DEFINE_AFFINE_BATCH8_SPEC(b3_g64, 3, 64)
DEFINE_AFFINE_BATCH8_SPEC(b3_g128, 3, 128)
DEFINE_AFFINE_BATCH8_SPEC(b4_g64, 4, 64)
DEFINE_AFFINE_BATCH8_SPEC(b4_g128, 4, 128)
DEFINE_AFFINE_BATCH8_SPEC(b5_g128, 5, 128)
DEFINE_AFFINE_BATCH8_SPEC(b6_g64, 6, 64)
DEFINE_AFFINE_BATCH8_SPEC(b8_g64, 8, 64)
DEFINE_AFFINE_BATCH8_SPEC(b8_g128, 8, 128)

kernel void bf16_gemv_batch8(device const uint32_t* wbuf [[buffer(0)]],
                             device const float* x0 [[buffer(1)]],
                             device const float* x1 [[buffer(2)]],
                             device const float* x2 [[buffer(3)]],
                             device const float* x3 [[buffer(4)]],
                             device const float* x4 [[buffer(5)]],
                             device const float* x5 [[buffer(6)]],
                             device const float* x6 [[buffer(7)]],
                             device const float* x7 [[buffer(8)]],
                             device float* y0 [[buffer(9)]],
                             device float* y1 [[buffer(10)]],
                             device float* y2 [[buffer(11)]],
                             device float* y3 [[buffer(12)]],
                             device float* y4 [[buffer(13)]],
                             device float* y5 [[buffer(14)]],
                             device float* y6 [[buffer(15)]],
                             device float* y7 [[buffer(16)]],
                             constant Bf16Params& P [[buffer(17)]],
                             constant int* nt [[buffer(18)]],
                             uint sgid [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint tg [[threadgroup_position_in_grid]]) {
  int m = (int)tg * 4 + (int)sgid;
  if (m >= P.rows) return;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  uint64_t row_off = (uint64_t)m * (uint64_t)P.in_dim;
  if ((P.in_dim & 31) == 0) {
    int chunk = P.in_dim / 32;
    int c0 = (int)lane * chunk;
    uint64_t pos0 = (uint64_t)P.w_bitsh + (row_off + (uint64_t)c0) * 16ULL;
    uint64_t widx = P.w_word + (pos0 >> 5);
    uint32_t sh = (uint32_t)(pos0 & 31ULL);
    uint64_t buf = (uint64_t)rd32(wbuf, widx, P.w_len) >> sh;
    int have = 32 - (int)sh;
    uint64_t nw = widx + 1ULL;
    int c = c0;
    for (int i = 0; i < chunk; ++i, ++c) {
      if (have < 16) {
        buf |= (uint64_t)rd32(wbuf, nw, P.w_len) << have;
        ++nw;
        have += 32;
      }
      ushort b = (ushort)(buf & 0xffffu);
      buf >>= 16;
      have -= 16;
      float bf = bf2f(b);
      a0 += bf * x0[c]; a1 += bf * x1[c]; a2 += bf * x2[c]; a3 += bf * x3[c];
      a4 += bf * x4[c]; a5 += bf * x5[c]; a6 += bf * x6[c]; a7 += bf * x7[c];
    }
  } else {
    for (int c = (int)lane; c < P.in_dim; c += 32) {
      uint64_t pos = (uint64_t)P.w_bitsh + (row_off + (uint64_t)c) * 16ULL;
      uint64_t widx = P.w_word + (pos >> 5);
      uint32_t sh = (uint32_t)(pos & 31ULL);
      uint64_t v = (uint64_t)rd32(wbuf, widx, P.w_len);
      if (sh + 16u > 32u) v |= (uint64_t)rd32(wbuf, widx + 1ULL, P.w_len) << 32;
      ushort b = (ushort)((v >> sh) & 0xffffu);
      float bf = bf2f(b);
      a0 += bf * x0[c]; a1 += bf * x1[c]; a2 += bf * x2[c]; a3 += bf * x3[c];
      a4 += bf * x4[c]; a5 += bf * x5[c]; a6 += bf * x6[c]; a7 += bf * x7[c];
    }
  }
  float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
  float t4 = simd_sum(a4), t5 = simd_sum(a5), t6 = simd_sum(a6), t7 = simd_sum(a7);
  if (lane == 0) {
    int n = nt[0];
    y0[m] = t0;
    if (n > 1) y1[m] = t1; if (n > 2) y2[m] = t2; if (n > 3) y3[m] = t3;
    if (n > 4) y4[m] = t4; if (n > 5) y5[m] = t5; if (n > 6) y6[m] = t6;
    if (n > 7) y7[m] = t7;
  }
}
)MSL";

const char* kMslSourceExt = R"MSL(
inline int mrope_pos(int i, int pt, int ph, int pw, int mrope) {
  if (mrope != 0) {
    if ((i % 3) == 1 && i < 33) return ph;
    if ((i % 3) == 2 && i < 30) return pw;
  }
  return pt;
}

kernel void attn_q_prep(device const float* qg [[buffer(0)]],
                        device const float* qnorm_w [[buffer(1)]],
                        device float* qout [[buffer(2)]],
                        device float* gate [[buffer(3)]],
                        constant int* prm [[buffer(4)]],
                        constant float* fprm [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int kThreads = 128;
  int n_heads = prm[0];
  int hd = prm[1];
  int rd = prm[2];
  int pos = prm[3];
  int pos_h = prm[4];
  int pos_w = prm[5];
  int mrope = prm[6];
  float base = fprm[0];
  float eps = fprm[1];
  int h = (int)tg;
  if (h >= n_heads) return;
  const device float* src = qg + h * 2 * hd;
  threadgroup float sbuf[4];
  threadgroup float tsh[256];
  float ss = 0.0f;
  for (int i = (int)tid; i < hd; i += kThreads) {
    float v = src[i];
    ss += v * v;
  }
  float ssum = simd_sum(ss);
  if (lane == 0) sbuf[sgid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float r = 1.0f / sqrt(tot / (float)hd + eps);
  for (int i = (int)tid; i < hd; i += kThreads) tsh[i] = src[i] * r * qnorm_w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int hf = rd / 2;
  for (int i = (int)tid; i < hf; i += kThreads) {
    float inv = pow(base, -(2.0f * (float)i) / (float)rd);
    float ang = (float)mrope_pos(i, pos, pos_h, pos_w, mrope) * inv;
    float c = cos(ang);
    float sn = sin(ang);
    float x1 = tsh[i];
    float x2 = tsh[i + hf];
    tsh[i] = x1 * c - x2 * sn;
    tsh[i + hf] = x1 * sn + x2 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = (int)tid; i < hd; i += kThreads) qout[h * hd + i] = tsh[i];
  for (int i = (int)tid; i < hd; i += kThreads) gate[h * hd + i] = src[hd + i];
}

kernel void attn_k_prep(device const float* kraw [[buffer(0)]],
                        device const float* vraw [[buffer(1)]],
                        device const float* knorm_w [[buffer(2)]],
                        device float* kcache [[buffer(3)]],
                        device float* vcache [[buffer(4)]],
                        constant int* prm [[buffer(5)]],
                        constant float* fprm [[buffer(6)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int kThreads = 128;
  int n_kv = prm[0];
  int hd = prm[1];
  int rd = prm[2];
  int pos = prm[3];
  int kv_dim = prm[4];
  int rope_t = prm[5];
  int rope_h = prm[6];
  int rope_w = prm[7];
  int mrope = prm[8];
  float base = fprm[0];
  float eps = fprm[1];
  int kvh = (int)tg;
  if (kvh >= n_kv) return;
  const device float* src = kraw + kvh * hd;
  threadgroup float sbuf[4];
  threadgroup float tsh[256];
  float ss = 0.0f;
  for (int i = (int)tid; i < hd; i += kThreads) {
    float v = src[i];
    ss += v * v;
  }
  float ssum = simd_sum(ss);
  if (lane == 0) sbuf[sgid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float r = 1.0f / sqrt(tot / (float)hd + eps);
  for (int i = (int)tid; i < hd; i += kThreads) tsh[i] = src[i] * r * knorm_w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int hf = rd / 2;
  for (int i = (int)tid; i < hf; i += kThreads) {
    float inv = pow(base, -(2.0f * (float)i) / (float)rd);
    float ang = (float)mrope_pos(i, rope_t, rope_h, rope_w, mrope) * inv;
    float c = cos(ang);
    float sn = sin(ang);
    float x1 = tsh[i];
    float x2 = tsh[i + hf];
    tsh[i] = x1 * c - x2 * sn;
    tsh[i + hf] = x1 * sn + x2 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* kdst = kcache + (uint64_t)pos * kv_dim + kvh * hd;
  for (int i = (int)tid; i < hd; i += kThreads) kdst[i] = tsh[i];
  device float* vdst = vcache + (uint64_t)pos * kv_dim + kvh * hd;
  for (int i = (int)tid; i < hd; i += kThreads) vdst[i] = vraw[kvh * hd + i];
}

kernel void attn_decode(device const float* q [[buffer(0)]],
                        device const float* gate [[buffer(1)]],
                        device const float* kcache [[buffer(2)]],
                        device const float* vcache [[buffer(3)]],
                        device float* scratch [[buffer(4)]],
                        device float* out [[buffer(5)]],
                        constant int* prm [[buffer(6)]],
                        constant float* fprm [[buffer(7)]],
                        uint head [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_heads = prm[0];
  int n_kv = prm[1];
  int hd = prm[2];
  int seq = prm[3];
  int sstride = prm[4];
  float scale = fprm[0];
  if ((int)head >= n_heads) return;
  int kvh = (int)head / (n_heads / n_kv);
  int kv_dim = n_kv * hd;
  const device float* qp = q + (int)head * hd;
  const device float* kb = kcache + kvh * hd;
  const device float* vb = vcache + kvh * hd;
  device float* sc = scratch + (uint64_t)(int)head * sstride;
  for (int t = (int)sgid; t < seq; t += 4) {
    const device float* kp = kb + (uint64_t)t * kv_dim;
    float s = 0.0f;
    for (int i = (int)lane; i < hd; i += 32) s += qp[i] * kp[i];
    float dot = simd_sum(s);
    if (lane == 0u) sc[t] = dot * scale;
  }
  threadgroup_barrier(mem_flags::mem_device);
  threadgroup float sm_max[4];
  threadgroup float sm_sum[4];
  float lmax = -1e30f;
  for (int t = (int)tid; t < seq; t += 128) lmax = max(lmax, sc[t]);
  float gmax = simd_max(lmax);
  if (lane == 0u) sm_max[sgid] = gmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
  float lsum = 0.0f;
  for (int t = (int)tid; t < seq; t += 128) {
    float e = exp(sc[t] - mx);
    sc[t] = e;
    lsum += e;
  }
  float gsum = simd_sum(lsum);
  if (lane == 0u) sm_sum[sgid] = gsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
  float inv_tot = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  for (int t = (int)tid; t < seq; t += 128) sc[t] *= inv_tot;
  threadgroup_barrier(mem_flags::mem_device);
  for (int dim = (int)tid; dim < hd; dim += 128) {
    float acc = 0.0f;
    for (int t = 0; t < seq; ++t) acc += sc[t] * vb[(uint64_t)t * kv_dim + dim];
    out[(int)head * hd + dim] = acc / (1.0f + exp(-gate[(int)head * hd + dim]));
  }
}

kernel void moe_top8(device const float* logits [[buffer(0)]],
                     device int* ids [[buffer(1)]],
                     device float* weights [[buffer(2)]],
                     constant int* prm [[buffer(3)]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sgid [[simdgroup_index_in_threadgroup]]) {
  if (sgid != 0) return;
  int E = prm[0];
  int topk = prm[1];
  if (topk > 16 || E > 512) return;
  float v[16];
  uint alive = 0xffffu;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    int e = (int)lane + 32 * j;
    v[j] = (e < E) ? logits[e] : -3.4e38f;
    if (e >= E) alive &= ~(1u << (uint32_t)j);
  }
  float sb[16];
  int sbi[16];
  for (int s = 0; s < topk; ++s) {
    float bv = -3.4e38f;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((alive & (1u << (uint32_t)j)) != 0u && v[j] > bv) {
        bv = v[j];
        bj = j;
      }
    }
    float gmax = simd_max(bv);
    uint cand = (bv == gmax) ? (uint)((int)lane + 32 * bj) : 0xffffffffu;
    uint gmin = simd_min(cand);
    if (cand == gmin) alive &= ~(1u << (uint32_t)bj);
    if (lane == 0) {
      sb[s] = gmax;
      sbi[s] = (int)gmin;
    }
  }
  if (lane != 0) return;
  float mx = sb[0];
  for (int s = 1; s < topk; ++s) mx = fmax(mx, sb[s]);
  float sum = 0.0f;
  for (int s = 0; s < topk; ++s) {
    sb[s] = exp(sb[s] - mx);
    sum += sb[s];
  }
  for (int s = 0; s < topk; ++s) {
    weights[s] = sb[s] / sum;
    ids[s] = sbi[s];
  }
}

kernel void moe_reduce(device const float* tmp [[buffer(0)]],
                       device const float* wj [[buffer(1)]],
                       device const float* shared_out [[buffer(2)]],
                       device const float* shared_gate [[buffer(3)]],
                       device float* out [[buffer(4)]],
                       constant int* prm [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
  int d = prm[0];
  int topk = prm[1];
  if ((int)gid >= d) return;
  float acc = 0.0f;
  for (int s = 0; s < topk; ++s) acc += wj[s] * tmp[s * d + (int)gid];
  float sg = 1.0f / (1.0f + exp(-shared_gate[0]));
  out[gid] = acc + sg * shared_out[gid];
}

kernel void ple_gate(device const float* key [[buffer(0)]],
                     device const float* query [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     constant int* prm [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
  int d = prm[0];
  int hc = prm[1];
  if ((int)gid >= hc) return;
  int base = (int)gid * d;
  float g = 0.0f;
  for (int i = 0; i < d; ++i) g += key[base + i] * query[base + i];
  g /= sqrt((float)d);
  float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrt(fmax(fabs(g), 1e-6f));
  out[gid] = 1.0f / (1.0f + exp(-sg));
}

kernel void ple_apply_conv(device const float* pgate [[buffer(0)]],
                           device const float* value [[buffer(1)]],
                           device float* state [[buffer(2)]],
                           device const float* cw [[buffer(3)]],
                           device float* h [[buffer(4)]],
                           device float* gated_out [[buffer(5)]],
                           constant int* prm [[buffer(6)]],
                           uint gid [[thread_position_in_grid]]) {
  int d = prm[0];
  int hc = prm[1];
  int K = prm[2];
  int dil = prm[3];
  int slen = prm[4];
  int hc_dim = d * hc;
  if ((int)gid >= hc_dim) return;
  int ch = (int)gid;
  int c = ch / d;
  float gated = pgate[c] * value[ch - c * d];
  gated_out[ch] = gated;
  float sum = 0.0f;
  for (int j = 0; j < K; ++j) {
    int idx = slen - (K - 1 - j) * dil;
    float xv = (idx < slen) ? state[idx * hc_dim + ch] : gated;
    sum += cw[ch * K + j] * xv;
  }
  float co = sum / (1.0f + exp(-sum));
  h[ch] += gated + co;
  for (int r = 0; r < slen - 1; ++r) state[r * hc_dim + ch] = state[(r + 1) * hc_dim + ch];
  state[(slen - 1) * hc_dim + ch] = gated;
}

kernel void qsa_q_prep(device const float* qk [[buffer(0)]],
                      device const float* qnorm_w [[buffer(1)]],
                      device float* qout [[buffer(2)]],
                      constant int* prm [[buffer(3)]],
                      constant float* fprm [[buffer(4)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_heads = prm[0];
  int hd = prm[1];
  int rd = prm[2];
  int pos = prm[3];
  int pos_h = prm[4];
  int pos_w = prm[5];
  int mrope = prm[6];
  float base = fprm[0];
  float eps = fprm[1];
  int h = (int)tg;
  if (h >= n_heads) return;
  const device float* src = qk + h * hd;
  threadgroup float sbuf[4];
  threadgroup float tsh[128];
  float ss = 0.0f;
  for (int i = (int)tid; i < hd; i += 128) { float v = src[i]; ss += v * v; }
  float ssum = simd_sum(ss);
  if (lane == 0) sbuf[sgid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float r = 1.0f / sqrt(tot / (float)hd + eps);
  for (int i = (int)tid; i < hd; i += 128) tsh[i] = src[i] * r * qnorm_w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int hf = rd / 2;
  for (int i = (int)tid; i < hf; i += 128) {
    float inv = pow(base, -(2.0f * (float)i) / (float)rd);
    float ang = (float)mrope_pos(i, pos, pos_h, pos_w, mrope) * inv;
    float c = cos(ang);
    float sn = sin(ang);
    float x1 = tsh[i];
    float x2 = tsh[i + hf];
    tsh[i] = x1 * c - x2 * sn;
    tsh[i + hf] = x1 * sn + x2 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = (int)tid; i < hd; i += 128) qout[h * hd + i] = tsh[i];
}

kernel void qsa_k_update(device const float* qk [[buffer(0)]],
                        device float* ring [[buffer(1)]],
                        device const float* knorm_w [[buffer(2)]],
                        device float* blocks [[buffer(3)]],
                        constant int* prm [[buffer(4)]],
                        constant float* fprm [[buffer(5)]],
                        uint tid [[thread_position_in_threadgroup]]) {
  int hd = prm[0];
  int pos = prm[1];
  int rd = prm[2];
  int rope_t = prm[3];
  int rope_h = prm[4];
  int rope_w = prm[5];
  int mrope = prm[6];
  float base = fprm[0];
  float eps = fprm[1];
  const device float* rawk = qk + 4 * hd;
  int slot = pos % 4;
  for (int i = (int)tid; i < hd; i += 128) ring[slot * hd + i] = rawk[i];
  threadgroup_barrier(mem_flags::mem_device);
  if (slot != 3) return;
  threadgroup float sbuf[4];
  threadgroup float tsh[128];
  float ss = 0.0f;
  for (int i = (int)tid; i < hd; i += 128) {
    float v = (ring[0 * hd + i] + ring[1 * hd + i] + ring[2 * hd + i] + ring[3 * hd + i]) * 0.25f;
    tsh[i] = v;
    ss += v * v;
  }
  float ssum = simd_sum(ss);
  if ((tid & 31) == 0) sbuf[tid / 32] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float r = 1.0f / sqrt(tot / (float)hd + eps);
  for (int i = (int)tid; i < hd; i += 128) tsh[i] = tsh[i] * r * knorm_w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int start_t = rope_t - 3;
  int start_h = rope_h - 3;
  int start_w = rope_w - 3;
  int hf = rd / 2;
  for (int i = (int)tid; i < hf; i += 128) {
    float inv = pow(base, -(2.0f * (float)i) / (float)rd);
    float ang = (float)mrope_pos(i, start_t, start_h, start_w, mrope) * inv;
    float c = cos(ang);
    float sn = sin(ang);
    float x1 = tsh[i];
    float x2 = tsh[i + hf];
    tsh[i] = x1 * c - x2 * sn;
    tsh[i + hf] = x1 * sn + x2 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int b = pos / 4;
  for (int i = (int)tid; i < hd; i += 128) blocks[b * hd + i] = tsh[i];
}

kernel void qsa_score(device const float* q [[buffer(0)]],
                      device const float* blocks [[buffer(1)]],
                      device float* scores [[buffer(2)]],
                      constant int* prm [[buffer(3)]],
                      constant float* fprm [[buffer(4)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_heads = prm[0];
  int hd = prm[1];
  int n_blocks = prm[2];
  float scale = fprm[0];
  int b = (int)tg * 4 + (int)sgid;
  if (b >= n_blocks) return;
  const device float* kb = blocks + (size_t)b * hd;
  float total = 0.0f;
  if (hd == 128) {
    float k0 = kb[lane], k1 = kb[lane + 32], k2 = kb[lane + 64], k3 = kb[lane + 96];
    for (int h = 0; h < n_heads; ++h) {
      const device float* qp = q + h * 128;
      float ss = qp[lane] * k0 + qp[lane + 32] * k1 + qp[lane + 64] * k2 + qp[lane + 96] * k3;
      float dot = simd_sum(ss);
      if (dot > 0.0f) total += dot;
    }
  } else {
    for (int h = 0; h < n_heads; ++h) {
      float ss = 0.0f;
      const device float* qp = q + h * hd;
      for (int i = (int)lane; i < hd; i += 32) ss += qp[i] * kb[i];
      float dot = simd_sum(ss);
      if (dot > 0.0f) total += dot;
    }
  }
  if (lane == 0u) scores[b] = total * scale;
}

kernel void qsa_select(device float* scores [[buffer(0)]],
                       device float* mask [[buffer(1)]],
                       constant int* prm [[buffer(2)]],
                       uint tid [[thread_position_in_threadgroup]]) {
  if (tid != 0) return;
  int n_blocks = prm[0];
  int k = prm[1];
  int pos = prm[2];
  for (int t = 0; t <= pos; ++t) mask[t] = 0.0f;
  for (int s = 0; s < k; ++s) {
    float best = -1e30f;
    int idx = -1;
    for (int i = 0; i < n_blocks; ++i) {
      if (scores[i] > best) { best = scores[i]; idx = i; }
    }
    if (idx >= 0 && idx < n_blocks) {
      for (int j = 0; j < 4; ++j) {
        int t = idx * 4 + j;
        if (t <= pos) mask[t] = 1.0f;
      }
      scores[idx] = -1e30f;
    }
  }
  int base = n_blocks * 4;
  for (int t = base; t <= pos; ++t) mask[t] = 1.0f;
}
kernel void attn_decode_masked(device const float* q [[buffer(0)]],
                             device const float* gate [[buffer(1)]],
                             device const float* kcache [[buffer(2)]],
                             device const float* vcache [[buffer(3)]],
                             device float* scratch [[buffer(4)]],
                             device float* out [[buffer(5)]],
                             device const float* mask [[buffer(6)]],
                             constant int* prm [[buffer(7)]],
                             constant float* fprm [[buffer(8)]],
                             uint head [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tgsize [[threads_per_threadgroup]]) {
  int n_heads = prm[0];
  int n_kv = prm[1];
  int hd = prm[2];
  int seq = prm[3];
  int sstride = prm[4];
  float scale = fprm[0];
  if ((int)head >= n_heads) return;
  int kvh = (int)head / (n_heads / n_kv);
  int kv_dim = n_kv * hd;
  const device float* qp = q + (int)head * hd;
  const device float* kb = kcache + kvh * hd;
  const device float* vb = vcache + kvh * hd;
  device float* sc = scratch + (uint64_t)(int)head * sstride;
  for (int t = (int)tid; t < seq; t += (int)tgsize) {
    if (mask[t] == 0.0f) { sc[t] = -1e30f; continue; }
    const device float* kp = kb + (uint64_t)t * kv_dim;
    float s = 0.0f;
    for (int i = 0; i < hd; ++i) s += qp[i] * kp[i];
    sc[t] = s * scale;
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    float mx = -1e30f;
    for (int t = 0; t < seq; ++t) if (mask[t] != 0.0f) mx = max(mx, sc[t]);
    float sum = 0.0f;
    for (int t = 0; t < seq; ++t) {
      if (mask[t] == 0.0f) { sc[t] = 0.0f; continue; }
      sc[t] = exp(sc[t] - mx);
      sum += sc[t];
    }
    for (int t = 0; t < seq; ++t) sc[t] /= sum;
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (int dim = (int)tid; dim < hd; dim += (int)tgsize) {
    float acc = 0.0f;
    for (int t = 0; t < seq; ++t) {
      if (sc[t] == 0.0f) continue;
      acc += sc[t] * vb[(uint64_t)t * kv_dim + dim];
    }
    out[(int)head * hd + dim] = acc / (1.0f + exp(-gate[(int)head * hd + dim]));
  }
}

struct Tq4Group {
  uint q[4];
  half2 sb;
};

inline float fwht32(float v, ushort lane) {
  float o;
  o = simd_shuffle_xor(v, ushort(1));  v = ((lane & 1u)  == 0u) ? (v + o) : (o - v);
  o = simd_shuffle_xor(v, ushort(2));  v = ((lane & 2u)  == 0u) ? (v + o) : (o - v);
  o = simd_shuffle_xor(v, ushort(4));  v = ((lane & 4u)  == 0u) ? (v + o) : (o - v);
  o = simd_shuffle_xor(v, ushort(8));  v = ((lane & 8u)  == 0u) ? (v + o) : (o - v);
  o = simd_shuffle_xor(v, ushort(16)); v = ((lane & 16u) == 0u) ? (v + o) : (o - v);
  return v * 0.1767766952966369f;
}

inline void tq4_store_group32(float v, ushort lane, device Tq4Group* dst) {
  float r = fwht32(v, lane);
  float mn = simd_min(r);
  float mx = simd_max(r);
  float range = mx - mn;
  half hmn = half(mn);
  half hsc = half((range > 1e-8f) ? (range / 15.0f) : 0.0f);
  float inv = (float(hsc) > 0.0f) ? (1.0f / float(hsc)) : 0.0f;
  uint q = (uint)clamp(rint((r - float(hmn)) * inv), 0.0f, 15.0f);
  uint packed = q << ((lane & 7u) * 4u);
  packed |= simd_shuffle_xor(packed, ushort(1));
  packed |= simd_shuffle_xor(packed, ushort(2));
  packed |= simd_shuffle_xor(packed, ushort(4));
  if ((lane & 7u) == 0u) dst->q[lane >> 3] = packed;
  if (lane == 0u) dst->sb = half2(hsc, hmn);
}

inline float tq4_load_lane(const device Tq4Group& grp, ushort lane) {
  uint w = grp.q[lane >> 3];
  uint q = (w >> ((lane & 7u) * 4u)) & 0xFu;
  half2 sb = grp.sb;
  return float(sb.x) * float(q) + float(sb.y);
}

kernel void attn_k_prep_tq4(device const float* kraw [[buffer(0)]],
                            device const float* vraw [[buffer(1)]],
                            device const float* knorm_w [[buffer(2)]],
                            device Tq4Group* kcache [[buffer(3)]],
                            device Tq4Group* vcache [[buffer(4)]],
                            constant int* prm [[buffer(5)]],
                            constant float* fprm [[buffer(6)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr int kThreads = 128;
  int n_kv = prm[0];
  int hd = prm[1];
  int rd = prm[2];
  int pos = prm[3];
  int rope_t = prm[5];
  int rope_h = prm[6];
  int rope_w = prm[7];
  int mrope = prm[8];
  float base = fprm[0];
  float eps = fprm[1];
  int kvh = (int)tg;
  if (kvh >= n_kv) return;
  const device float* src = kraw + kvh * hd;
  threadgroup float sbuf[4];
  threadgroup float tsh[256];
  float ss = 0.0f;
  for (int i = (int)tid; i < hd; i += kThreads) {
    float v = src[i];
    ss += v * v;
  }
  float ssum = simd_sum(ss);
  if (lane == 0) sbuf[sgid] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3];
  float r = 1.0f / sqrt(tot / (float)hd + eps);
  for (int i = (int)tid; i < hd; i += kThreads) tsh[i] = src[i] * r * knorm_w[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int hf = rd / 2;
  for (int i = (int)tid; i < hf; i += kThreads) {
    float inv = pow(base, -(2.0f * (float)i) / (float)rd);
    float ang = (float)mrope_pos(i, rope_t, rope_h, rope_w, mrope) * inv;
    float c = cos(ang);
    float sn = sin(ang);
    float x1 = tsh[i];
    float x2 = tsh[i + hf];
    tsh[i] = x1 * c - x2 * sn;
    tsh[i + hf] = x1 * sn + x2 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int n_groups = hd / 32;
  int kv_groups = n_kv * n_groups;
  device Tq4Group* kdst = kcache + (uint64_t)pos * kv_groups + kvh * n_groups;
  device Tq4Group* vdst = vcache + (uint64_t)pos * kv_groups + kvh * n_groups;
  for (int g = (int)sgid; g < n_groups; g += 4) {
    tq4_store_group32(tsh[g * 32 + (int)lane], (ushort)lane, kdst + g);
    tq4_store_group32(vraw[kvh * hd + g * 32 + (int)lane], (ushort)lane, vdst + g);
  }
}

kernel void attn_decode_tq4(device const float* q [[buffer(0)]],
                            device const float* gate [[buffer(1)]],
                            device const Tq4Group* kcache [[buffer(2)]],
                            device const Tq4Group* vcache [[buffer(3)]],
                            device float* scratch [[buffer(4)]],
                            device float* out [[buffer(5)]],
                            constant int* prm [[buffer(6)]],
                            constant float* fprm [[buffer(7)]],
                            uint head [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_heads = prm[0];
  int n_kv = prm[1];
  int hd = prm[2];
  int seq = prm[3];
  int sstride = prm[4];
  float scale = fprm[0];
  if ((int)head >= n_heads) return;
  int kvh = (int)head / (n_heads / n_kv);
  int n_groups = hd / 32;
  int kv_groups = n_kv * n_groups;
  const device float* qp = q + (int)head * hd;
  const device Tq4Group* kb = kcache + kvh * n_groups;
  const device Tq4Group* vb = vcache + kvh * n_groups;
  device float* sc = scratch + (uint64_t)(int)head * sstride;

  threadgroup float q_rot[256];
  for (int g = (int)sgid; g < n_groups; g += 4) {
    q_rot[g * 32 + (int)lane] = fwht32(qp[g * 32 + (int)lane], (ushort)lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int t = (int)sgid; t < seq; t += 4) {
    const device Tq4Group* kp = kb + (uint64_t)t * kv_groups;
    float s = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
      s += q_rot[g * 32 + (int)lane] * tq4_load_lane(kp[g], (ushort)lane);
    }
    float dot = simd_sum(s);
    if (lane == 0u) sc[t] = dot * scale;
  }
  threadgroup_barrier(mem_flags::mem_device);

  threadgroup float sm_max[4];
  threadgroup float sm_sum[4];
  float lmax = -1e30f;
  for (int t = (int)tid; t < seq; t += 128) lmax = max(lmax, sc[t]);
  float gmax = simd_max(lmax);
  if (lane == 0u) sm_max[sgid] = gmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
  float lsum = 0.0f;
  for (int t = (int)tid; t < seq; t += 128) {
    float e = exp(sc[t] - mx);
    sc[t] = e;
    lsum += e;
  }
  float gsum = simd_sum(lsum);
  if (lane == 0u) sm_sum[sgid] = gsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
  float inv_tot = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  for (int t = (int)tid; t < seq; t += 128) sc[t] *= inv_tot;
  threadgroup_barrier(mem_flags::mem_device);

  for (int g = (int)sgid; g < n_groups; g += 4) {
    float acc = 0.0f;
    for (int t = 0; t < seq; ++t) {
      float w = sc[t];
      if (w == 0.0f) continue;
      acc += w * tq4_load_lane(vb[(uint64_t)t * kv_groups + g], (ushort)lane);
    }
    float out_val = fwht32(acc, (ushort)lane);
    int dim = g * 32 + (int)lane;
    out[(int)head * hd + dim] = out_val / (1.0f + exp(-gate[(int)head * hd + dim]));
  }
}

kernel void attn_decode_masked_tq4(device const float* q [[buffer(0)]],
                                   device const float* gate [[buffer(1)]],
                                   device const Tq4Group* kcache [[buffer(2)]],
                                   device const Tq4Group* vcache [[buffer(3)]],
                                   device float* scratch [[buffer(4)]],
                                   device float* out [[buffer(5)]],
                                   device const float* mask [[buffer(6)]],
                                   constant int* prm [[buffer(7)]],
                                   constant float* fprm [[buffer(8)]],
                                   uint head [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_heads = prm[0];
  int n_kv = prm[1];
  int hd = prm[2];
  int seq = prm[3];
  int sstride = prm[4];
  float scale = fprm[0];
  if ((int)head >= n_heads) return;
  int kvh = (int)head / (n_heads / n_kv);
  int n_groups = hd / 32;
  int kv_groups = n_kv * n_groups;
  const device float* qp = q + (int)head * hd;
  const device Tq4Group* kb = kcache + kvh * n_groups;
  const device Tq4Group* vb = vcache + kvh * n_groups;
  device float* sc = scratch + (uint64_t)(int)head * sstride;

  threadgroup float q_rot[256];
  for (int g = (int)sgid; g < n_groups; g += 4) {
    q_rot[g * 32 + (int)lane] = fwht32(qp[g * 32 + (int)lane], (ushort)lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int t = (int)sgid; t < seq; t += 4) {
    if (mask[t] == 0.0f) {
      if (lane == 0u) sc[t] = -1e30f;
      continue;
    }
    const device Tq4Group* kp = kb + (uint64_t)t * kv_groups;
    float s = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
      s += q_rot[g * 32 + (int)lane] * tq4_load_lane(kp[g], (ushort)lane);
    }
    float dot = simd_sum(s);
    if (lane == 0u) sc[t] = dot * scale;
  }
  threadgroup_barrier(mem_flags::mem_device);

  threadgroup float sm_max[4];
  threadgroup float sm_sum[4];
  float lmax = -1e30f;
  for (int t = (int)tid; t < seq; t += 128) {
    if (mask[t] != 0.0f) lmax = max(lmax, sc[t]);
  }
  float gmax = simd_max(lmax);
  if (lane == 0u) sm_max[sgid] = gmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
  float lsum = 0.0f;
  for (int t = (int)tid; t < seq; t += 128) {
    float e = (mask[t] != 0.0f) ? exp(sc[t] - mx) : 0.0f;
    sc[t] = e;
    lsum += e;
  }
  float gsum = simd_sum(lsum);
  if (lane == 0u) sm_sum[sgid] = gsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
  float inv_tot = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  for (int t = (int)tid; t < seq; t += 128) sc[t] *= inv_tot;
  threadgroup_barrier(mem_flags::mem_device);

  for (int g = (int)sgid; g < n_groups; g += 4) {
    float acc = 0.0f;
    for (int t = 0; t < seq; ++t) {
      float w = sc[t];
      if (w == 0.0f) continue;
      acc += w * tq4_load_lane(vb[(uint64_t)t * kv_groups + g], (ushort)lane);
    }
    float out_val = fwht32(acc, (ushort)lane);
    int dim = g * 32 + (int)lane;
    out[(int)head * hd + dim] = out_val / (1.0f + exp(-gate[(int)head * hd + dim]));
  }
}

kernel void qsa_select_list(device const float* scores [[buffer(0)]],
                            device int* out_idx [[buffer(1)]],
                            device int* out_cnt [[buffer(2)]],
                            constant int* prm [[buffer(3)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_blocks = prm[0];
  int k = prm[1];
  int pos = prm[2];
  if (n_blocks <= 0 || k >= n_blocks) {
    int total = pos + 1;
    for (int t = (int)tid; t < total; t += 128) out_idx[t] = t;
    if (tid == 0u) out_cnt[0] = total;
    return;
  }
  threadgroup float s_min[4];
  threadgroup float s_max[4];
  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint eq_cnt;
  threadgroup atomic_uint emit_cnt;
  threadgroup int tg_cb;
  threadgroup int tg_need;

  float lmin = 1e30f;
  float lmax = -1e30f;
  for (int i = (int)tid; i < n_blocks; i += 128) {
    float v = scores[i];
    lmin = min(lmin, v);
    lmax = max(lmax, v);
  }
  float gmin = simd_min(lmin);
  float gmax = simd_max(lmax);
  if (lane == 0u) { s_min[sgid] = gmin; s_max[sgid] = gmax; }
  for (int b = (int)tid; b < 256; b += 128) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float mn = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));
  float mx = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
  float scale = (mx > mn) ? (255.0f / (mx - mn)) : 0.0f;

  for (int i = (int)tid; i < n_blocks; i += 128) {
    int b = clamp((int)((scores[i] - mn) * scale), 0, 255);
    atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint above = 0u;
    int cb = 0;
    for (int b = 255; b >= 0; --b) {
      uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
      if (above + h >= (uint)k) { cb = b; break; }
      above += h;
    }
    tg_cb = cb;
    tg_need = k - (int)above;
    atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed);
    atomic_store_explicit(&emit_cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int cb = tg_cb;
  uint need = (uint)max(0, tg_need);
  for (int i = (int)tid; i < n_blocks; i += 128) {
    int b = clamp((int)((scores[i] - mn) * scale), 0, 255);
    bool take = (b > cb);
    if (!take && b == cb) {
      take = (atomic_fetch_add_explicit(&eq_cnt, 1u, memory_order_relaxed) < need);
    }
    if (take) {
      int base = i * 4;
      int valid = min(4, pos + 1 - base);
      if (valid > 0) {
        uint dst = atomic_fetch_add_explicit(&emit_cnt, (uint)valid, memory_order_relaxed);
        for (int j = 0; j < valid; ++j) out_idx[dst + (uint)j] = base + j;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int m = (int)atomic_load_explicit(&emit_cnt, memory_order_relaxed);
    for (int t = n_blocks * 4; t <= pos; ++t) out_idx[m++] = t;
    out_cnt[0] = m;
  }
}

kernel void attn_decode_sparse(device const float* q [[buffer(0)]],
                               device const float* gate [[buffer(1)]],
                               device const float* kcache [[buffer(2)]],
                               device const float* vcache [[buffer(3)]],
                               device float* scratch [[buffer(4)]],
                               device float* out [[buffer(5)]],
                               device const int* idx_list [[buffer(6)]],
                               device const int* idx_cnt [[buffer(7)]],
                               constant int* prm [[buffer(8)]],
                               constant float* fprm [[buffer(9)]],
                               uint head [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_heads = prm[0];
  int n_kv = prm[1];
  int hd = prm[2];
  int sstride = prm[3];
  float scale = fprm[0];
  if ((int)head >= n_heads) return;
  int m = idx_cnt[0];
  if (m > sstride) m = sstride;
  int kvh = (int)head / (n_heads / n_kv);
  int kv_dim = n_kv * hd;
  const device float* qp = q + (int)head * hd;
  const device float* kb = kcache + kvh * hd;
  const device float* vb = vcache + kvh * hd;
  device float* sc = scratch + (uint64_t)(int)head * sstride;

  for (int j = (int)sgid; j < m; j += 4) {
    int t = idx_list[j];
    const device float* kp = kb + (uint64_t)t * kv_dim;
    float s = 0.0f;
    for (int i = (int)lane; i < hd; i += 32) s += qp[i] * kp[i];
    float dot = simd_sum(s);
    if (lane == 0u) sc[j] = dot * scale;
  }
  threadgroup_barrier(mem_flags::mem_device);

  threadgroup float sm_max[4];
  threadgroup float sm_sum[4];
  float lmax = -1e30f;
  for (int j = (int)tid; j < m; j += 128) lmax = max(lmax, sc[j]);
  float gmax = simd_max(lmax);
  if (lane == 0u) sm_max[sgid] = gmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
  float lsum = 0.0f;
  for (int j = (int)tid; j < m; j += 128) {
    float e = exp(sc[j] - mx);
    sc[j] = e;
    lsum += e;
  }
  float gsum = simd_sum(lsum);
  if (lane == 0u) sm_sum[sgid] = gsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
  float inv_tot = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  for (int j = (int)tid; j < m; j += 128) sc[j] *= inv_tot;
  threadgroup_barrier(mem_flags::mem_device);

  for (int dim = (int)tid; dim < hd; dim += 128) {
    float acc = 0.0f;
    for (int j = 0; j < m; ++j) {
      int t = idx_list[j];
      acc += sc[j] * vb[(uint64_t)t * kv_dim + dim];
    }
    out[(int)head * hd + dim] = acc / (1.0f + exp(-gate[(int)head * hd + dim]));
  }
}

kernel void attn_decode_sparse_tq4(device const float* q [[buffer(0)]],
                                   device const float* gate [[buffer(1)]],
                                   device const Tq4Group* kcache [[buffer(2)]],
                                   device const Tq4Group* vcache [[buffer(3)]],
                                   device float* scratch [[buffer(4)]],
                                   device float* out [[buffer(5)]],
                                   device const int* idx_list [[buffer(6)]],
                                   device const int* idx_cnt [[buffer(7)]],
                                   constant int* prm [[buffer(8)]],
                                   constant float* fprm [[buffer(9)]],
                                   uint head [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sgid [[simdgroup_index_in_threadgroup]]) {
  int n_heads = prm[0];
  int n_kv = prm[1];
  int hd = prm[2];
  int sstride = prm[3];
  float scale = fprm[0];
  if ((int)head >= n_heads) return;
  int m = idx_cnt[0];
  if (m > sstride) m = sstride;
  int kvh = (int)head / (n_heads / n_kv);
  int n_groups = hd / 32;
  int kv_groups = n_kv * n_groups;
  const device float* qp = q + (int)head * hd;
  const device Tq4Group* kb = kcache + kvh * n_groups;
  const device Tq4Group* vb = vcache + kvh * n_groups;
  device float* sc = scratch + (uint64_t)(int)head * sstride;

  threadgroup float q_rot[256];
  for (int g = (int)sgid; g < n_groups; g += 4) {
    q_rot[g * 32 + (int)lane] = fwht32(qp[g * 32 + (int)lane], (ushort)lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int j = (int)sgid; j < m; j += 4) {
    int t = idx_list[j];
    const device Tq4Group* kp = kb + (uint64_t)t * kv_groups;
    float s = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
      s += q_rot[g * 32 + (int)lane] * tq4_load_lane(kp[g], (ushort)lane);
    }
    float dot = simd_sum(s);
    if (lane == 0u) sc[j] = dot * scale;
  }
  threadgroup_barrier(mem_flags::mem_device);

  threadgroup float sm_max[4];
  threadgroup float sm_sum[4];
  float lmax = -1e30f;
  for (int j = (int)tid; j < m; j += 128) lmax = max(lmax, sc[j]);
  float gmax = simd_max(lmax);
  if (lane == 0u) sm_max[sgid] = gmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = max(max(sm_max[0], sm_max[1]), max(sm_max[2], sm_max[3]));
  float lsum = 0.0f;
  for (int j = (int)tid; j < m; j += 128) {
    float e = exp(sc[j] - mx);
    sc[j] = e;
    lsum += e;
  }
  float gsum = simd_sum(lsum);
  if (lane == 0u) sm_sum[sgid] = gsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sm_sum[0] + sm_sum[1] + sm_sum[2] + sm_sum[3];
  float inv_tot = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
  for (int j = (int)tid; j < m; j += 128) sc[j] *= inv_tot;
  threadgroup_barrier(mem_flags::mem_device);

  for (int g = (int)sgid; g < n_groups; g += 4) {
    float acc = 0.0f;
    for (int j = 0; j < m; ++j) {
      int t = idx_list[j];
      acc += sc[j] * tq4_load_lane(vb[(uint64_t)t * kv_groups + g], (ushort)lane);
    }
    float out_val = fwht32(acc, (ushort)lane);
    int dim = g * 32 + (int)lane;
    out[(int)head * hd + dim] = out_val / (1.0f + exp(-gate[(int)head * hd + dim]));
  }
}
)MSL";

struct AffineParams {
  uint64_t w_word, s_word, b_word;
  uint64_t w_len, s_len, b_len;
  int32_t w_bitsh, s_bitsh, b_bitsh;
  int32_t rows, in_dim, words, groups, bits, group;
  int32_t lpg;
};
struct Bf16Params {
  uint64_t w_word, w_len;
  int32_t w_bitsh, rows, in_dim;
};
struct NormParams {
  int32_t n, group;
  float eps;
  int32_t has_w;
  int32_t has_inject;
};
struct SiluScaleParams {
  int32_t n;
  float scale;
};
struct ExpertParams {
  uint64_t w_word, s_word, b_word;
  uint64_t w_len, s_len, b_len;
  int32_t w_bitsh, s_bitsh, b_bitsh;
  int32_t rows, slots, in_dim, words, groups, bits, group;
  int32_t x_slot_stride;
  int32_t lpg;
};

}  // namespace

struct MetalOps::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLResidencySet> residency = nil;
  id<MTLComputePipelineState> p_affine = nil, p_bf16 = nil, p_norm = nil, p_expert = nil, p_affine_fused3 = nil;
  id<MTLComputePipelineState> p_affine_fused3_spec[8] = {};
  id<MTLComputePipelineState> p_affine_coop = nil, p_bf16_coop = nil, p_expert_coop = nil;
  id<MTLComputePipelineState> p_affine_spec[8] = {};
  id<MTLComputePipelineState> p_expert_spec[8] = {};
  id<MTLComputePipelineState> p_affine_wide_spec[8] = {};
  id<MTLComputePipelineState> p_affine_batch2_spec[8] = {};
  id<MTLComputePipelineState> p_affine_batch4_spec[8] = {};
  id<MTLComputePipelineState> p_affine_batch8_spec[8] = {};
  id<MTLComputePipelineState> p_bf16_batch = nil, p_bf16_batch8 = nil, p_copy_f32 = nil,
                              p_add_bcast4 = nil;
  id<MTLComputePipelineState> p_silu_mul = nil, p_silu_scale = nil, p_hc_mix = nil,
                              p_hc_inject = nil,
                              p_hc_combine = nil,
                              p_inject_add = nil;
  id<MTLComputePipelineState> p_gdn_conv = nil, p_gdn_norm_qk = nil, p_gdn_gates = nil,
                              p_gdn_step = nil, p_gdn_out_norm = nil;
  id<MTLComputePipelineState> p_attn_q_prep = nil, p_attn_k_prep = nil, p_attn_decode = nil,
                              p_attn_decode_masked = nil;
  id<MTLComputePipelineState> p_attn_k_prep_tq4 = nil, p_attn_decode_tq4 = nil,
                              p_attn_decode_masked_tq4 = nil;
  id<MTLComputePipelineState> p_attn_decode_sparse = nil, p_attn_decode_sparse_tq4 = nil;
  id<MTLComputePipelineState> p_qsa_q_prep = nil, p_qsa_k_update = nil, p_qsa_score = nil,
                              p_qsa_select = nil, p_qsa_select_list = nil;
  id<MTLComputePipelineState> p_moe_top8 = nil, p_moe_reduce = nil;
  id<MTLComputePipelineState> p_ple_gate = nil, p_ple_apply_conv = nil;
  std::vector<id> shard_buffers;
  std::vector<uint64_t> shard_len_words;
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  bool in_batch = false;
  bool batch_failed = false;
  void* xbuf = nullptr;
  size_t xbuf_cap = 0;
  void* ybuf = nullptr;
  size_t ybuf_cap = 0;
  void* obuf = nullptr;
  size_t obuf_cap = 0;

  bool ready() const { return device && queue && p_affine && p_expert && p_attn_decode; }
};

MetalOps::MetalOps() = default;
MetalOps::~MetalOps() {
  if (impl_) {
    if (impl_->xbuf) free_buffer(impl_->xbuf);
    if (impl_->ybuf) free_buffer(impl_->ybuf);
    if (impl_->obuf) free_buffer(impl_->obuf);
    delete impl_;
  }
}

bool MetalOps::init(const std::vector<ShardView>& shards, std::string* error) {
  @autoreleasepool {
    Impl* impl = new Impl();
    impl->device = MTLCreateSystemDefaultDevice();
    if (!impl->device) {
      if (error) *error = "no Metal device";
      delete impl;
      return false;
    }
    impl->queue = [impl->device newCommandQueue];
    if (!impl->queue) {
      if (error) *error = "no Metal command queue";
      delete impl;
      return false;
    }
    // Prefault cold mmap pages (mirrors cmd_gpu / sub_10000d698).
    std::vector<WeightShardView> views;
    views.reserve(shards.size());
    for (const ShardView& s : shards) views.push_back({s.base, s.length});
    prefault_shards(views);

    // Residency set (keep weights resident on GPU).
    id<MTLResidencySet> residency = nil;
    if (@available(macOS 15.0, *)) {
      if ([impl->device respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"botdev-port";
        desc.initialCapacity = shards.size() + 1;
        NSError* rerr = nil;
        residency = [impl->device newResidencySetWithDescriptor:desc error:&rerr];
        if (residency) {
          [residency removeAllAllocations];
          if ([residency conformsToProtocol:@protocol(MTLAllocation)]) {
            id<MTLAllocation> alloc = (id<MTLAllocation>)residency;
            if (alloc) [residency addAllocation:alloc];
          }
        }
      }
    }

    for (const ShardView& s : shards) {
      id<MTLBuffer> b = [impl->device newBufferWithBytesNoCopy:(void*)s.base
                                                        length:s.length
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
      if (!b) {
        if (error) *error = "newBufferWithBytesNoCopy failed for a shard";
        delete impl;
        return false;
      }
      impl->shard_buffers.push_back(b);
      impl->shard_len_words.push_back(static_cast<uint64_t>(s.length / 4));
      if (residency) [residency addAllocation:b];
    }
    if (residency) {
      [residency commit];
      if ([residency respondsToSelector:@selector(requestResidency)])
        [residency requestResidency];
      if ([impl->queue respondsToSelector:@selector(addResidencySet:)])
        [impl->queue addResidencySet:residency];
    }
    NSError* nserr = nil;
    NSString* src = [NSString stringWithFormat:@"%s%s%s", kMslSource, kMslSourceBatch8, kMslSourceExt];
    id<MTLLibrary> lib = [impl->device newLibraryWithSource:src options:nil error:&nserr];
    if (!lib) {
      if (error)
        *error = std::string("MSL compile failed: ") +
                 (nserr ? nserr.localizedDescription.UTF8String : "unknown");
      delete impl;
      return false;
    }
    auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!fn) return nil;
      return [impl->device newComputePipelineStateWithFunction:fn error:&nserr];
    };
    impl->p_affine = make_pso("affine_gemv");
    impl->p_affine_fused3 = make_pso("affine_gemv_fused3");
    static const char* kFused3Names[8] = {"affine_gemv_fused3_b3_g64", "affine_gemv_fused3_b3_g128",
                                          "affine_gemv_fused3_b4_g64", "affine_gemv_fused3_b4_g128",
                                          "affine_gemv_fused3_b5_g128", "affine_gemv_fused3_b6_g64",
                                          "affine_gemv_fused3_b8_g64", "affine_gemv_fused3_b8_g128"};
    for (int i = 0; i < 8; ++i) {
      impl->p_affine_fused3_spec[i] = make_pso(kFused3Names[i]);
      if (!impl->p_affine_fused3_spec[i]) {
        if (error) *error = "failed to create specialized fused3 pipelines";
        delete impl;
        return false;
      }
    }
    impl->p_bf16 = make_pso("bf16_gemv");
    impl->p_norm = make_pso("rmsnorm_kernel");
    impl->p_expert = make_pso("affine_expert");
    impl->p_affine_coop = make_pso("affine_gemv_coop");
    impl->p_bf16_coop = make_pso("bf16_gemv_coop");
    impl->p_expert_coop = make_pso("affine_expert_coop");
    static const char* kSpecNames[8] = {"b3_g64", "b3_g128", "b4_g64", "b4_g128",
                                         "b5_g128", "b6_g64", "b8_g64", "b8_g128"};
    static const char* kGemmNames[8] = {"affine_gemv_b3_g64", "affine_gemv_b3_g128",
                                         "affine_gemv_b4_g64", "affine_gemv_b4_g128",
                                         "affine_gemv_b5_g128", "affine_gemv_b6_g64",
                                         "affine_gemv_b8_g64", "affine_gemv_b8_g128"};
    static const char* kWideNames[8] = {"affine_gemv_wide_b3_g64", "affine_gemv_wide_b3_g128",
                                         "affine_gemv_wide_b4_g64", "affine_gemv_wide_b4_g128",
                                         "affine_gemv_wide_b5_g128", "affine_gemv_wide_b6_g64",
                                         "affine_gemv_wide_b8_g64", "affine_gemv_wide_b8_g128"};
    static const char* kExpertNames[8] = {"affine_expert_b3_g64", "affine_expert_b3_g128",
                                           "affine_expert_b4_g64", "affine_expert_b4_g128",
                                           "affine_expert_b5_g128", "affine_expert_b6_g64",
                                           "affine_expert_b8_g64", "affine_expert_b8_g128"};
    (void)kSpecNames;
    static const char* kBatch2Names[8] = {"affine_gemv_batch2_b3_g64", "affine_gemv_batch2_b3_g128",
                                           "affine_gemv_batch2_b4_g64", "affine_gemv_batch2_b4_g128",
                                           "affine_gemv_batch2_b5_g128", "affine_gemv_batch2_b6_g64",
                                           "affine_gemv_batch2_b8_g64", "affine_gemv_batch2_b8_g128"};
    static const char* kBatch4Names[8] = {"affine_gemv_batch4_b3_g64", "affine_gemv_batch4_b3_g128",
                                           "affine_gemv_batch4_b4_g64", "affine_gemv_batch4_b4_g128",
                                           "affine_gemv_batch4_b5_g128", "affine_gemv_batch4_b6_g64",
                                           "affine_gemv_batch4_b8_g64", "affine_gemv_batch4_b8_g128"};
    static const char* kBatch8Names[8] = {"affine_gemv_batch8_b3_g64", "affine_gemv_batch8_b3_g128",
                                           "affine_gemv_batch8_b4_g64", "affine_gemv_batch8_b4_g128",
                                           "affine_gemv_batch8_b5_g128", "affine_gemv_batch8_b6_g64",
                                           "affine_gemv_batch8_b8_g64", "affine_gemv_batch8_b8_g128"};
    for (int i = 0; i < 8; ++i) {
      impl->p_affine_spec[i] = make_pso(kGemmNames[i]);
      impl->p_expert_spec[i] = make_pso(kExpertNames[i]);
      impl->p_affine_wide_spec[i] = make_pso(kWideNames[i]);
      impl->p_affine_batch2_spec[i] = make_pso(kBatch2Names[i]);
      impl->p_affine_batch4_spec[i] = make_pso(kBatch4Names[i]);
      impl->p_affine_batch8_spec[i] = make_pso(kBatch8Names[i]);
      if (!impl->p_affine_spec[i] || !impl->p_expert_spec[i] || !impl->p_affine_wide_spec[i] ||
          !impl->p_affine_batch2_spec[i] || !impl->p_affine_batch4_spec[i] ||
          !impl->p_affine_batch8_spec[i]) {
        if (error) *error = "failed to create specialized affine pipelines";
        delete impl;
        return false;
      }
    }
    impl->p_bf16_batch = make_pso("bf16_gemv_batch");
    impl->p_bf16_batch8 = make_pso("bf16_gemv_batch8");
    impl->p_copy_f32 = make_pso("copy_f32");
    impl->p_add_bcast4 = make_pso("add_bcast4");
    if (!impl->p_bf16_batch || !impl->p_bf16_batch8 || !impl->p_copy_f32 || !impl->p_add_bcast4) {
      if (error) *error = "failed to create batch pipelines";
      delete impl;
      return false;
    }
    impl->p_silu_mul = make_pso("silu_mul");
    impl->p_silu_scale = make_pso("silu_scale");
    impl->p_hc_mix = make_pso("hc_mix");
    impl->p_hc_inject = make_pso("hc_inject");
    impl->p_hc_combine = make_pso("hc_combine");
    impl->p_inject_add = make_pso("inject_add");
    impl->p_gdn_conv = make_pso("gdn_conv");
    impl->p_gdn_norm_qk = make_pso("gdn_norm_qk");
    impl->p_gdn_gates = make_pso("gdn_gates");
    impl->p_gdn_step = make_pso("gdn_step");
    impl->p_gdn_out_norm = make_pso("gdn_out_norm");
    impl->p_attn_q_prep = make_pso("attn_q_prep");
    impl->p_attn_k_prep = make_pso("attn_k_prep");
    impl->p_attn_decode = make_pso("attn_decode");
    impl->p_attn_decode_masked = make_pso("attn_decode_masked");
    impl->p_attn_k_prep_tq4 = make_pso("attn_k_prep_tq4");
    impl->p_attn_decode_tq4 = make_pso("attn_decode_tq4");
    impl->p_attn_decode_masked_tq4 = make_pso("attn_decode_masked_tq4");
    impl->p_attn_decode_sparse = make_pso("attn_decode_sparse");
    impl->p_attn_decode_sparse_tq4 = make_pso("attn_decode_sparse_tq4");
    impl->p_qsa_q_prep = make_pso("qsa_q_prep");
    impl->p_qsa_k_update = make_pso("qsa_k_update");
    impl->p_qsa_score = make_pso("qsa_score");
    impl->p_qsa_select = make_pso("qsa_select");
    impl->p_qsa_select_list = make_pso("qsa_select_list");
    impl->p_moe_top8 = make_pso("moe_top8");
    impl->p_moe_reduce = make_pso("moe_reduce");
    impl->p_ple_gate = make_pso("ple_gate");
    impl->p_ple_apply_conv = make_pso("ple_apply_conv");
    if (!impl->p_affine || !impl->p_affine_fused3 || !impl->p_bf16 || !impl->p_norm || !impl->p_expert ||
        !impl->p_affine_coop || !impl->p_bf16_coop || !impl->p_expert_coop ||
        !impl->p_silu_mul || !impl->p_silu_scale || !impl->p_hc_mix || !impl->p_hc_inject || !impl->p_hc_combine || !impl->p_inject_add ||
        !impl->p_gdn_conv || !impl->p_gdn_norm_qk || !impl->p_gdn_gates || !impl->p_gdn_step ||
        !impl->p_gdn_out_norm || !impl->p_attn_q_prep || !impl->p_attn_k_prep ||
        !impl->p_attn_decode || !impl->p_attn_decode_masked || !impl->p_attn_k_prep_tq4 ||
        !impl->p_attn_decode_tq4 || !impl->p_attn_decode_masked_tq4 ||
        !impl->p_attn_decode_sparse || !impl->p_attn_decode_sparse_tq4 || !impl->p_qsa_q_prep ||
        !impl->p_qsa_k_update || !impl->p_qsa_score || !impl->p_qsa_select ||
        !impl->p_qsa_select_list ||
        !impl->p_moe_top8 || !impl->p_moe_reduce || !impl->p_ple_gate ||
        !impl->p_ple_apply_conv) {
      if (error) *error = "failed to create compute pipelines";
      delete impl;
      return false;
    }
    impl->residency = residency;
    delete impl_;
    impl_ = impl;
    return true;
  }
}

bool MetalOps::ok() const { return impl_ && impl_->ready(); }

void* MetalOps::new_buffer(size_t bytes) {
  if (!impl_ || !impl_->device) return nullptr;
  const size_t alloc = bytes < 256 ? 256 : bytes;
  id<MTLBuffer> b = [impl_->device newBufferWithLength:alloc
                                              options:MTLResourceStorageModeShared];
  if (!b) return nullptr;
  std::memset(b.contents, 0, alloc);
  return (__bridge_retained void*)b;
}

void MetalOps::free_buffer(void* buf) {
  if (!buf) return;
  CFRelease(buf);
}

void MetalOps::write_buffer(void* buf, const void* src, size_t offset_bytes, size_t bytes) {
  if (!buf || !src) return;
  id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
  std::memcpy(static_cast<uint8_t*>(b.contents) + offset_bytes, src, bytes);
}

void MetalOps::read_buffer(void* buf, void* dst, size_t offset_bytes, size_t bytes) {
  if (!buf || !dst) return;
  id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
  std::memcpy(dst, static_cast<uint8_t*>(b.contents) + offset_bytes, bytes);
}

void MetalOps::copy_buffer(void* dst, const void* src, size_t bytes) {
  if (!dst || !src || bytes == 0) return;
  id<MTLBuffer> db = (__bridge id<MTLBuffer>)dst;
  id<MTLBuffer> sb = (__bridge id<MTLBuffer>)src;
  std::memcpy(db.contents, sb.contents, bytes);
}

bool MetalOps::begin() {
  if (!ok() || impl_->in_batch) return false;
  Impl* I = impl_;
  I->cb = [I->queue commandBuffer];
  if (!I->cb) return false;
  I->enc = [I->cb computeCommandEncoder];
  if (!I->enc) return false;
  I->in_batch = true;
  I->batch_failed = false;
  return true;
}

bool MetalOps::end() {
  if (!impl_ || !impl_->in_batch) return false;
  Impl* I = impl_;
  [I->enc endEncoding];
  [I->cb commit];
  [I->cb waitUntilCompleted];
  const bool okc = !I->batch_failed && I->cb.status == MTLCommandBufferStatusCompleted;
  if (!okc) {
    std::fprintf(stderr, "[metal-ops] batch failed: %s\n",
                 I->cb.error ? I->cb.error.localizedDescription.UTF8String : "unknown");
  }
  I->enc = nil;
  I->cb = nil;
  I->in_batch = false;
  return okc;
}

bool MetalOps::aborted() const { return impl_ && impl_->batch_failed; }

// Helper macro-ish inline functions inside methods. We need Impl visible; it is.
// Each enc_* checks the batch state, sets pipeline + buffers and dispatches.

static inline bool dispatch1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                              int groups, int threads) {
  if (!pso || groups <= 0) return false;
  const NSUInteger tg = threads > 0 ? (NSUInteger)threads : 64;
  const NSUInteger ng = ((NSUInteger)groups + tg - 1) / tg;
  [enc setComputePipelineState:pso];
  [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  return true;
}

static inline int spec_index(int bits, int group) {
  if (bits == 3 && group == 64) return 0;
  if (bits == 3 && group == 128) return 1;
  if (bits == 4 && group == 64) return 2;
  if (bits == 4 && group == 128) return 3;
  if (bits == 5 && group == 128) return 4;
  if (bits == 6 && group == 64) return 5;
  if (bits == 8 && group == 64) return 6;
  if (bits == 8 && group == 128) return 7;
  return -1;
}

static inline int lanes_per_group(int groups, int group) {
  if (groups <= 1 || groups > 32 || (groups & (groups - 1)) != 0) return 1;
  int lpg = 32 / groups;
  if (lpg > group || (group % lpg) != 0) return 1;
  return lpg;
}

#define REQUIRE_BATCH(I)                     \
  if (!impl_ || !impl_->in_batch) return false; \
  Impl* I = impl_;

bool MetalOps::enc_affine(int w_shard, uint64_t w_off, int s_shard, uint64_t s_off, int b_shard,
                          uint64_t b_off, int rows, int in_dim, int words, int groups, int bits,
                          int group, void* x, void* y, size_t x_off, size_t y_off) {
  REQUIRE_BATCH(I);
  if (w_shard < 0 || s_shard < 0 || b_shard < 0 ||
      w_shard >= (int)I->shard_buffers.size() || s_shard >= (int)I->shard_buffers.size() ||
      b_shard >= (int)I->shard_buffers.size())
    return false;
  AffineParams P{};
  P.w_word = w_off / 4;
  P.s_word = s_off / 4;
  P.b_word = b_off / 4;
  P.w_len = I->shard_len_words[w_shard];
  P.s_len = I->shard_len_words[s_shard];
  P.b_len = I->shard_len_words[b_shard];
  P.w_bitsh = static_cast<int32_t>((w_off & 3u) * 8u);
  P.s_bitsh = static_cast<int32_t>((s_off & 3u) * 8u);
  P.b_bitsh = static_cast<int32_t>((b_off & 3u) * 8u);
  P.rows = rows;
  P.in_dim = in_dim;
  P.words = words;
  P.groups = groups;
  P.bits = bits;
  P.group = group;
  P.lpg = lanes_per_group(groups, group);
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w_shard] offset:0 atIndex:0];
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[s_shard] offset:0 atIndex:1];
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[b_shard] offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)x offset:x_off atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)y offset:y_off atIndex:4];
  [I->enc setBytes:&P length:sizeof(P) atIndex:5];
  const int si = spec_index(bits, group);
  if (si >= 0 && rows <= 512 && groups >= 64) {
    [I->enc setComputePipelineState:I->p_affine_wide_spec[si]];
    [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
  }
  [I->enc setComputePipelineState:si >= 0 ? I->p_affine_spec[si] : I->p_affine_coop];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_affine_fused3(const AffineWeight& A, const AffineWeight& B, const AffineWeight& C,
                                 void* x, void* ya, void* yb, void* yc) {
  REQUIRE_BATCH(I);
  auto bind = [&](const AffineWeight& w, int slot) {
    if (w.w_shard < 0 || w.w_shard >= (int)I->shard_buffers.size()) return false;
    // slot: 0->buffers 0/1/2, 1->3/4/5, 2->6/7/8
    int base = slot * 3;
    [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w.w_shard] offset:0 atIndex:base + 0];
    [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w.s_shard] offset:0 atIndex:base + 1];
    [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w.b_shard] offset:0 atIndex:base + 2];
    return true;
  };
  if (!bind(A, 0) || !bind(B, 1) || !bind(C, 2)) return false;
  [I->enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:9];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)ya offset:0 atIndex:10];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)yb offset:0 atIndex:11];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)yc offset:0 atIndex:12];
  // Build AffineParams for each.
  AffineParams PA{}, PB{}, PC{};
  auto fill = [&](AffineParams& P, const AffineWeight& w) {
    P.w_word = w.w_off / 4;
    P.s_word = w.s_off / 4;
    P.b_word = w.b_off / 4;
    P.w_len = I->shard_len_words[w.w_shard];
    P.s_len = I->shard_len_words[w.s_shard];
    P.b_len = I->shard_len_words[w.b_shard];
    P.w_bitsh = static_cast<int32_t>((w.w_off & 3u) * 8u);
    P.s_bitsh = static_cast<int32_t>((w.s_off & 3u) * 8u);
    P.b_bitsh = static_cast<int32_t>((w.b_off & 3u) * 8u);
    P.rows = w.rows;
    P.in_dim = w.in;
    P.words = w.words;
    P.groups = w.groups;
    P.bits = w.bits;
    P.group = w.group;
    P.lpg = lanes_per_group(w.groups, w.group);
  };
  fill(PA, A); fill(PB, B); fill(PC, C);
  AffineParams arr[3] = {PA, PB, PC};
  [I->enc setBytes:arr length:sizeof(arr) atIndex:13];
  int siA = spec_index(A.bits, A.group);
  int siB = spec_index(B.bits, B.group);
  int siC = spec_index(C.bits, C.group);
  id<MTLComputePipelineState> p = I->p_affine_fused3;
  if (siA >= 0 && siA == siB && siB == siC) p = I->p_affine_fused3_spec[siA];
  [I->enc setComputePipelineState:p];
  int total = A.rows + B.rows + C.rows;
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_affine_batch(int w_shard, uint64_t w_off, int s_shard, uint64_t s_off,
                                int b_shard, uint64_t b_off, int rows, int in_dim, int words,
                                int groups, int bits, int group, void* const* x, void* const* y,
                                int T) {
  REQUIRE_BATCH(I);
  if (T < 1) return true;
  if (T > 8) return false;
  const int si = spec_index(bits, group);
  if (si < 0) {
    for (int t = 0; t < T; ++t)
      if (!enc_affine(w_shard, w_off, s_shard, s_off, b_shard, b_off, rows, in_dim, words,
                      groups, bits, group, x[t], y[t]))
        return false;
    return true;
  }
  if (w_shard < 0 || s_shard < 0 || b_shard < 0 ||
      w_shard >= (int)I->shard_buffers.size() || s_shard >= (int)I->shard_buffers.size() ||
      b_shard >= (int)I->shard_buffers.size())
    return false;
  AffineParams P{};
  P.w_word = w_off / 4;
  P.s_word = s_off / 4;
  P.b_word = b_off / 4;
  P.w_len = I->shard_len_words[w_shard];
  P.s_len = I->shard_len_words[s_shard];
  P.b_len = I->shard_len_words[b_shard];
  P.w_bitsh = static_cast<int32_t>((w_off & 3u) * 8u);
  P.s_bitsh = static_cast<int32_t>((s_off & 3u) * 8u);
  P.b_bitsh = static_cast<int32_t>((b_off & 3u) * 8u);
  P.rows = rows;
  P.in_dim = in_dim;
  P.words = words;
  P.groups = groups;
  P.bits = bits;
  P.group = group;
  P.lpg = lanes_per_group(groups, group);
  int32_t nt = T;
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w_shard] offset:0 atIndex:0];
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[s_shard] offset:0 atIndex:1];
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[b_shard] offset:0 atIndex:2];
  if (T <= 4) {
    for (int t = 0; t < 4; ++t) {
      void* xb = x[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)xb offset:0 atIndex:3 + t];
    }
    for (int t = 0; t < 4; ++t) {
      void* yb = y[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)yb offset:0 atIndex:7 + t];
    }
    [I->enc setBytes:&P length:sizeof(P) atIndex:11];
    [I->enc setBytes:&nt length:sizeof(nt) atIndex:12];
    [I->enc setComputePipelineState:T <= 2 ? I->p_affine_batch2_spec[si] : I->p_affine_batch4_spec[si]];
  } else {
    for (int t = 0; t < 8; ++t) {
      void* xb = x[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)xb offset:0 atIndex:3 + t];
    }
    for (int t = 0; t < 8; ++t) {
      void* yb = y[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)yb offset:0 atIndex:11 + t];
    }
    [I->enc setBytes:&P length:sizeof(P) atIndex:19];
    [I->enc setBytes:&nt length:sizeof(nt) atIndex:20];
    [I->enc setComputePipelineState:I->p_affine_batch8_spec[si]];
  }
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_bf16_batch(int w_shard, uint64_t w_off, int rows, int in_dim,
                              void* const* x, void* const* y, int T) {
  REQUIRE_BATCH(I);
  if (T < 1) return true;
  if (T > 8) return false;
  if (w_shard < 0 || w_shard >= (int)I->shard_buffers.size()) return false;
  Bf16Params P{};
  P.w_word = w_off / 4;
  P.w_len = I->shard_len_words[w_shard];
  P.w_bitsh = static_cast<int32_t>((w_off & 3u) * 8u);
  P.rows = rows;
  P.in_dim = in_dim;
  int32_t nt = T;
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w_shard] offset:0 atIndex:0];
  if (T <= 4) {
    for (int t = 0; t < 4; ++t) {
      void* xb = x[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)xb offset:0 atIndex:1 + t];
    }
    for (int t = 0; t < 4; ++t) {
      void* yb = y[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)yb offset:0 atIndex:5 + t];
    }
    [I->enc setBytes:&P length:sizeof(P) atIndex:9];
    [I->enc setBytes:&nt length:sizeof(nt) atIndex:10];
    [I->enc setComputePipelineState:I->p_bf16_batch];
  } else {
    for (int t = 0; t < 8; ++t) {
      void* xb = x[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)xb offset:0 atIndex:1 + t];
    }
    for (int t = 0; t < 8; ++t) {
      void* yb = y[t < T ? t : 0];
      [I->enc setBuffer:(__bridge id<MTLBuffer>)yb offset:0 atIndex:9 + t];
    }
    [I->enc setBytes:&P length:sizeof(P) atIndex:17];
    [I->enc setBytes:&nt length:sizeof(nt) atIndex:18];
    [I->enc setComputePipelineState:I->p_bf16_batch8];
  }
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_add_bcast4(void* h, void* e, int d, int hc) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {d, hc};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)h offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)e offset:0 atIndex:1];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:2];
  return dispatch1d(I->enc, I->p_add_bcast4, d * hc, 256);
}

bool MetalOps::enc_copy_f32(void* dst, const void* src, int n) {
  REQUIRE_BATCH(I);
  if (n <= 0) return true;
  int32_t prm = n;
  [I->enc setBuffer:(__bridge id<MTLBuffer>)src offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:1];
  [I->enc setBytes:&prm length:sizeof(prm) atIndex:2];
  return dispatch1d(I->enc, I->p_copy_f32, n, 256);
}

bool MetalOps::enc_bf16(int w_shard, uint64_t w_off, int rows, int in_dim, void* x, void* y) {
  REQUIRE_BATCH(I);
  if (w_shard < 0 || w_shard >= (int)I->shard_buffers.size()) return false;
  Bf16Params P{};
  P.w_word = w_off / 4;
  P.w_len = I->shard_len_words[w_shard];
  P.w_bitsh = static_cast<int32_t>((w_off & 3u) * 8u);
  P.rows = rows;
  P.in_dim = in_dim;
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w_shard] offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:2];
  [I->enc setBytes:&P length:sizeof(P) atIndex:3];
  [I->enc setComputePipelineState:I->p_bf16_coop];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_rmsnorm(void* x, void* w, int has_w, int n, int group, float eps,
                           void* out, void* inj_y, void* inj_w, int has_inject) {
  REQUIRE_BATCH(I);
  NormParams P{n, group, eps, has_w, has_inject};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)(has_w ? w : x) offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
  [I->enc setBytes:&P length:sizeof(P) atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)(inj_y ? inj_y : x) offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)(inj_w ? inj_w : x) offset:0 atIndex:5];
  if (!I->p_norm) return false;
  const int ngroups = n / group;
  if (ngroups <= 0) return false;
  [I->enc setComputePipelineState:I->p_norm];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ngroups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_silu_mul(void* gate, void* up, int n, void* out) {
  REQUIRE_BATCH(I);
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)up offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
  [I->enc setBytes:&n length:sizeof(n) atIndex:3];
  return dispatch1d(I->enc, I->p_silu_mul, n, 64);
}

bool MetalOps::enc_silu_scale(void* in, int n, float scale, void* out) {
  REQUIRE_BATCH(I);
  SiluScaleParams P{n, scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)in offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:1];
  [I->enc setBytes:&P length:sizeof(P) atIndex:2];
  return dispatch1d(I->enc, I->p_silu_scale, n, 64);
}

bool MetalOps::enc_hc_mix(void* up, void* normed, int d, int hc, void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {d, hc};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)up offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)normed offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  return dispatch1d(I->enc, I->p_hc_mix, d, 64);
}

bool MetalOps::enc_hc_inject(void* down, int lowrank, int hc, void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {lowrank, hc};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)down offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:1];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:2];
  return dispatch1d(I->enc, I->p_hc_inject, hc, 64);
}

bool MetalOps::enc_hc_combine(void* down, void* up, void* normed, int d, int hc, int lowrank,
                              int has_inject, void* x, void* inject, void* inject_raw) {
  REQUIRE_BATCH(I);
  int32_t prm[4] = {d, hc, lowrank, has_inject};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)down offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)up offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)normed offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)(inject ? inject : x) offset:0 atIndex:4];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:5];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)(inject_raw ? inject_raw : x) offset:0 atIndex:6];
  int n = has_inject ? d + hc : d;
  return dispatch1d(I->enc, I->p_hc_combine, n, 64);
}

bool MetalOps::enc_inject_add(void* h, void* y, void* inject, int d, int hc) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {d, hc};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)h offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)inject offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  return dispatch1d(I->enc, I->p_inject_add, d * hc, 64);
}

bool MetalOps::enc_gdn_conv(void* qkv, void* state, void* conv_w, int conv_dim, int k,
                            void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {conv_dim, k};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)qkv offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)state offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)conv_w offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:4];
  return dispatch1d(I->enc, I->p_gdn_conv, conv_dim, 64);
}

bool MetalOps::enc_gdn_norm_qk(void* conv_out, int nk, int dk, float inv_scale, float rms_eps,
                               void* q_out, void* k_out) {
  REQUIRE_BATCH(I);
  int32_t prm[3] = {nk, dk, nk * dk};
  float fprm[2] = {inv_scale, rms_eps};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)conv_out offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q_out offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)k_out offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:4];
  if (!I->p_gdn_norm_qk || nk <= 0) return false;
  [I->enc setComputePipelineState:I->p_gdn_norm_qk];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(2 * nk), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_gdn_gates(void* a, void* b, void* a_log, void* dt_bias, int nv, void* g_out,
                             void* beta_out) {
  REQUIRE_BATCH(I);
  [I->enc setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)b offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)a_log offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)dt_bias offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)g_out offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)beta_out offset:0 atIndex:5];
  [I->enc setBytes:&nv length:sizeof(nv) atIndex:6];
  return dispatch1d(I->enc, I->p_gdn_gates, nv, 64);
}

bool MetalOps::enc_gdn_step(void* q, void* k, void* v, void* g, void* beta, void* state,
                            int nk, int nv, int dk, int dv, void* y_out) {
  REQUIRE_BATCH(I);
  int32_t prm[5] = {nk, nv, dk, dv, 2 * nk * dk};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)k offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)v offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)g offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)beta offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)state offset:0 atIndex:5];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)y_out offset:0 atIndex:6];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:7];
  [I->enc setComputePipelineState:I->p_gdn_step];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nv * dv + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_gdn_out_norm(void* y, void* z, void* norm_w, int nv, int dv, float eps,
                                void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {nv, dv};
  float fprm[1] = {eps};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)z offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)norm_w offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:3];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:4];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:5];
  if (!I->p_gdn_out_norm || nv <= 0) return false;
  [I->enc setComputePipelineState:I->p_gdn_out_norm];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nv, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_q_prep(void* qg, void* q_norm, int n_heads, int head_dim, int rotary_dims,
                               int pos, double rope_theta, float rms_eps, void* q_out,
                               void* gate_out, int pos_h, int pos_w, int mrope) {
  REQUIRE_BATCH(I);
  const int ph = pos_h >= 0 ? pos_h : pos;
  const int pw = pos_w >= 0 ? pos_w : pos;
  int32_t prm[7] = {n_heads, head_dim, rotary_dims, pos, ph, pw, mrope};
  float fprm[2] = {static_cast<float>(rope_theta), rms_eps};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)qg offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q_norm offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q_out offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate_out offset:0 atIndex:3];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:4];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:5];
  if (!I->p_attn_q_prep || n_heads <= 0) return false;
  [I->enc setComputePipelineState:I->p_attn_q_prep];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_k_prep(void* kraw, void* vraw, void* k_norm, int n_kv, int head_dim,
                               int rotary_dims, int pos, double rope_theta, float rms_eps,
                               void* kcache, void* vcache, int rope_t, int rope_h, int rope_w,
                               int mrope) {
  REQUIRE_BATCH(I);
  const int rt = rope_t >= 0 ? rope_t : pos;
  const int rh = rope_h >= 0 ? rope_h : rt;
  const int rw = rope_w >= 0 ? rope_w : rt;
  int32_t prm[9] = {n_kv, head_dim, rotary_dims, pos, n_kv * head_dim, rt, rh, rw, mrope};
  float fprm[2] = {static_cast<float>(rope_theta), rms_eps};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kraw offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vraw offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)k_norm offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:4];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:5];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:6];
  if (!I->p_attn_k_prep || n_kv <= 0) return false;
  [I->enc setComputePipelineState:I->p_attn_k_prep];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_kv, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_decode(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                               int n_kv, int head_dim, int seq, float scale, void* scratch,
                               int scratch_stride, void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[5] = {n_heads, n_kv, head_dim, seq, scratch_stride};
  float fprm[1] = {scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scratch offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:6];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:7];
  [I->enc setComputePipelineState:I->p_attn_decode];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_decode_masked(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                                      int n_kv, int head_dim, int seq, float scale, void* scratch,
                                      int scratch_stride, void* out, void* mask) {
  REQUIRE_BATCH(I);
  int32_t prm[5] = {n_heads, n_kv, head_dim, seq, scratch_stride};
  float fprm[1] = {scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scratch offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)mask offset:0 atIndex:6];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:7];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:8];
  [I->enc setComputePipelineState:I->p_attn_decode_masked];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_k_prep_tq4(void* kraw, void* vraw, void* k_norm, int n_kv, int head_dim,
                                   int rotary_dims, int pos, double rope_theta, float rms_eps,
                                   void* kcache, void* vcache, int rope_t, int rope_h, int rope_w,
                                   int mrope) {
  REQUIRE_BATCH(I);
  const int rt = rope_t >= 0 ? rope_t : pos;
  const int rh = rope_h >= 0 ? rope_h : rt;
  const int rw = rope_w >= 0 ? rope_w : rt;
  int32_t prm[9] = {n_kv, head_dim, rotary_dims, pos, n_kv * head_dim, rt, rh, rw, mrope};
  float fprm[2] = {static_cast<float>(rope_theta), rms_eps};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kraw offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vraw offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)k_norm offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:4];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:5];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:6];
  if (!I->p_attn_k_prep_tq4 || n_kv <= 0) return false;
  [I->enc setComputePipelineState:I->p_attn_k_prep_tq4];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_kv, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_decode_tq4(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                                   int n_kv, int head_dim, int seq, float scale, void* scratch,
                                   int scratch_stride, void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[5] = {n_heads, n_kv, head_dim, seq, scratch_stride};
  float fprm[1] = {scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scratch offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:6];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:7];
  if (!I->p_attn_decode_tq4 || n_heads <= 0) return false;
  [I->enc setComputePipelineState:I->p_attn_decode_tq4];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_decode_masked_tq4(void* q, void* gate, void* kcache, void* vcache,
                                          int n_heads, int n_kv, int head_dim, int seq, float scale,
                                          void* scratch, int scratch_stride, void* out,
                                          void* mask) {
  REQUIRE_BATCH(I);
  int32_t prm[5] = {n_heads, n_kv, head_dim, seq, scratch_stride};
  float fprm[1] = {scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scratch offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)mask offset:0 atIndex:6];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:7];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:8];
  if (!I->p_attn_decode_masked_tq4 || n_heads <= 0) return false;
  [I->enc setComputePipelineState:I->p_attn_decode_masked_tq4];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_qsa_q_prep(void* qk, void* qnorm_w, void* qout, int n_heads, int hd, int rd,
                            int pos, double rope_theta, float eps, int pos_h, int pos_w, int mrope) {
  REQUIRE_BATCH(I);
  const int ph = pos_h >= 0 ? pos_h : pos;
  const int pw = pos_w >= 0 ? pos_w : pos;
  int32_t prm[7] = {n_heads, hd, rd, pos, ph, pw, mrope};
  float fprm[2] = {(float)rope_theta, eps};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)qk offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)qnorm_w offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)qout offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:4];
  [I->enc setComputePipelineState:I->p_qsa_q_prep];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_qsa_k_update(void* qk, void* ring, void* knorm_w, void* blocks, int hd, int rd,
                               int pos, double rope_theta, float eps, int rope_t, int rope_h,
                               int rope_w, int mrope) {
  REQUIRE_BATCH(I);
  const int rt = rope_t >= 0 ? rope_t : pos;
  const int rh = rope_h >= 0 ? rope_h : rt;
  const int rw = rope_w >= 0 ? rope_w : rt;
  int32_t prm[7] = {hd, pos, rd, rt, rh, rw, mrope};
  float fprm[2] = {(float)rope_theta, eps};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)qk offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)ring offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)knorm_w offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)blocks offset:0 atIndex:3];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:4];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:5];
  [I->enc setComputePipelineState:I->p_qsa_k_update];
  [I->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_qsa_score(void* q, void* blocks, void* scores, int n_heads, int hd, int n_blocks,
                            float scale) {
  REQUIRE_BATCH(I);
  if (n_blocks <= 0) return true;
  int32_t prm[3] = {n_heads, hd, n_blocks};
  float fprm[1] = {scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)blocks offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scores offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:4];
  [I->enc setComputePipelineState:I->p_qsa_score];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_blocks + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_qsa_select(void* scores, void* mask, int n_blocks, int k, int pos) {
  REQUIRE_BATCH(I);
  int32_t prm[3] = {n_blocks, k, pos};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scores offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)mask offset:0 atIndex:1];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:2];
  [I->enc setComputePipelineState:I->p_qsa_select];
  [I->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_qsa_select_list(void* scores, void* out_idx, void* out_cnt, int n_blocks, int k,
                                   int pos) {
  REQUIRE_BATCH(I);
  int32_t prm[3] = {n_blocks, k, pos};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scores offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out_idx offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out_cnt offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  if (!I->p_qsa_select_list) return false;
  [I->enc setComputePipelineState:I->p_qsa_select_list];
  [I->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_decode_sparse(void* q, void* gate, void* kcache, void* vcache, int n_heads,
                                      int n_kv, int head_dim, float scale, void* scratch,
                                      int scratch_stride, void* out, void* idx_list,
                                      void* idx_cnt) {
  REQUIRE_BATCH(I);
  int32_t prm[4] = {n_heads, n_kv, head_dim, scratch_stride};
  float fprm[1] = {scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scratch offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)idx_list offset:0 atIndex:6];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)idx_cnt offset:0 atIndex:7];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:8];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:9];
  if (!I->p_attn_decode_sparse || n_heads <= 0) return false;
  [I->enc setComputePipelineState:I->p_attn_decode_sparse];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_attn_decode_sparse_tq4(void* q, void* gate, void* kcache, void* vcache,
                                          int n_heads, int n_kv, int head_dim, float scale,
                                          void* scratch, int scratch_stride, void* out,
                                          void* idx_list, void* idx_cnt) {
  REQUIRE_BATCH(I);
  int32_t prm[4] = {n_heads, n_kv, head_dim, scratch_stride};
  float fprm[1] = {scale};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)q offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gate offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)kcache offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)vcache offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)scratch offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:5];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)idx_list offset:0 atIndex:6];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)idx_cnt offset:0 atIndex:7];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:8];
  [I->enc setBytes:fprm length:sizeof(fprm) atIndex:9];
  if (!I->p_attn_decode_sparse_tq4 || n_heads <= 0) return false;
  [I->enc setComputePipelineState:I->p_attn_decode_sparse_tq4];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_affine_expert(int w_shard, uint64_t w_off, int s_shard, uint64_t s_off,
                                 int b_shard, uint64_t b_off, int slots, int rows,
                                 int in_dim, int words, int groups, int bits, int group,
                                 int x_slot_stride, void* ids, void* x, void* y) {
  REQUIRE_BATCH(I);
  if (w_shard < 0 || s_shard < 0 || b_shard < 0 ||
      w_shard >= (int)I->shard_buffers.size() || s_shard >= (int)I->shard_buffers.size() ||
      b_shard >= (int)I->shard_buffers.size())
    return false;
  ExpertParams P{};
  P.w_word = w_off / 4;
  P.s_word = s_off / 4;
  P.b_word = b_off / 4;
  P.w_len = I->shard_len_words[w_shard];
  P.s_len = I->shard_len_words[s_shard];
  P.b_len = I->shard_len_words[b_shard];
  P.w_bitsh = static_cast<int32_t>((w_off & 3u) * 8u);
  P.s_bitsh = static_cast<int32_t>((s_off & 3u) * 8u);
  P.b_bitsh = static_cast<int32_t>((b_off & 3u) * 8u);
  P.rows = rows;
  P.slots = slots;
  P.in_dim = in_dim;
  P.words = words;
  P.groups = groups;
  P.bits = bits;
  P.group = group;
  P.x_slot_stride = x_slot_stride;
  P.lpg = lanes_per_group(groups, group);
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[w_shard] offset:0 atIndex:0];
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[s_shard] offset:0 atIndex:1];
  [I->enc setBuffer:(id<MTLBuffer>)I->shard_buffers[b_shard] offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)ids offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)x offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)y offset:0 atIndex:5];
  [I->enc setBytes:&P length:sizeof(P) atIndex:6];
  const int si = spec_index(bits, group);
  [I->enc setComputePipelineState:si >= 0 ? I->p_expert_spec[si] : I->p_expert_coop];
  [I->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((slots * rows + 3) / 4), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  return true;
}

bool MetalOps::enc_moe_top8(void* logits, int experts, int topk, void* ids, void* weights) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {experts, topk};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)logits offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)ids offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)weights offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  [I->enc setComputePipelineState:I->p_moe_top8];
  [I->enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  return true;
}

bool MetalOps::enc_moe_reduce(void* tmp, void* weights, void* shared_out, void* shared_gate,
                              int d, int topk, void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {d, topk};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)tmp offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)weights offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)shared_out offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)shared_gate offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:4];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:5];
  return dispatch1d(I->enc, I->p_moe_reduce, d, 64);
}

bool MetalOps::enc_ple_gate(void* key, void* query, int d, int hc, void* out) {
  REQUIRE_BATCH(I);
  int32_t prm[2] = {d, hc};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)key offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)query offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:2];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:3];
  return dispatch1d(I->enc, I->p_ple_gate, hc, 64);
}

bool MetalOps::enc_ple_apply_conv(void* pgate, void* value, void* state, void* conv_w, int d,
                                  int hc, int k, int dilation, void* h, void* gated_out) {
  REQUIRE_BATCH(I);
  int32_t slen = (k - 1) * dilation;
  int32_t prm[5] = {d, hc, k, dilation, slen};
  [I->enc setBuffer:(__bridge id<MTLBuffer>)pgate offset:0 atIndex:0];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)value offset:0 atIndex:1];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)state offset:0 atIndex:2];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)conv_w offset:0 atIndex:3];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)h offset:0 atIndex:4];
  [I->enc setBuffer:(__bridge id<MTLBuffer>)gated_out offset:0 atIndex:5];
  [I->enc setBytes:prm length:sizeof(prm) atIndex:6];
  return dispatch1d(I->enc, I->p_ple_apply_conv, d * hc, 64);
}

// ---- one-shot helpers built on the batch API ----

bool MetalOps::affine_matvec(int w_shard, uint64_t w_off_bytes, int s_shard,
                             uint64_t s_off_bytes, int b_shard, uint64_t b_off_bytes,
                             int rows, int in_dim, int words, int groups, int bits, int group,
                             const float* x, float* y) {
  if (!ok()) return false;
  Impl* I = impl_;
  const size_t xbytes = static_cast<size_t>(in_dim) * sizeof(float);
  const size_t ybytes = static_cast<size_t>(rows) * sizeof(float);
  if (!I->xbuf || I->xbuf_cap < xbytes) {
    if (I->xbuf) free_buffer(I->xbuf);
    I->xbuf = new_buffer(xbytes);
    I->xbuf_cap = xbytes;
  }
  if (!I->ybuf || I->ybuf_cap < ybytes) {
    if (I->ybuf) free_buffer(I->ybuf);
    I->ybuf = new_buffer(ybytes);
    I->ybuf_cap = ybytes;
  }
  if (!I->xbuf || !I->ybuf) return false;
  write_buffer(I->xbuf, x, 0, xbytes);
  if (!begin()) return false;
  const bool e = enc_affine(w_shard, w_off_bytes, s_shard, s_off_bytes, b_shard, b_off_bytes,
                            rows, in_dim, words, groups, bits, group, I->xbuf, I->ybuf);
  if (!e) {
    end();
    return false;
  }
  if (!end()) return false;
  read_buffer(I->ybuf, y, 0, ybytes);
  return true;
}

bool MetalOps::bf16_matvec(int w_shard, uint64_t w_off_bytes, int rows, int in_dim,
                           const float* x, float* y) {
  if (!ok()) return false;
  Impl* I = impl_;
  const size_t xbytes = static_cast<size_t>(in_dim) * sizeof(float);
  const size_t ybytes = static_cast<size_t>(rows) * sizeof(float);
  if (!I->xbuf || I->xbuf_cap < xbytes) {
    if (I->xbuf) free_buffer(I->xbuf);
    I->xbuf = new_buffer(xbytes);
    I->xbuf_cap = xbytes;
  }
  if (!I->ybuf || I->ybuf_cap < ybytes) {
    if (I->ybuf) free_buffer(I->ybuf);
    I->ybuf = new_buffer(ybytes);
    I->ybuf_cap = ybytes;
  }
  if (!I->xbuf || !I->ybuf) return false;
  write_buffer(I->xbuf, x, 0, xbytes);
  if (!begin()) return false;
  if (!enc_bf16(w_shard, w_off_bytes, rows, in_dim, I->xbuf, I->ybuf)) {
    end();
    return false;
  }
  if (!end()) return false;
  read_buffer(I->ybuf, y, 0, ybytes);
  return true;
}

bool MetalOps::rmsnorm(const float* x, const float* w, int n, int group, float eps,
                       float* out) {
  if (!ok() || group <= 0 || n % group != 0) return false;
  Impl* I = impl_;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  auto ensure = [&](void*& b, size_t& cap) {
    if (!b || cap < bytes) {
      if (b) free_buffer(b);
      b = new_buffer(bytes);
      cap = bytes;
    }
  };
  ensure(I->xbuf, I->xbuf_cap);
  ensure(I->ybuf, I->ybuf_cap);
  ensure(I->obuf, I->obuf_cap);
  if (!I->xbuf || !I->ybuf || !I->obuf) return false;
  write_buffer(I->xbuf, x, 0, bytes);
  if (w) write_buffer(I->ybuf, w, 0, bytes);
  if (!begin()) return false;
  if (!enc_rmsnorm(I->xbuf, I->ybuf, w ? 1 : 0, n, group, eps, I->obuf)) {
    end();
    return false;
  }
  if (!end()) return false;
  read_buffer(I->obuf, out, 0, bytes);
  return true;
}

}  // namespace botdev
