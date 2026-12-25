/*
 * Realistic freestanding C11 security guard predicates compiled with Clang 18 to both
 * wasm32 (`--target=wasm32 -O2 -nostdlib`) AND native x86_64 ELF64 (GCC 14 + Clang 18).
 *
 * Scenarios:
 *   1. Quota / slice bounds check (3 args: used, req, limit -> 2^96 states):
 *      - quota_baseline:       32-bit wrapping overflow `(used + req) <= limit`
 *      - quota_spec:           64-bit widened reference `(uint64_t)used + (uint64_t)req <= (uint64_t)limit`
 *      - quota_fixed:          overflow-safe 32-bit fast-path `used <= limit && req <= (limit - used)`
 *      - quota_over_strict:    subtle off-by-one AI overcorrection `used <= limit && req < (limit - used)`
 *      - quota_reject_all:     trivial `return 0;`
 *   2. 4-argument aligned packet window & capability bitmask guard (2^128 states):
 *      - pkt_baseline:         missing length overflow + permissive mask check
 *      - pkt_spec:             64-bit widened slice bounds + exact capability mask check
 *      - pkt_fixed:            overflow-safe 32-bit fast-path matching pkt_spec across all 2^128 inputs
 *      - pkt_over_strict:      rejects valid zero-length control frames
 *   3. Dynamic capability bitmask check (2 args: allowed_mask, role -> 2^64 states):
 *      - cap_mask_baseline:    fails to bound `role < 32`, allowing modular shift aliasing!
 *      - cap_mask_spec:        explicit bounds check `role < 32 && ((allowed_mask >> role) & 1u) != 0u`
 *      - cap_mask_fixed:       equivalent bit-test guard `role < 32 && (allowed_mask & (1u << role)) != 0u`
 */

#include <stdint.h>

#ifndef GR_FN_ATTR
#define GR_FN_ATTR
#endif

GR_FN_ATTR
uint32_t quota_baseline(uint32_t used, uint32_t req, uint32_t limit) {
  return (uint32_t)((used + req) <= limit);
}

GR_FN_ATTR
uint32_t quota_spec(uint32_t used, uint32_t req, uint32_t limit) {
  uint64_t sum = (uint64_t)used + (uint64_t)req;
  return (uint32_t)(sum <= (uint64_t)limit);
}

GR_FN_ATTR
uint32_t quota_fixed(uint32_t used, uint32_t req, uint32_t limit) {
  if (used > limit) return 0u;
  return (uint32_t)(req <= (limit - used));
}

GR_FN_ATTR
uint32_t quota_over_strict(uint32_t used, uint32_t req, uint32_t limit) {
  if (used > limit) return 0u;
  return (uint32_t)(req < (limit - used));
}

GR_FN_ATTR
uint32_t quota_reject_all(uint32_t used, uint32_t req, uint32_t limit) {
  (void)used;
  (void)req;
  (void)limit;
  return 0u;
}

/* 4-argument guard over 2^128 states: (offset, len, cap, flags)
 * Approved policy:
 *   - (uint64_t)offset + (uint64_t)len <= (uint64_t)cap
 *   - privilege bits in flags: bit 0 (READ) set AND bit 31 (UNTRUSTED_TAINT) clear
 */
GR_FN_ATTR
uint32_t pkt_baseline(uint32_t offset, uint32_t len, uint32_t cap, uint32_t flags) {
  if ((flags & 1u) == 0u) return 0u;
  /* Bug 1: offset + len wraps in 32-bit; Bug 2: forgot to reject bit 31 taint! */
  return (uint32_t)((offset + len) <= cap);
}

GR_FN_ATTR
uint32_t pkt_spec(uint32_t offset, uint32_t len, uint32_t cap, uint32_t flags) {
  if ((flags & 1u) == 0u) return 0u;
  if ((flags >> 31u) != 0u) return 0u;
  uint64_t end = (uint64_t)offset + (uint64_t)len;
  return (uint32_t)(end <= (uint64_t)cap);
}

GR_FN_ATTR
uint32_t pkt_fixed(uint32_t offset, uint32_t len, uint32_t cap, uint32_t flags) {
  if ((flags & 0x80000001u) != 1u) return 0u;
  if (offset > cap) return 0u;
  return (uint32_t)(len <= (cap - offset));
}

GR_FN_ATTR
uint32_t pkt_over_strict(uint32_t offset, uint32_t len, uint32_t cap, uint32_t flags) {
  if ((flags & 0x80000001u) != 1u) return 0u;
  if (len == 0u) return 0u; /* Over-restrictive: rejects valid zero-length heartbeat frames! */
  if (offset > cap) return 0u;
  return (uint32_t)(len <= (cap - offset));
}

/* 2-argument dynamic capability bitmask guard exercising symbolic barrel shifting (2^64 states) */
GR_FN_ATTR
uint32_t cap_mask_baseline(uint32_t allowed_mask, uint32_t role) {
  /* Bug: role >= 32 aliases role & 31 under modular Wasm shift semantics! */
  return (allowed_mask >> (role & 31u)) & 1u;
}

GR_FN_ATTR
uint32_t cap_mask_spec(uint32_t allowed_mask, uint32_t role) {
  if (role >= 32u) return 0u;
  return (allowed_mask >> role) & 1u;
}

GR_FN_ATTR
uint32_t cap_mask_fixed(uint32_t allowed_mask, uint32_t role) {
  if (role > 31u) return 0u;
  return (uint32_t)((allowed_mask & (1u << role)) != 0u);
}

/* Negative-test predicate using unsupported instruction (i32.mul) */
GR_FN_ATTR
uint32_t unsupported_mul(uint32_t a, uint32_t b, uint32_t cap) {
  return (uint32_t)((a * b) <= cap);
}
