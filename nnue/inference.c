/* inference.c — network inference.
 *
 * Network layout (little endian, no header):
 *   threat + pawn-pair weights   int8  [64368][1024]
 *   piece-square weights         int16 [16 buckets * 704][1024]
 *   feature biases               int16 [1024]
 *   L1 int8 [1024][8][32], L1 bias f32 [8][32]
 *   L2 f32 [32][8][64],    L2 bias f32 [8][64]
 *   L3 f32 [32][8],        L3 bias f32 [8]
 *
 * Each perspective keeps two accumulators: a king-bucketed piece-square
 * part (which also carries the biases) and an un-bucketed threat part
 * (attacker->victim edges and same/adjacent-file pawn pairs). The threat
 * part only depends on the king's half of the board, so a king move into a
 * new bucket refreshes the piece-square part alone, from a per-bucket cache
 * of the last accumulator seen in that bucket.
 *
 * Accumulators are evaluated lazily: a frame per ply is built on demand by
 * diffing against the nearest computed ancestor. Feature-transformer
 * neurons are stored in a sparsity-friendly order (see neuron_order[]) so
 * that whole 4-byte input groups of the L1 layer are zero more often. */

#define _GNU_SOURCE
#include "inference.h"
#include "bitboard.h"
#include <immintrin.h>
#include <assert.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
#endif

#define WIDTH 1024
#define HALF  512
#define AUX   64368
#define PSQT  11264
#define CAP   1024
#define FRAMES (MAX_PLY + 16)
#define AUX_BYTES  ((size_t)AUX * WIDTH)
#define PSQT_BYTES ((size_t)PSQT * WIDTH * 2)
#define BIAS_OFFSET (AUX_BYTES + PSQT_BYTES)
#define L1_OFFSET  (BIAS_OFFSET + WIDTH * 2)
#define L1B_OFFSET (L1_OFFSET + 1024 * 8 * 32)
#define L2_OFFSET  (L1B_OFFSET + 8 * 32 * 4)
#define L2B_OFFSET (L2_OFFSET + 32 * 8 * 64 * 4)
#define L3_OFFSET  (L2B_OFFSET + 8 * 64 * 4)
#define L3B_OFFSET (L3_OFFSET + 32 * 8 * 4)
_Static_assert(L3B_OFFSET + 8 * 4 == NET_BYTES, "network size");

static unsigned char *data;
static size_t data_size;
static const int8_t *aw;              /* threat/pawn-pair rows */
static const int16_t *pw, *bias;      /* piece-square rows, biases */
static _Alignas(64) int8_t w1[8][32768];
static bool w1_pair_safe[8];
static bool net_avx512_pack;
static _Alignas(64) float b1[8][32], w2[8][32][64], b2[8][64], w3[8][32], b3[8];
static _Alignas(64) const int16_t zero_acc[WIDTH];
static _Alignas(16) uint8_t group_indices[256][8];
static uint64_t network_generation;
const char *net_tier = "scalar";

#include "neuron_order.h"

typedef struct {
    _Alignas(64) int16_t psqt[2][WIDTH];
    _Alignas(64) int16_t thr[2][WIDTH];
    Bitboard occ, men, pawns;
    Bitboard wpawns, bpawns, knights, diag, orth;
    uint8_t squares[64], view[2], bucket[2];
    int output[2];
    uint8_t output_mask;
    bool ready;
} Frame;

/* Last piece-square accumulator seen per perspective, bucket and mirror. */
typedef struct {
    _Alignas(64) int16_t acc[WIDTH];
    uint8_t squares[64];
} CacheEntry;

static _Thread_local Frame frames[FRAMES];
static _Thread_local CacheEntry bucket_cache[2][32];
static _Thread_local int base_ply;
static _Thread_local int frame_source[FRAMES];
static _Thread_local uint64_t cache_generation;
static Bitboard pair_files[64];

static uint16_t square_offset[12][64], piece_span[12];
static uint32_t piece_base[12];
static Bitboard empty_attacks[7][64];
static const uint8_t ea_idx[12] = {0, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};

static inline uint32_t rank_of_target(int a, int ff, int tt) {
#if defined(__BMI2__) && (defined(__x86_64__) || defined(__i386__))
    return (uint32_t)__builtin_popcountll(_bzhi_u64(empty_attacks[ea_idx[a]][ff], (unsigned)tt));
#else
    return (uint32_t)__builtin_popcountll(empty_attacks[ea_idx[a]][ff] & ((1ULL << tt) - 1));
#endif
}
static int32_t key_base[12][12];
static uint8_t key_dup[12][12];

static inline int16_t wrap(int v) { return (int16_t)(uint16_t)v; }
static inline int clip(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

static inline Bitboard attacks(int piece, int sq, Bitboard occ) {
    switch (piece % 6) {
        case PAWN:   return pawn_attack_table[piece / 6][sq];
        case KNIGHT: return knight_attack_table[sq];
        case BISHOP: return bishop_attacks(sq, occ);
        case ROOK:   return rook_attacks(sq, occ);
        case QUEEN:  return queen_attacks(sq, occ);
        default:     return king_attack_table[sq];
    }
}

/* Victim slots per attacker type, as fixed by the network's feature schema. */
static int targets(int attacker, int victim) {
    if (attacker == PAWN) return victim == KNIGHT ? 0 : victim == ROOK ? 1 : -1;
    if (attacker == KING || victim == KING) return -1;
    if ((attacker == BISHOP || attacker == ROOK) && victim == QUEEN) return -1;
    return victim;
}
static int target_count(int t) { return t == PAWN ? 4 : t == KING ? 0 : (t == BISHOP || t == ROOK) ? 8 : 10; }

static void feature_tables(void) {
    for (int s = 0; s < 64; s++) {
        pair_files[s] = 0;
        for (int f = 0; f < 8; f++)
            if (abs(f - (s & 7)) <= 1) pair_files[s] |= 0x0101010101010101ULL << f;
    }
    for (unsigned mask = 0; mask < 256; mask++) {
        int n = 0;
        for (unsigned bits = mask; bits; bits &= bits - 1)
            group_indices[mask][n++] = (uint8_t)__builtin_ctz(bits);
    }
    uint32_t global = 0;
    for (int p = 0; p < 12; p++) {
        int n = 0;
        for (int s = 0; s < 64; s++) {
            square_offset[p][s] = (uint16_t)n;
            Bitboard bb = attacks(p, s, 0);
            empty_attacks[ea_idx[p]][s] = bb;
            if (p % 6 != PAWN || (s >= 8 && s < 56)) n += popcount(bb);
        }
        piece_base[p] = global;
        piece_span[p] = (uint16_t)n;
        global += (uint32_t)(n * target_count(p % 6));
    }
    /* key = key_base[a][v] + square_offset[a][from] + square_rank[a][from][to]; -1 marks an absent
     * feature. A same-type pair is counted once: dropped when from < to in the perspective's frame. */
    for (int a = 0; a < 12; a++)
        for (int v = 0; v < 12; v++) {
            int local = targets(a % 6, v % 6);
            key_dup[a][v] = a % 6 == v % 6 && (a / 6 != v / 6 || a % 6 != PAWN);
            key_base[a][v] = local < 0 ? -1
                : (int32_t)(4560 + piece_base[a] + (uint32_t)((v / 6 * (target_count(a % 6) / 2) + local) * piece_span[a]));
        }
    assert(global == 59808);
}

static const unsigned char geometry[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 8, 9, 10, 11,
    12, 12, 13, 13, 12, 12, 13, 13, 14, 14, 15, 15, 14, 14, 15, 15};

static inline unsigned psqt_index(int bucket, int view, int piece, int sq, int p) {
    int t = piece % 6, c = t == KING ? 0 : ((piece / 6) ^ p);
    return (unsigned)(bucket * 704 + c * 384 + t * 64 + (sq ^ view));
}

static inline Bitboard slider_attacks(int pt, int sq, Bitboard occ) {
    if (pt == BISHOP) return bishop_attacks(sq, occ);
    if (pt == ROOK)   return rook_attacks(sq, occ);
    return queen_attacks(sq, occ);
}

static inline Bitboard victim_mask(const Frame *f, int pt) {
    if (pt == PAWN) return f->knights | (f->orth & ~f->diag);
    if (pt == BISHOP || pt == ROOK) return f->men & ~(f->diag & f->orth);
    return f->men;
}

static inline int emit_targets_one(const Frame *fr, int from, int ap, Bitboard targets,
                                   int p, int fl, uint32_t *out, int n) {
    int a = (ap / 6 ^ p) * 6 + ap % 6, ff = from ^ fl;
    for (Bitboard t = targets; t; t &= t - 1) {
        int to = __builtin_ctzll(t), vp = fr->squares[to];
        int v = (vp / 6 ^ p) * 6 + vp % 6, tt = to ^ fl;
        int32_t kb = key_base[a][v];
        assert(kb >= 0);
        if (!(key_dup[a][v] && ff < tt)) {
            assert(n < CAP);
            uint32_t id = (uint32_t)kb + square_offset[a][ff] + rank_of_target(a, ff, tt);
            out[n++] = id;
            const int8_t *q = aw + (size_t)id * WIDTH;
            __builtin_prefetch(q, 0, 3); __builtin_prefetch(q + 64, 0, 3);
        }
    }
    return n;
}

static inline void emit_targets_both(const Frame *fr, int from, int ap, Bitboard targets,
                                     int fl0, int fl1, uint32_t *out0, int *n0p,
                                     uint32_t *out1, int *n1p) {
    int a0 = ap, a1 = ap < 6 ? ap + 6 : ap - 6;
    int ff0 = from ^ fl0, ff1 = from ^ fl1;
    int n0 = *n0p, n1 = *n1p;
    for (Bitboard t = targets; t; t &= t - 1) {
        int to = __builtin_ctzll(t), vp = fr->squares[to];
        int v0 = vp, v1 = vp < 6 ? vp + 6 : vp - 6;
        int tt0 = to ^ fl0, tt1 = to ^ fl1;
        int32_t kb0 = key_base[a0][v0];
        assert(kb0 >= 0 && n0 < CAP && n1 < CAP);
        uint32_t valid0 = (uint32_t)!(key_dup[a0][v0] && ff0 < tt0);
        uint32_t id0 = (uint32_t)kb0 + square_offset[a0][ff0] + rank_of_target(a0, ff0, tt0);
        out0[n0] = id0;
        if (valid0) { const int8_t *q = aw + (size_t)id0 * WIDTH; __builtin_prefetch(q, 0, 3); __builtin_prefetch(q + 64, 0, 3); n0++; }
        uint32_t valid1 = (uint32_t)!(key_dup[a1][v1] && ff1 < tt1);
        uint32_t id1 = (uint32_t)key_base[a1][v1] + square_offset[a1][ff1] + rank_of_target(a1, ff1, tt1);
        out1[n1] = id1;
        if (valid1) { const int8_t *q = aw + (size_t)id1 * WIDTH; __builtin_prefetch(q, 0, 3); __builtin_prefetch(q + 64, 0, 3); n1++; }
    }
    *n0p = n0; *n1p = n1;
}

static void edge_deltas_one(const Frame *f, const Frame *old, Bitboard changed,
                            Bitboard affected_u, int p,
                            uint32_t *add, int *nap, uint32_t *sub, int *nsp) {
    int fl = f->view[p], na = *nap, ns = *nsp;
    Bitboard keep_men = f->men & ~changed;
    Bitboard sliders = f->diag | f->orth;
    for (Bitboard l = changed; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        if (f->men & bit) {
            int ap = f->squares[from];
            na = emit_targets_one(f, from, ap, attacks(ap, from, f->occ) & victim_mask(f, ap % 6), p, fl, add, na);
        }
        if (old->men & bit) {
            int ap = old->squares[from];
            ns = emit_targets_one(old, from, ap, attacks(ap, from, old->occ) & victim_mask(old, ap % 6), p, fl, sub, ns);
        }
    }
    for (Bitboard l = affected_u; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        int ap = f->squares[from], pt = ap % 6;
        if (!(sliders & bit)) {
            Bitboard att = (pt == PAWN ? pawn_attack_table[ap / 6][from] : knight_attack_table[from]) & changed;
            Bitboard add_t = att & victim_mask(f, pt);
            Bitboard sub_t = att & victim_mask(old, pt);
            if (add_t) na = emit_targets_one(f, from, ap, add_t, p, fl, add, na);
            if (sub_t) ns = emit_targets_one(old, from, ap, sub_t, p, fl, sub, ns);
        } else {
            Bitboard old_att = slider_attacks(pt, from, old->occ);
            Bitboard new_att = slider_attacks(pt, from, f->occ);
            Bitboard add_t = (new_att & f->men & ~(old_att & keep_men)) & victim_mask(f, pt);
            Bitboard sub_t = (old_att & old->men & ~(new_att & keep_men)) & victim_mask(old, pt);
            if (add_t) na = emit_targets_one(f, from, ap, add_t, p, fl, add, na);
            if (sub_t) ns = emit_targets_one(old, from, ap, sub_t, p, fl, sub, ns);
        }
    }
    *nap = na; *nsp = ns;
}

static void edge_deltas_both(const Frame *f, const Frame *old, Bitboard changed,
                             Bitboard affected_u,
                             uint32_t *add0, int *na0p, uint32_t *add1, int *na1p,
                             uint32_t *sub0, int *ns0p, uint32_t *sub1, int *ns1p) {
    int fl0 = f->view[0], fl1 = f->view[1];
    int na0 = *na0p, na1 = *na1p, ns0 = *ns0p, ns1 = *ns1p;
    Bitboard keep_men = f->men & ~changed;
    Bitboard sliders = f->diag | f->orth;
    for (Bitboard l = changed; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        if (f->men & bit) {
            int ap = f->squares[from];
            Bitboard t = attacks(ap, from, f->occ) & victim_mask(f, ap % 6);
            if (t) emit_targets_both(f, from, ap, t, fl0, fl1, add0, &na0, add1, &na1);
        }
        if (old->men & bit) {
            int ap = old->squares[from];
            Bitboard t = attacks(ap, from, old->occ) & victim_mask(old, ap % 6);
            if (t) emit_targets_both(old, from, ap, t, fl0, fl1, sub0, &ns0, sub1, &ns1);
        }
    }
    for (Bitboard l = affected_u; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        int ap = f->squares[from], pt = ap % 6;
        if (!(sliders & bit)) {
            Bitboard att = (pt == PAWN ? pawn_attack_table[ap / 6][from] : knight_attack_table[from]) & changed;
            Bitboard add_t = att & victim_mask(f, pt);
            Bitboard sub_t = att & victim_mask(old, pt);
            if (add_t) emit_targets_both(f, from, ap, add_t, fl0, fl1, add0, &na0, add1, &na1);
            if (sub_t) emit_targets_both(old, from, ap, sub_t, fl0, fl1, sub0, &ns0, sub1, &ns1);
        } else {
            Bitboard old_att = slider_attacks(pt, from, old->occ);
            Bitboard new_att = slider_attacks(pt, from, f->occ);
            Bitboard add_t = (new_att & f->men & ~(old_att & keep_men)) & victim_mask(f, pt);
            Bitboard sub_t = (old_att & old->men & ~(new_att & keep_men)) & victim_mask(old, pt);
            if (add_t) emit_targets_both(f, from, ap, add_t, fl0, fl1, add0, &na0, add1, &na1);
            if (sub_t) emit_targets_both(old, from, ap, sub_t, fl0, fl1, sub0, &ns0, sub1, &ns1);
        }
    }
    *na0p = na0; *na1p = na1; *ns0p = ns0; *ns1p = ns1;
}

static int pawn_pairs(const Frame *f, Bitboard changed, int p, uint32_t *out, int n) {
    Bitboard chp = changed & f->pawns;
    if (!chp) return n;
    Bitboard pawns = f->pawns;
    for (Bitboard left = chp; left; left &= left - 1) {
        int s = lsb(left), flip = f->view[p];
        pawns &= ~(1ULL << s);  /* Pairs with two changed pawns are emitted once. */
        unsigned a = (unsigned)((s ^ flip) - 8 + ((f->squares[s] / 6 ^ p) * 48));
        for (Bitboard partners = pawns & pair_files[s]; partners; partners &= partners - 1) {
            int to = lsb(partners);
            unsigned v = (unsigned)((to ^ flip) - 8 + ((f->squares[to] / 6 ^ p) * 48));
            unsigned hi = a > v ? a : v, lo = a < v ? a : v;
            assert(n < CAP);
            out[n++] = hi * (hi - 1) / 2 + lo;
        }
    }
    return n;
}

static void pawn_pairs_both(const Frame *f, Bitboard changed,
                            uint32_t *out0, int *n0p, uint32_t *out1, int *n1p) {
    Bitboard chp = changed & f->pawns;
    if (!chp) return;
    Bitboard pawns = f->pawns;
    int fl0 = f->view[0], fl1 = f->view[1];
    int n0 = *n0p, n1 = *n1p;
    for (Bitboard left = chp; left; left &= left - 1) {
        int s = lsb(left);
        pawns &= ~(1ULL << s);
        unsigned cs = (unsigned)(f->squares[s] >= 6);
        unsigned a0 = (unsigned)((s ^ fl0) - 8 + cs * 48);
        unsigned a1 = (unsigned)((s ^ fl1) - 8 + (cs ^ 1) * 48);
        for (Bitboard partners = pawns & pair_files[s]; partners; partners &= partners - 1) {
            int to = lsb(partners);
            unsigned ct = (unsigned)(f->squares[to] >= 6);
            unsigned v0 = (unsigned)((to ^ fl0) - 8 + ct * 48);
            unsigned hi0 = a0 > v0 ? a0 : v0, lo0 = a0 < v0 ? a0 : v0;
            unsigned v1 = (unsigned)((to ^ fl1) - 8 + (ct ^ 1) * 48);
            unsigned hi1 = a1 > v1 ? a1 : v1, lo1 = a1 < v1 ? a1 : v1;
            assert(n0 < CAP && n1 < CAP);
            uint32_t id0 = hi0 * (hi0 - 1) / 2 + lo0;
            uint32_t id1 = hi1 * (hi1 - 1) / 2 + lo1;
            out0[n0++] = id0;
            out1[n1++] = id1;
            const int8_t *q0 = aw + (size_t)id0 * WIDTH, *q1 = aw + (size_t)id1 * WIDTH;
            __builtin_prefetch(q0, 0, 3); __builtin_prefetch(q0 + 64, 0, 3);
            __builtin_prefetch(q1, 0, 3); __builtin_prefetch(q1 + 64, 0, 3);
        }
    }
    *n0p = n0; *n1p = n1;
}

/* ---- accumulator row kernels: dst = src + sum(adds) - sum(subs) ---- */

typedef struct { const uint32_t *add, *sub; int nadd, nsub; } RowOps;
typedef uint16_t v16u16 __attribute__((vector_size(32)));
typedef uint16_t v32u16 __attribute__((vector_size(64)));

/* Swap 8-element chunks 1 and 2 inside each 32-element block so AVX2 packus_epi16
 * outputs natural order without a cross-lane permute. */
static inline int pack_idx(int j) {
    return (j & ~31) | ((j & 8) << 1) | ((j & 16) >> 1) | (j & 7);
}

/* Reorder 8-element chunks inside each 64-element block as [0,2,4,6,1,3,5,7] so
 * AVX-512 unpacklo/hi_epi8 and packus_epi16 both land in place with zero shuffles. */
static inline int pack_idx_avx512(int j) {
    return (j & ~63) | ((j & 24) << 1) | ((j & 32) >> 2) | (j & 7);
}

static inline int active_pack_idx(int j) {
    return net_avx512_pack ? pack_idx_avx512(j) : pack_idx(j);
}

/* Inverse of active_pack_idx(): slot holding natural element i. */
static inline int active_unpack_idx(int i) {
    return net_avx512_pack
        ? (i & ~63) | ((i & 8) << 2) | ((i & 48) >> 1) | (i & 7)
        : pack_idx(i);
}

static void psqt_rows_scalar(int16_t *dst, const int16_t *src, const RowOps *o) {
    if (dst != src) memcpy(dst, src, WIDTH * sizeof(int16_t));
    for (int r = 0; r < o->nadd; r++) for (int j = 0; j < WIDTH; j++) dst[j] = wrap(dst[j] + pw[(size_t)o->add[r] * WIDTH + j]);
    for (int r = 0; r < o->nsub; r++) for (int j = 0; j < WIDTH; j++) dst[j] = wrap(dst[j] - pw[(size_t)o->sub[r] * WIDTH + j]);
}
static void aux_rows_scalar(int16_t *dst, const int16_t *src, const RowOps *o) {
    if (dst != src) memcpy(dst, src, WIDTH * sizeof(int16_t));
    for (int r = 0; r < o->nadd; r++) for (int j = 0; j < WIDTH; j++) dst[j] = wrap(dst[j] + aw[(size_t)o->add[r] * WIDTH + active_pack_idx(j)]);
    for (int r = 0; r < o->nsub; r++) for (int j = 0; j < WIDTH; j++) dst[j] = wrap(dst[j] - aw[(size_t)o->sub[r] * WIDTH + active_pack_idx(j)]);
}

__attribute__((target("avx2")))
static void psqt_rows_avx2(int16_t *dst, const int16_t *src, const RowOps *o) {
    /* Ordinary moves and captures need only one added row. */
    if (o->nadd == 1 && (o->nsub == 1 || o->nsub == 2)) {
        const int16_t *add = pw + (size_t)o->add[0] * WIDTH;
        const int16_t *sub = pw + (size_t)o->sub[0] * WIDTH;
        if (o->nsub == 1) {
            for (int j = 0; j < WIDTH; j += 16) {
                __m256i v = _mm256_sub_epi16(_mm256_load_si256((const void *)(src + j)),
                                            _mm256_load_si256((const void *)(sub + j)));
                v = _mm256_add_epi16(v, _mm256_load_si256((const void *)(add + j)));
                _mm256_store_si256((void *)(dst + j), v);
            }
        } else {
            const int16_t *cap = pw + (size_t)o->sub[1] * WIDTH;
            for (int j = 0; j < WIDTH; j += 16) {
                __m256i v = _mm256_sub_epi16(_mm256_load_si256((const void *)(src + j)),
                                            _mm256_load_si256((const void *)(sub + j)));
                v = _mm256_add_epi16(v, _mm256_load_si256((const void *)(add + j)));
                v = _mm256_sub_epi16(v, _mm256_load_si256((const void *)(cap + j)));
                _mm256_store_si256((void *)(dst + j), v);
            }
        }
        return;
    }
    if (o->nadd == 2 && o->nsub == 1) {
        const int16_t *a0 = pw + (size_t)o->add[0] * WIDTH;
        const int16_t *a1 = pw + (size_t)o->add[1] * WIDTH;
        const int16_t *s0 = pw + (size_t)o->sub[0] * WIDTH;
        for (int j = 0; j < WIDTH; j += 16) {
            v16u16 v = (v16u16)_mm256_load_si256((const void *)(src + j));
            v = v - (v16u16)_mm256_load_si256((const void *)(s0 + j))
                  + (v16u16)_mm256_load_si256((const void *)(a0 + j))
                  + (v16u16)_mm256_load_si256((const void *)(a1 + j));
            _mm256_store_si256((void *)(dst + j), (__m256i)v);
        }
        return;
    }
    if (o->nadd == 2 && o->nsub == 2) {
        const int16_t *a0 = pw + (size_t)o->add[0] * WIDTH;
        const int16_t *a1 = pw + (size_t)o->add[1] * WIDTH;
        const int16_t *s0 = pw + (size_t)o->sub[0] * WIDTH;
        const int16_t *s1 = pw + (size_t)o->sub[1] * WIDTH;
        for (int j = 0; j < WIDTH; j += 16) {
            v16u16 v = (v16u16)_mm256_load_si256((const void *)(src + j));
            v = v - (v16u16)_mm256_load_si256((const void *)(s0 + j))
                  + (v16u16)_mm256_load_si256((const void *)(a0 + j))
                  - (v16u16)_mm256_load_si256((const void *)(s1 + j))
                  + (v16u16)_mm256_load_si256((const void *)(a1 + j));
            _mm256_store_si256((void *)(dst + j), (__m256i)v);
        }
        return;
    }
    for (int tile = 0; tile < WIDTH; tile += 256) {
        v16u16 v[16];
        for (int k = 0; k < 16; k++) v[k] = (v16u16)_mm256_load_si256((const void *)(src + tile + k * 16));
        for (int r = 0; r < o->nadd; r++) {
            const int16_t *row = pw + (size_t)o->add[r] * WIDTH + tile;
            for (int k = 0; k < 16; k++) v[k] += (v16u16)_mm256_load_si256((const void *)(row + k * 16));
        }
        for (int r = 0; r < o->nsub; r++) {
            const int16_t *row = pw + (size_t)o->sub[r] * WIDTH + tile;
            for (int k = 0; k < 16; k++) v[k] -= (v16u16)_mm256_load_si256((const void *)(row + k * 16));
        }
        for (int k = 0; k < 16; k++) _mm256_store_si256((void *)(dst + tile + k * 16), (__m256i)v[k]);
    }
}

__attribute__((target("avx2")))
static void aux_rows_avx2(int16_t *dst, const int16_t *src, const RowOps *o) {
    const int na = o->nadd, ns = o->nsub;
    if (!na && !ns) {
        if (dst != src) memcpy(dst, src, WIDTH * sizeof(int16_t));
        return;
    }
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i bias = _mm256_set1_epi8((char)-128);
    const __m256i signs = _mm256_set1_epi16((short)-255);  /* bytes {+1, -1} */
    for (int tile = 0; tile < WIDTH; tile += 128) {
        v16u16 v[8];
        for (int k = 0; k < 8; k++) v[k] = (v16u16)_mm256_load_si256((const void *)(src + tile + k * 16));
        int ia = 0, is = 0;
        for (; ia + 1 < na; ia += 2) {
            const int8_t *r0 = aw + (size_t)o->add[ia] * WIDTH + tile;
            const int8_t *r1 = aw + (size_t)o->add[ia + 1] * WIDTH + tile;
            for (int k = 0; k < 4; k++) {
                __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                __asm__("" : "+x"(w0), "+x"(w1));  /* keep single 256-bit load per row */
                v[2 * k]     += (v16u16)_mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(w0, w1));
                v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(w0, w1));
            }
        }
        for (; is + 1 < ns; is += 2) {
            const int8_t *r0 = aw + (size_t)o->sub[is] * WIDTH + tile;
            const int8_t *r1 = aw + (size_t)o->sub[is + 1] * WIDTH + tile;
            for (int k = 0; k < 4; k++) {
                __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                __asm__("" : "+x"(w0), "+x"(w1));
                v[2 * k]     -= (v16u16)_mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(w0, w1));
                v[2 * k + 1] -= (v16u16)_mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(w0, w1));
            }
        }
        if (ia < na && is < ns) {
            const int8_t *ra = aw + (size_t)o->add[ia] * WIDTH + tile;
            const int8_t *rs = aw + (size_t)o->sub[is] * WIDTH + tile;
            for (int k = 0; k < 4; k++) {
                __m256i ua = _mm256_xor_si256(_mm256_load_si256((const void *)(ra + k * 32)), bias);
                __m256i us = _mm256_xor_si256(_mm256_load_si256((const void *)(rs + k * 32)), bias);
                __asm__("" : "+x"(ua), "+x"(us));
                v[2 * k]     += (v16u16)_mm256_maddubs_epi16(_mm256_unpacklo_epi8(ua, us), signs);
                v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(_mm256_unpackhi_epi8(ua, us), signs);
            }
        } else if (ia < na) {
            const int8_t *r0 = aw + (size_t)o->add[ia] * WIDTH + tile;
            for (int k = 0; k < 4; k++) {
                __m256i w = _mm256_load_si256((const void *)(r0 + k * 32));
                __asm__("" : "+x"(w));
                v[2 * k]     += (v16u16)_mm256_srai_epi16(_mm256_unpacklo_epi8(w, w), 8);
                v[2 * k + 1] += (v16u16)_mm256_srai_epi16(_mm256_unpackhi_epi8(w, w), 8);
            }
        } else if (is < ns) {
            const int8_t *r0 = aw + (size_t)o->sub[is] * WIDTH + tile;
            for (int k = 0; k < 4; k++) {
                __m256i w = _mm256_load_si256((const void *)(r0 + k * 32));
                __asm__("" : "+x"(w));
                v[2 * k]     -= (v16u16)_mm256_srai_epi16(_mm256_unpacklo_epi8(w, w), 8);
                v[2 * k + 1] -= (v16u16)_mm256_srai_epi16(_mm256_unpackhi_epi8(w, w), 8);
            }
        }
        for (int k = 0; k < 8; k++) _mm256_store_si256((void *)(dst + tile + k * 16), (__m256i)v[k]);
    }
}

__attribute__((target("avx512f,avx512bw")))
static void psqt_rows_avx512(int16_t *dst, const int16_t *src, const RowOps *o) {
    if (o->nadd == 1 && (o->nsub == 1 || o->nsub == 2)) {
        const int16_t *add = pw + (size_t)o->add[0] * WIDTH;
        const int16_t *sub = pw + (size_t)o->sub[0] * WIDTH;
        if (o->nsub == 1) {
            for (int j = 0; j < WIDTH; j += 32) {
                __m512i v = _mm512_sub_epi16(_mm512_load_si512(src + j), _mm512_load_si512(sub + j));
                v = _mm512_add_epi16(v, _mm512_load_si512(add + j));
                _mm512_store_si512(dst + j, v);
            }
        } else {
            const int16_t *cap = pw + (size_t)o->sub[1] * WIDTH;
            for (int j = 0; j < WIDTH; j += 32) {
                __m512i v = _mm512_sub_epi16(_mm512_load_si512(src + j), _mm512_load_si512(sub + j));
                v = _mm512_add_epi16(v, _mm512_load_si512(add + j));
                v = _mm512_sub_epi16(v, _mm512_load_si512(cap + j));
                _mm512_store_si512(dst + j, v);
            }
        }
        return;
    }
    if (o->nadd == 2 && o->nsub == 1) {
        const int16_t *a0 = pw + (size_t)o->add[0] * WIDTH;
        const int16_t *a1 = pw + (size_t)o->add[1] * WIDTH;
        const int16_t *s0 = pw + (size_t)o->sub[0] * WIDTH;
        for (int j = 0; j < WIDTH; j += 32) {
            v32u16 v = (v32u16)_mm512_load_si512(src + j);
            v = v - (v32u16)_mm512_load_si512(s0 + j)
                  + (v32u16)_mm512_load_si512(a0 + j)
                  + (v32u16)_mm512_load_si512(a1 + j);
            _mm512_store_si512(dst + j, (__m512i)v);
        }
        return;
    }
    if (o->nadd == 2 && o->nsub == 2) {
        const int16_t *a0 = pw + (size_t)o->add[0] * WIDTH;
        const int16_t *a1 = pw + (size_t)o->add[1] * WIDTH;
        const int16_t *s0 = pw + (size_t)o->sub[0] * WIDTH;
        const int16_t *s1 = pw + (size_t)o->sub[1] * WIDTH;
        for (int j = 0; j < WIDTH; j += 32) {
            v32u16 v = (v32u16)_mm512_load_si512(src + j);
            v = v - (v32u16)_mm512_load_si512(s0 + j)
                  + (v32u16)_mm512_load_si512(a0 + j)
                  - (v32u16)_mm512_load_si512(s1 + j)
                  + (v32u16)_mm512_load_si512(a1 + j);
            _mm512_store_si512(dst + j, (__m512i)v);
        }
        return;
    }
    for (int tile = 0; tile < WIDTH; tile += 512) {
        v32u16 v[16];
        for (int k = 0; k < 16; k++) v[k] = (v32u16)_mm512_load_si512((const void *)(src + tile + k * 32));
        for (int r = 0; r < o->nadd; r++) {
            const int16_t *row = pw + (size_t)o->add[r] * WIDTH + tile;
            for (int k = 0; k < 16; k++) v[k] += (v32u16)_mm512_load_si512((const void *)(row + k * 32));
        }
        for (int r = 0; r < o->nsub; r++) {
            const int16_t *row = pw + (size_t)o->sub[r] * WIDTH + tile;
            for (int k = 0; k < 16; k++) v[k] -= (v32u16)_mm512_load_si512((const void *)(row + k * 32));
        }
        for (int k = 0; k < 16; k++) _mm512_store_si512((void *)(dst + tile + k * 32), (__m512i)v[k]);
    }
}

__attribute__((target("avx512f,avx512bw")))
static void aux_rows_avx512(int16_t *dst, const int16_t *src, const RowOps *o) {
    const int na = o->nadd, ns = o->nsub;
    if (!na && !ns) {
        if (dst != src) memcpy(dst, src, WIDTH * sizeof(int16_t));
        return;
    }
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i bias = _mm512_set1_epi8((char)-128);
    const __m512i signs = _mm512_set1_epi16((short)-255);  /* bytes {+1, -1} */
    for (int tile = 0; tile < WIDTH; tile += 512) {
        v32u16 v[16];
        for (int k = 0; k < 16; k++)
            v[k] = (v32u16)_mm512_load_si512((const void *)(src + tile + k * 32));
        int ia = 0, is = 0;
        for (; ia + 1 < na; ia += 2) {
            const int8_t *r0 = aw + (size_t)o->add[ia] * WIDTH + tile;
            const int8_t *r1 = aw + (size_t)o->add[ia + 1] * WIDTH + tile;
            for (int k = 0; k < 8; k++) {
                __m512i w0 = _mm512_load_si512((const void *)(r0 + k * 64));
                __m512i w1 = _mm512_load_si512((const void *)(r1 + k * 64));
                __asm__("" : "+v"(w0), "+v"(w1));
                v[2 * k]     += (v32u16)_mm512_maddubs_epi16(ones, _mm512_unpacklo_epi8(w0, w1));
                v[2 * k + 1] += (v32u16)_mm512_maddubs_epi16(ones, _mm512_unpackhi_epi8(w0, w1));
            }
        }
        for (; is + 1 < ns; is += 2) {
            const int8_t *r0 = aw + (size_t)o->sub[is] * WIDTH + tile;
            const int8_t *r1 = aw + (size_t)o->sub[is + 1] * WIDTH + tile;
            for (int k = 0; k < 8; k++) {
                __m512i w0 = _mm512_load_si512((const void *)(r0 + k * 64));
                __m512i w1 = _mm512_load_si512((const void *)(r1 + k * 64));
                __asm__("" : "+v"(w0), "+v"(w1));
                v[2 * k]     -= (v32u16)_mm512_maddubs_epi16(ones, _mm512_unpacklo_epi8(w0, w1));
                v[2 * k + 1] -= (v32u16)_mm512_maddubs_epi16(ones, _mm512_unpackhi_epi8(w0, w1));
            }
        }
        if (ia < na && is < ns) {
            const int8_t *ra = aw + (size_t)o->add[ia] * WIDTH + tile;
            const int8_t *rs = aw + (size_t)o->sub[is] * WIDTH + tile;
            for (int k = 0; k < 8; k++) {
                __m512i ua = _mm512_xor_si512(_mm512_load_si512((const void *)(ra + k * 64)), bias);
                __m512i us = _mm512_xor_si512(_mm512_load_si512((const void *)(rs + k * 64)), bias);
                __asm__("" : "+v"(ua), "+v"(us));
                v[2 * k]     += (v32u16)_mm512_maddubs_epi16(_mm512_unpacklo_epi8(ua, us), signs);
                v[2 * k + 1] += (v32u16)_mm512_maddubs_epi16(_mm512_unpackhi_epi8(ua, us), signs);
            }
        } else if (ia < na) {
            const int8_t *r0 = aw + (size_t)o->add[ia] * WIDTH + tile;
            for (int k = 0; k < 8; k++) {
                __m512i w = _mm512_load_si512((const void *)(r0 + k * 64));
                __asm__("" : "+v"(w));
                v[2 * k]     += (v32u16)_mm512_srai_epi16(_mm512_unpacklo_epi8(w, w), 8);
                v[2 * k + 1] += (v32u16)_mm512_srai_epi16(_mm512_unpackhi_epi8(w, w), 8);
            }
        } else if (is < ns) {
            const int8_t *r0 = aw + (size_t)o->sub[is] * WIDTH + tile;
            for (int k = 0; k < 8; k++) {
                __m512i w = _mm512_load_si512((const void *)(r0 + k * 64));
                __asm__("" : "+v"(w));
                v[2 * k]     -= (v32u16)_mm512_srai_epi16(_mm512_unpacklo_epi8(w, w), 8);
                v[2 * k + 1] -= (v32u16)_mm512_srai_epi16(_mm512_unpackhi_epi8(w, w), 8);
            }
        }
        for (int k = 0; k < 16; k++)
            _mm512_store_si512((void *)(dst + tile + k * 32), (__m512i)v[k]);
    }
}

static void (*psqt_rows)(int16_t *, const int16_t *, const RowOps *) = psqt_rows_scalar;
static void (*aux_rows)(int16_t *, const int16_t *, const RowOps *) = aux_rows_scalar;

static inline uint64_t square_diff(const uint8_t *x, const uint8_t *y) {
#if defined(__AVX2__)
    __m256i e0 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const void *)x), _mm256_loadu_si256((const void *)y));
    __m256i e1 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const void *)(x + 32)), _mm256_loadu_si256((const void *)(y + 32)));
    uint64_t lo = (uint32_t)_mm256_movemask_epi8(e0);
    uint64_t hi = (uint32_t)_mm256_movemask_epi8(e1);
    return ~(lo | (hi << 32));
#else
    uint64_t m = 0;
    for (int i = 0; i < 4; i++) {
        __m128i e = _mm_cmpeq_epi8(_mm_loadu_si128((const void *)(x + i * 16)), _mm_loadu_si128((const void *)(y + i * 16)));
        m |= (uint64_t)(~(unsigned)_mm_movemask_epi8(e) & 0xffffu) << (i * 16);
    }
    return m;
#endif
}

/* Piece-square accumulator from scratch (verification and fresh frames). */
static void psqt_scratch(Frame *f, int p) {
    uint32_t add[32];
    int n = 0;
    for (int sq = 0; sq < 64; sq++)
        if (f->squares[sq] != EMPTY_SQUARE) add[n++] = psqt_index(f->bucket[p], f->view[p], f->squares[sq], sq, p);
    RowOps ops = {add, NULL, n, 0};
    psqt_rows(f->psqt[p], bias, &ops);
}

/* Piece-square accumulator through the bucket cache: only the squares that
 * differ from the cached position of this bucket are updated. */
static void psqt_cached(Frame *f, int p) {
    CacheEntry *e = &bucket_cache[p][f->bucket[p] * 2 + ((f->view[p] & 7) != 0)];
    uint32_t add[64], sub[64];
    int na = 0, ns = 0;
    for (uint64_t diff = square_diff(e->squares, f->squares); diff; diff &= diff - 1) {
        int sq = __builtin_ctzll(diff), before = e->squares[sq], after = f->squares[sq];
        if (before != EMPTY_SQUARE) { uint32_t id = psqt_index(f->bucket[p], f->view[p], before, sq, p); sub[ns++] = id; __builtin_prefetch(pw + (size_t)id * WIDTH, 0, 3); }
        if (after != EMPTY_SQUARE) { uint32_t id = psqt_index(f->bucket[p], f->view[p], after, sq, p); add[na++] = id; __builtin_prefetch(pw + (size_t)id * WIDTH, 0, 3); }
    }
    RowOps ops = {add, sub, na, ns};
    psqt_rows(e->acc, e->acc, &ops);
    memcpy(e->squares, f->squares, 64);
    memcpy(f->psqt[p], e->acc, sizeof e->acc);
}

static void threats_scratch(Frame *f, int p) {
    uint32_t add[CAP];
    int fl = f->view[p], n = 0;
    for (Bitboard l = f->men; l; l &= l - 1) {
        int from = __builtin_ctzll(l), ap = f->squares[from];
        Bitboard t = attacks(ap, from, f->occ) & victim_mask(f, ap % 6);
        if (t) n = emit_targets_one(f, from, ap, t, p, fl, add, n);
    }
    n = pawn_pairs(f, f->pawns, p, add, n);
    RowOps ops = {add, NULL, n, 0};
    aux_rows(f->thr[p], zero_acc, &ops);
}

static void build_frame(Frame *f, const Board *b, const Frame *old, bool use_cache) {
    memcpy(f->squares, b->piece_on, 64);
    f->occ = b->occ_all;
    f->men = b->occ_all & ~(b->pieces[0][KING] | b->pieces[1][KING]);
    f->wpawns = b->pieces[0][PAWN];
    f->bpawns = b->pieces[1][PAWN];
    f->pawns = f->wpawns | f->bpawns;
    f->knights = b->pieces[0][KNIGHT] | b->pieces[1][KNIGHT];
    Bitboard queens = b->pieces[0][QUEEN] | b->pieces[1][QUEEN];
    f->diag = b->pieces[0][BISHOP] | b->pieces[1][BISHOP] | queens;
    f->orth = b->pieces[0][ROOK] | b->pieces[1][ROOK] | queens;
    for (int p = 0; p < 2; p++) {
        int king = lsb(b->pieces[p][KING]) ^ (p ? 56 : 0), mirror = (king & 7) >= 4 ? 7 : 0;
        f->view[p] = (uint8_t)((p ? 56 : 0) ^ mirror);
        f->bucket[p] = geometry[(king >> 3) * 4 + ((king ^ mirror) & 7)];
    }

    uint64_t changed = 0;
    Bitboard affected_u = 0;
    if (old) {
        changed = square_diff(old->squares, b->piece_on);
        for (Bitboard c = changed; c; c &= c - 1) {
            int sq = __builtin_ctzll(c);
            affected_u |= (knight_attack_table[sq] & old->knights)
                        | (pawn_attack_table[1][sq] & old->wpawns)
                        | (pawn_attack_table[0][sq] & old->bpawns);
            if (bishop_empty_attacks[sq] & old->diag)
                affected_u |= bishop_attacks(sq, old->occ) & old->diag;
            if (rook_empty_attacks[sq] & old->orth)
                affected_u |= rook_attacks(sq, old->occ) & old->orth;
        }
        affected_u &= ~changed;
    }

    /* Piece-square part. */
    for (int p = 0; p < 2; p++) {
        if (old && old->view[p] == f->view[p] && old->bucket[p] == f->bucket[p]) {
            uint32_t add[64], sub[64];
            int na = 0, ns = 0;
            for (uint64_t left = changed; left; left &= left - 1) {
                int sq = __builtin_ctzll(left), before = old->squares[sq], after = b->piece_on[sq];
                if (before != EMPTY_SQUARE) { uint32_t id = psqt_index(f->bucket[p], f->view[p], before, sq, p); sub[ns++] = id; __builtin_prefetch(pw + (size_t)id * WIDTH, 0, 3); }
                if (after != EMPTY_SQUARE) { uint32_t id = psqt_index(f->bucket[p], f->view[p], after, sq, p); add[na++] = id; __builtin_prefetch(pw + (size_t)id * WIDTH, 0, 3); }
            }
            RowOps ops = {add, sub, na, ns};
            psqt_rows(f->psqt[p], old->psqt[p], &ops);
        } else if (use_cache) {
            psqt_cached(f, p);
        } else {
            psqt_scratch(f, p);
        }
    }

    /* Threat part: share bitboard scanning across both perspectives when neither king flipped. */
    if (old && old->view[0] == f->view[0] && old->view[1] == f->view[1]) {
        uint32_t add0[CAP + 1], sub0[CAP + 1], add1[CAP + 1], sub1[CAP + 1];
        int na0 = 0, ns0 = 0, na1 = 0, ns1 = 0;
        edge_deltas_both(f, old, changed, affected_u, add0, &na0, add1, &na1, sub0, &ns0, sub1, &ns1);
        pawn_pairs_both(f, changed, add0, &na0, add1, &na1);
        pawn_pairs_both(old, changed, sub0, &ns0, sub1, &ns1);
        RowOps ops0 = {add0, sub0, na0, ns0};
        RowOps ops1 = {add1, sub1, na1, ns1};
        aux_rows(f->thr[0], old->thr[0], &ops0);
        aux_rows(f->thr[1], old->thr[1], &ops1);
    } else {
        for (int p = 0; p < 2; p++) {
            if (old && old->view[p] == f->view[p]) {
                uint32_t add[CAP], sub[CAP];
                int na = 0, ns = 0;
                edge_deltas_one(f, old, changed, affected_u, p, add, &na, sub, &ns);
                na = pawn_pairs(f, changed, p, add, na);
                ns = pawn_pairs(old, changed, p, sub, ns);
                RowOps ops = {add, sub, na, ns};
                aux_rows(f->thr[p], old->thr[p], &ops);
            } else {
                threats_scratch(f, p);
            }
        }
    }
    f->ready = true;
    f->output_mask = 0;
}

static Frame *sync_frame(const Board *b, Frame *scratch, bool fresh) {
    int idx = b->ply - base_ply;
    if (fresh || idx < 0 || idx >= FRAMES) { build_frame(scratch, b, NULL, false); return scratch; }
    idx = frame_source[idx];
    Frame *f = &frames[idx];
    if (f->ready) return f;
    const Frame *old = NULL;
    for (int i = idx - 1; i >= 0; i--) if (frames[i].ready) { old = &frames[i]; break; }
    build_frame(f, b, old, true);
    return f;
}

/* ---- dense layers ---- */

static inline float hard_swish(float x) { float g = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f); return (x * g) * (1.0f / 6.0f); }

static int finish_scalar(const int32_t *s, int bucket) {
    float x[32], z[64], h[32], sum[16] = {0};
    for (int j = 0; j < 32; j++) x[j] = hard_swish(fmaf((float)s[j], 512.0f / (255.0f * 255.0f * 64.0f), b1[bucket][j]));
    memcpy(z, b2[bucket], sizeof z);
    for (int i = 0; i < 32; i++) for (int j = 0; j < 64; j++) z[j] = fmaf(x[i], w2[bucket][i][j], z[j]);
    for (int i = 0; i < 32; i++) h[i] = hard_swish(z[i]) * z[i + 32] + x[i];
    for (int i = 0; i < 32; i++) sum[i % 16] = fmaf(h[i], w3[bucket][i], sum[i % 16]);
    float t[8], u[4];
    for (int i = 0; i < 8; i++) t[i] = sum[i] + sum[i + 8];
    for (int i = 0; i < 4; i++) u[i] = t[i] + t[i + 4];
    float y = ((u[0] + u[2]) + (u[1] + u[3])) + b3[bucket];
    return (int)(y * 240.0f);
}

/* Eight-lane float head; keeps x and h in registers to avoid store-forwarding stalls. */
__attribute__((target("avx2,fma")))
static int finish_avx2(const int32_t *s, int bucket) {
    __m256 x[4], z[8];
    const __m256 zero = _mm256_setzero_ps(), three = _mm256_set1_ps(3.0f), six = _mm256_set1_ps(6.0f),
                 inv = _mm256_set1_ps(1.0f / 6.0f), scale = _mm256_set1_ps(512.0f / (255.0f * 255.0f * 64.0f));
    for (int j = 0; j < 4; j++) {
        __m256 v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const void *)(s + j * 8))), scale,
                                   _mm256_load_ps(b1[bucket] + j * 8));
        __m256 g = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(v, three), zero), six);
        x[j] = _mm256_mul_ps(_mm256_mul_ps(v, g), inv);
    }
    for (int j = 0; j < 8; j++) z[j] = _mm256_load_ps(b2[bucket] + j * 8);
    for (int g = 0; g < 4; g++) {
        __m256 lo = _mm256_permute2f128_ps(x[g], x[g], 0x00);
        __m256 hi = _mm256_permute2f128_ps(x[g], x[g], 0x11);
        __m256 b[8];
        b[0] = _mm256_permute_ps(lo, 0x00); b[1] = _mm256_permute_ps(lo, 0x55);
        b[2] = _mm256_permute_ps(lo, 0xAA); b[3] = _mm256_permute_ps(lo, 0xFF);
        b[4] = _mm256_permute_ps(hi, 0x00); b[5] = _mm256_permute_ps(hi, 0x55);
        b[6] = _mm256_permute_ps(hi, 0xAA); b[7] = _mm256_permute_ps(hi, 0xFF);
        for (int l = 0; l < 8; l++) {
            const float *w = w2[bucket][g * 8 + l];
            for (int j = 0; j < 8; j++) z[j] = _mm256_fmadd_ps(b[l], _mm256_load_ps(w + j * 8), z[j]);
        }
    }
    __m256 h[4];
    for (int j = 0; j < 4; j++) {
        __m256 g = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(z[j], three), zero), six);
        __m256 sw = _mm256_mul_ps(_mm256_mul_ps(z[j], g), inv);
        h[j] = _mm256_add_ps(_mm256_mul_ps(sw, z[j + 4]), x[j]);
    }
    __m256 a = _mm256_mul_ps(h[0], _mm256_load_ps(w3[bucket]));
    __m256 c = _mm256_mul_ps(h[1], _mm256_load_ps(w3[bucket] + 8));
    a = _mm256_fmadd_ps(h[2], _mm256_load_ps(w3[bucket] + 16), a);
    c = _mm256_fmadd_ps(h[3], _mm256_load_ps(w3[bucket] + 24), c);
    __m256 total = _mm256_add_ps(a, c);
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
    return (int)((_mm_cvtss_f32(t) + b3[bucket]) * 240.0f);
}

/* 16-lane float head; keeps x in ZMM registers and matches finish_scalar exactly. */
__attribute__((target("avx512f,avx512bw,avx2,fma")))
static int finish_avx512(const int32_t *s, int bucket) {
    const __m512 zero = _mm512_setzero_ps(), three = _mm512_set1_ps(3.0f), six = _mm512_set1_ps(6.0f),
                 inv = _mm512_set1_ps(1.0f / 6.0f), scale = _mm512_set1_ps(512.0f / (255.0f * 255.0f * 64.0f));
    __m512 x0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(s)), scale, _mm512_load_ps(b1[bucket]));
    __m512 x1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(s + 16)), scale, _mm512_load_ps(b1[bucket] + 16));
    x0 = _mm512_mul_ps(_mm512_mul_ps(x0, _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(x0, three), zero), six)), inv);
    x1 = _mm512_mul_ps(_mm512_mul_ps(x1, _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(x1, three), zero), six)), inv);
    __m512 z0 = _mm512_load_ps(b2[bucket]);
    __m512 z1 = _mm512_load_ps(b2[bucket] + 16);
    __m512 z2 = _mm512_load_ps(b2[bucket] + 32);
    __m512 z3 = _mm512_load_ps(b2[bucket] + 48);
    __m512 xs[2] = {x0, x1};
    for (int half = 0; half < 2; half++) {
        __m512 xv = xs[half];
        for (int q = 0; q < 4; q++) {
            __m512 qv = q == 0 ? _mm512_shuffle_f32x4(xv, xv, 0x00)
                      : q == 1 ? _mm512_shuffle_f32x4(xv, xv, 0x55)
                      : q == 2 ? _mm512_shuffle_f32x4(xv, xv, 0xAA)
                               : _mm512_shuffle_f32x4(xv, xv, 0xFF);
            __m512 b[4];
            b[0] = _mm512_permute_ps(qv, 0x00);
            b[1] = _mm512_permute_ps(qv, 0x55);
            b[2] = _mm512_permute_ps(qv, 0xAA);
            b[3] = _mm512_permute_ps(qv, 0xFF);
            for (int l = 0; l < 4; l++) {
                const float *w = w2[bucket][half * 16 + q * 4 + l];
                z0 = _mm512_fmadd_ps(b[l], _mm512_load_ps(w), z0);
                z1 = _mm512_fmadd_ps(b[l], _mm512_load_ps(w + 16), z1);
                z2 = _mm512_fmadd_ps(b[l], _mm512_load_ps(w + 32), z2);
                z3 = _mm512_fmadd_ps(b[l], _mm512_load_ps(w + 48), z3);
            }
        }
    }
    __m512 sw0 = _mm512_mul_ps(_mm512_mul_ps(z0, _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(z0, three), zero), six)), inv);
    __m512 sw1 = _mm512_mul_ps(_mm512_mul_ps(z1, _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(z1, three), zero), six)), inv);
    __m512 h0 = _mm512_add_ps(_mm512_mul_ps(sw0, z2), x0);
    __m512 h1 = _mm512_add_ps(_mm512_mul_ps(sw1, z3), x1);
    __m512 sum16 = _mm512_fmadd_ps(h1, _mm512_load_ps(w3[bucket] + 16), _mm512_mul_ps(h0, _mm512_load_ps(w3[bucket])));
    __m256 total = _mm256_add_ps(_mm512_castps512_ps256(sum16), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(sum16), 1)));
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
    return (int)((_mm_cvtss_f32(t) + b3[bucket]) * 240.0f);
}

static inline int output_bucket(const Board *b) { return (popcount(b->occ_all) - 2) / 4; }

/* Pairwise CReLU product of the summed accumulators, stm half first. */
static void activate_scalar(const Frame *f, const Board *b, uint8_t *x) {
    for (int p = 0; p < 2; p++) {
        int side = b->side ^ p;
        const int16_t *ps = f->psqt[side], *th = f->thr[side];
        for (int i = 0; i < HALF; i++) {
            int k = active_unpack_idx(i);
            int l = wrap(ps[k] + th[k]), r = wrap(ps[k + HALF] + th[k + HALF]);
            x[p * HALF + i] = (uint8_t)((clip(l) * clip(r)) >> 9);
        }
    }
}

static int forward_scalar(const Frame *f, const Board *b) {
    uint8_t x[WIDTH];
    activate_scalar(f, b, x);
    int32_t s[32] = {0};
    int bucket = output_bucket(b);
    for (int i = 0; i < WIDTH; i++)
        for (int j = 0; j < 32; j++) s[j] += x[i] * w1[bucket][(i / 4) * 128 + j * 4 + i % 4];
    return finish_scalar(s, bucket);
}

/* Indices of the 4-byte input groups with any nonzero byte, ascending. */
__attribute__((target("avx2")))
static inline int nonzero_groups(const uint8_t *x, uint8_t *idx) {
    const __m256i zero = _mm256_setzero_si256();
    const __m128i eight = _mm_set1_epi8(8);
    __m128i base = _mm_setzero_si128();
    int n = 0;
    for (int c = 0; c < 32; c++) {
        unsigned z = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256((const void *)(x + c * 32)), zero)));
        unsigned nz = ~z & 0xffu;
        __m128i offsets = _mm_loadl_epi64((const void *)group_indices[nz]);
        _mm_storel_epi64((void *)(idx + n), _mm_add_epi8(offsets, base));
        n += __builtin_popcount(nz);
        base = _mm_add_epi8(base, eight);
    }
    return n;
}

/* Fused pairwise CReLU activation and nonzero 4-byte group extraction.
 * Outputs lie in [0, 127], so bit 31 of each dword is always 0 and cmpgt_epi32
 * detects nonzero 4-byte groups directly in registers. idx needs +8 padding. */
__attribute__((target("avx2")))
static inline int activate_nnz_avx2(const Frame *f, const Board *b, uint8_t *x, uint8_t *idx) {
    const __m256i zero = _mm256_setzero_si256(), cap = _mm256_set1_epi16(255);
    const __m128i eight = _mm_set1_epi8(8);
    __m128i base = _mm_setzero_si128();
    int n = 0;
    for (int p = 0; p < 2; p++) {
        int side = b->side ^ p;
        const int16_t *ps = f->psqt[side], *th = f->thr[side];
        for (int i = 0; i < HALF; i += 32) {
            __m256i l0 = _mm256_add_epi16(_mm256_load_si256((const void *)(ps + i)), _mm256_load_si256((const void *)(th + i)));
            __m256i l1 = _mm256_add_epi16(_mm256_load_si256((const void *)(ps + i + 16)), _mm256_load_si256((const void *)(th + i + 16)));
            __m256i r0 = _mm256_add_epi16(_mm256_load_si256((const void *)(ps + i + HALF)), _mm256_load_si256((const void *)(th + i + HALF)));
            __m256i r1 = _mm256_add_epi16(_mm256_load_si256((const void *)(ps + i + HALF + 16)), _mm256_load_si256((const void *)(th + i + HALF + 16)));
            l0 = _mm256_slli_epi16(_mm256_min_epi16(_mm256_max_epi16(l0, zero), cap), 7);
            l1 = _mm256_slli_epi16(_mm256_min_epi16(_mm256_max_epi16(l1, zero), cap), 7);
            r0 = _mm256_min_epi16(r0, cap);
            r1 = _mm256_min_epi16(r1, cap);
            __m256i packed = _mm256_packus_epi16(_mm256_mulhi_epi16(l0, r0), _mm256_mulhi_epi16(l1, r1));
            _mm256_store_si256((void *)(x + p * HALF + i), packed);
            unsigned nz = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(packed, zero)));
            __m128i offsets = _mm_loadl_epi64((const void *)group_indices[nz]);
            _mm_storel_epi64((void *)(idx + n), _mm_add_epi8(offsets, base));
            n += __builtin_popcount(nz);
            base = _mm_add_epi8(base, eight);
        }
    }
    return n;
}

/* 512-bit fused activation + NNZ in pure natural order (zero permutes).
 * idx needs +16 padding. */
__attribute__((target("avx512f,avx512bw")))
static inline int activate_nnz_avx512(const Frame *f, const Board *b, uint8_t *x, uint8_t *idx) {
    const __m512i zero = _mm512_setzero_si512(), cap = _mm512_set1_epi16(255);
    const __m128i eight = _mm_set1_epi8(8);
    __m128i base = _mm_setzero_si128();
    int n = 0;
    for (int p = 0; p < 2; p++) {
        int side = b->side ^ p;
        const int16_t *ps = f->psqt[side], *th = f->thr[side];
        for (int i = 0; i < HALF; i += 64) {
            __m512i l0 = _mm512_add_epi16(_mm512_load_si512((const void *)(ps + i)), _mm512_load_si512((const void *)(th + i)));
            __m512i l1 = _mm512_add_epi16(_mm512_load_si512((const void *)(ps + i + 32)), _mm512_load_si512((const void *)(th + i + 32)));
            __m512i r0 = _mm512_add_epi16(_mm512_load_si512((const void *)(ps + i + HALF)), _mm512_load_si512((const void *)(th + i + HALF)));
            __m512i r1 = _mm512_add_epi16(_mm512_load_si512((const void *)(ps + i + HALF + 32)), _mm512_load_si512((const void *)(th + i + HALF + 32)));
            l0 = _mm512_slli_epi16(_mm512_min_epi16(_mm512_max_epi16(l0, zero), cap), 7);
            l1 = _mm512_slli_epi16(_mm512_min_epi16(_mm512_max_epi16(l1, zero), cap), 7);
            r0 = _mm512_min_epi16(r0, cap);
            r1 = _mm512_min_epi16(r1, cap);
            __m512i packed = _mm512_packus_epi16(_mm512_mulhi_epi16(l0, r0), _mm512_mulhi_epi16(l1, r1));
            _mm512_store_si512((void *)(x + p * HALF + i), packed);
            unsigned nz = (unsigned)_mm512_cmpgt_epi32_mask(packed, zero);
            unsigned lo = nz & 0xffu, hi = nz >> 8;
            __m128i o0 = _mm_loadl_epi64((const void *)group_indices[lo]);
            _mm_storel_epi64((void *)(idx + n), _mm_add_epi8(o0, base));
            n += __builtin_popcount(lo);
            base = _mm_add_epi8(base, eight);
            __m128i o1 = _mm_loadl_epi64((const void *)group_indices[hi]);
            _mm_storel_epi64((void *)(idx + n), _mm_add_epi8(o1, base));
            n += __builtin_popcount(hi);
            base = _mm_add_epi8(base, eight);
        }
    }
    return n;
}

__attribute__((target("avx2,fma")))
static int forward_avx2(const Frame *f, const Board *b) {
    _Alignas(32) uint8_t x[WIDTH];
    uint8_t idx[256 + 16];
    int ng = activate_nnz_avx2(f, b, x, idx);
    int bucket = output_bucket(b);
    const int8_t *wp = w1[bucket];
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();
    __m256i t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi16(1);
    int gi = 0;
#if defined(__GNUC__) && !defined(__clang__)
    __asm__("" : "+r"(wp));
#endif
    if (w1_pair_safe[bucket]) {
        /* When |w1| <= 64 and x <= 127, two maddubs_epi16 results sum within
         * int16_t (+/-32512), halving pmaddwd instructions exactly. */
        for (; gi + 3 < ng; gi += 4) {
            int g0 = idx[gi], g1 = idx[gi + 1], g2 = idx[gi + 2], g3 = idx[gi + 3];
            uint32_t b0, b1_, b2, b3_;
            memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
            memcpy(&b2, x + g2 * 4, 4); memcpy(&b3_, x + g3 * 4, 4);
            __m256i in0 = _mm256_set1_epi32((int)b0), in1 = _mm256_set1_epi32((int)b1_);
            __m256i in2 = _mm256_set1_epi32((int)b2), in3 = _mm256_set1_epi32((int)b3_);
            const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
            const int8_t *w2 = wp + g2 * 128, *w3_ = wp + g3 * 128;
            __m256i p01, p23;
            p01 = _mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0))),
                                   _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_))));
            p23 = _mm256_add_epi16(_mm256_maddubs_epi16(in2, _mm256_load_si256((const void *)(w2))),
                                   _mm256_maddubs_epi16(in3, _mm256_load_si256((const void *)(w3_))));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(p01, one));
            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(p23, one));

            p01 = _mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 32))),
                                   _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 32))));
            p23 = _mm256_add_epi16(_mm256_maddubs_epi16(in2, _mm256_load_si256((const void *)(w2 + 32))),
                                   _mm256_maddubs_epi16(in3, _mm256_load_si256((const void *)(w3_ + 32))));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p01, one));
            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(p23, one));

            p01 = _mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 64))),
                                   _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 64))));
            p23 = _mm256_add_epi16(_mm256_maddubs_epi16(in2, _mm256_load_si256((const void *)(w2 + 64))),
                                   _mm256_maddubs_epi16(in3, _mm256_load_si256((const void *)(w3_ + 64))));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(p01, one));
            t2 = _mm256_add_epi32(t2, _mm256_madd_epi16(p23, one));

            p01 = _mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 96))),
                                   _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 96))));
            p23 = _mm256_add_epi16(_mm256_maddubs_epi16(in2, _mm256_load_si256((const void *)(w2 + 96))),
                                   _mm256_maddubs_epi16(in3, _mm256_load_si256((const void *)(w3_ + 96))));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(p01, one));
            t3 = _mm256_add_epi32(t3, _mm256_madd_epi16(p23, one));
        }
        for (; gi + 1 < ng; gi += 2) {
            int g0 = idx[gi], g1 = idx[gi + 1];
            uint32_t b0, b1_;
            memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
            __m256i in0 = _mm256_set1_epi32((int)b0), in1 = _mm256_set1_epi32((int)b1_);
            const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0))),
                                                                         _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_)))), one));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 32))),
                                                                         _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 32)))), one));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 64))),
                                                                         _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 64)))), one));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 96))),
                                                                         _mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 96)))), one));
        }
    } else {
        for (; gi + 1 < ng; gi += 2) {
            int g0 = idx[gi], g1 = idx[gi + 1];
            uint32_t b0, bb1;
            memcpy(&b0, x + g0 * 4, 4); memcpy(&bb1, x + g1 * 4, 4);
            __m256i in0 = _mm256_set1_epi32((int)b0), in1 = _mm256_set1_epi32((int)bb1);
            const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0))), one));
            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(_mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_))), one));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 32))), one));
            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(_mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 32))), one));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 64))), one));
            t2 = _mm256_add_epi32(t2, _mm256_madd_epi16(_mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 64))), one));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256((const void *)(w0 + 96))), one));
            t3 = _mm256_add_epi32(t3, _mm256_madd_epi16(_mm256_maddubs_epi16(in1, _mm256_load_si256((const void *)(w1_ + 96))), one));
        }
    }
    for (; gi < ng; gi++) {
        int g = idx[gi];
        uint32_t bits;
        memcpy(&bits, x + g * 4, 4);
        __m256i in = _mm256_set1_epi32((int)bits);
        const int8_t *w = wp + g * 128;
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_load_si256((const void *)(w))), one));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_load_si256((const void *)(w + 32))), one));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_load_si256((const void *)(w + 64))), one));
        s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(in, _mm256_load_si256((const void *)(w + 96))), one));
    }
    _Alignas(64) int32_t sums[32];
    _mm256_store_si256((void *)(sums), _mm256_add_epi32(s0, t0));
    _mm256_store_si256((void *)(sums + 8), _mm256_add_epi32(s1, t1));
    _mm256_store_si256((void *)(sums + 16), _mm256_add_epi32(s2, t2));
    _mm256_store_si256((void *)(sums + 24), _mm256_add_epi32(s3, t3));
    return finish_avx2(sums, bucket);
}

/* 512-bit non-VNNI L1 kernel for AVX-512F/BW CPUs. */
__attribute__((target("avx512f,avx512bw,avx2,fma")))
static int forward_avx512(const Frame *f, const Board *b) {
    _Alignas(64) uint8_t x[WIDTH];
    uint8_t idx[256 + 16];
    int ng = activate_nnz_avx512(f, b, x, idx);
    int bucket = output_bucket(b);
    const int8_t *wp = w1[bucket];
    __m512i lo0 = _mm512_setzero_si512(), hi0 = _mm512_setzero_si512();
    __m512i lo1 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi16(1);
    int gi = 0;
    if (w1_pair_safe[bucket]) {
        for (; gi + 3 < ng; gi += 4) {
            int g0 = idx[gi], g1 = idx[gi + 1], g2 = idx[gi + 2], g3 = idx[gi + 3];
            uint32_t b0, b1_, b2, b3_;
            memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
            memcpy(&b2, x + g2 * 4, 4); memcpy(&b3_, x + g3 * 4, 4);
            __m512i in0 = _mm512_set1_epi32((int)b0), in1 = _mm512_set1_epi32((int)b1_);
            __m512i in2 = _mm512_set1_epi32((int)b2), in3 = _mm512_set1_epi32((int)b3_);
            const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
            const int8_t *w2 = wp + g2 * 128, *w3_ = wp + g3 * 128;
            __m512i p01 = _mm512_add_epi16(_mm512_maddubs_epi16(in0, _mm512_load_si512((const void *)w0)),
                                           _mm512_maddubs_epi16(in1, _mm512_load_si512((const void *)w1_)));
            __m512i p23 = _mm512_add_epi16(_mm512_maddubs_epi16(in2, _mm512_load_si512((const void *)w2)),
                                           _mm512_maddubs_epi16(in3, _mm512_load_si512((const void *)w3_)));
            lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(p01, one));
            lo1 = _mm512_add_epi32(lo1, _mm512_madd_epi16(p23, one));

            p01 = _mm512_add_epi16(_mm512_maddubs_epi16(in0, _mm512_load_si512((const void *)(w0 + 64))),
                                   _mm512_maddubs_epi16(in1, _mm512_load_si512((const void *)(w1_ + 64))));
            p23 = _mm512_add_epi16(_mm512_maddubs_epi16(in2, _mm512_load_si512((const void *)(w2 + 64))),
                                   _mm512_maddubs_epi16(in3, _mm512_load_si512((const void *)(w3_ + 64))));
            hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(p01, one));
            hi1 = _mm512_add_epi32(hi1, _mm512_madd_epi16(p23, one));
        }
        for (; gi + 1 < ng; gi += 2) {
            int g0 = idx[gi], g1 = idx[gi + 1];
            uint32_t b0, b1_;
            memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
            __m512i in0 = _mm512_set1_epi32((int)b0), in1 = _mm512_set1_epi32((int)b1_);
            const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
            lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(in0, _mm512_load_si512((const void *)w0)),
                                                                            _mm512_maddubs_epi16(in1, _mm512_load_si512((const void *)w1_))), one));
            hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(_mm512_add_epi16(_mm512_maddubs_epi16(in0, _mm512_load_si512((const void *)(w0 + 64))),
                                                                            _mm512_maddubs_epi16(in1, _mm512_load_si512((const void *)(w1_ + 64)))), one));
        }
    } else {
        for (; gi + 1 < ng; gi += 2) {
            int g0 = idx[gi], g1 = idx[gi + 1];
            uint32_t b0, b1_;
            memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
            __m512i in0 = _mm512_set1_epi32((int)b0), in1 = _mm512_set1_epi32((int)b1_);
            const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
            lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(_mm512_maddubs_epi16(in0, _mm512_load_si512((const void *)w0)), one));
            hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(_mm512_maddubs_epi16(in0, _mm512_load_si512((const void *)(w0 + 64))), one));
            lo1 = _mm512_add_epi32(lo1, _mm512_madd_epi16(_mm512_maddubs_epi16(in1, _mm512_load_si512((const void *)w1_)), one));
            hi1 = _mm512_add_epi32(hi1, _mm512_madd_epi16(_mm512_maddubs_epi16(in1, _mm512_load_si512((const void *)(w1_ + 64))), one));
        }
    }
    for (; gi < ng; gi++) {
        int g = idx[gi];
        uint32_t bits;
        memcpy(&bits, x + g * 4, 4);
        __m512i in = _mm512_set1_epi32((int)bits);
        const int8_t *w = wp + g * 128;
        lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(_mm512_maddubs_epi16(in, _mm512_load_si512((const void *)w)), one));
        hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(_mm512_maddubs_epi16(in, _mm512_load_si512((const void *)(w + 64))), one));
    }
    _Alignas(64) int32_t sums[32];
    _mm512_store_si512(sums, _mm512_add_epi32(lo0, lo1));
    _mm512_store_si512(sums + 16, _mm512_add_epi32(hi0, hi1));
    return finish_avx512(sums, bucket);
}

/* 256-bit dot products also serve CPUs without 512-bit vector support. */
__attribute__((target("avx2,avxvnni,fma")))
static int forward_avxvnni(const Frame *f, const Board *b) {
    _Alignas(32) uint8_t x[WIDTH];
    uint8_t idx[256 + 16];
    int ng = activate_nnz_avx2(f, b, x, idx);
    int bucket = output_bucket(b);
    const int8_t *wp = w1[bucket];
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();
    __m256i t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
    int gi = 0;
    for (; gi + 3 < ng; gi += 4) {
        int g0 = idx[gi], g1 = idx[gi + 1], g2 = idx[gi + 2], g3 = idx[gi + 3];
        uint32_t b0, b1_, b2, b3_;
        memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
        memcpy(&b2, x + g2 * 4, 4); memcpy(&b3_, x + g3 * 4, 4);
        __m256i in0 = _mm256_set1_epi32((int)b0), in1 = _mm256_set1_epi32((int)b1_);
        __m256i in2 = _mm256_set1_epi32((int)b2), in3 = _mm256_set1_epi32((int)b3_);
        const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
        const int8_t *w2 = wp + g2 * 128, *w3_ = wp + g3 * 128;
        s0 = _mm256_dpbusd_avx_epi32(s0, in0, _mm256_load_si256((const void *)(w0)));
        s1 = _mm256_dpbusd_avx_epi32(s1, in0, _mm256_load_si256((const void *)(w0 + 32)));
        s2 = _mm256_dpbusd_avx_epi32(s2, in0, _mm256_load_si256((const void *)(w0 + 64)));
        s3 = _mm256_dpbusd_avx_epi32(s3, in0, _mm256_load_si256((const void *)(w0 + 96)));
        t0 = _mm256_dpbusd_avx_epi32(t0, in1, _mm256_load_si256((const void *)(w1_)));
        t1 = _mm256_dpbusd_avx_epi32(t1, in1, _mm256_load_si256((const void *)(w1_ + 32)));
        t2 = _mm256_dpbusd_avx_epi32(t2, in1, _mm256_load_si256((const void *)(w1_ + 64)));
        t3 = _mm256_dpbusd_avx_epi32(t3, in1, _mm256_load_si256((const void *)(w1_ + 96)));
        s0 = _mm256_dpbusd_avx_epi32(s0, in2, _mm256_load_si256((const void *)(w2)));
        s1 = _mm256_dpbusd_avx_epi32(s1, in2, _mm256_load_si256((const void *)(w2 + 32)));
        s2 = _mm256_dpbusd_avx_epi32(s2, in2, _mm256_load_si256((const void *)(w2 + 64)));
        s3 = _mm256_dpbusd_avx_epi32(s3, in2, _mm256_load_si256((const void *)(w2 + 96)));
        t0 = _mm256_dpbusd_avx_epi32(t0, in3, _mm256_load_si256((const void *)(w3_)));
        t1 = _mm256_dpbusd_avx_epi32(t1, in3, _mm256_load_si256((const void *)(w3_ + 32)));
        t2 = _mm256_dpbusd_avx_epi32(t2, in3, _mm256_load_si256((const void *)(w3_ + 64)));
        t3 = _mm256_dpbusd_avx_epi32(t3, in3, _mm256_load_si256((const void *)(w3_ + 96)));
    }
    for (; gi + 1 < ng; gi += 2) {
        int g0 = idx[gi], g1 = idx[gi + 1];
        uint32_t b0, b1_;
        memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
        __m256i in0 = _mm256_set1_epi32((int)b0), in1 = _mm256_set1_epi32((int)b1_);
        const int8_t *w0 = wp + g0 * 128, *w1_ = wp + g1 * 128;
        s0 = _mm256_dpbusd_avx_epi32(s0, in0, _mm256_load_si256((const void *)(w0)));
        s1 = _mm256_dpbusd_avx_epi32(s1, in0, _mm256_load_si256((const void *)(w0 + 32)));
        s2 = _mm256_dpbusd_avx_epi32(s2, in0, _mm256_load_si256((const void *)(w0 + 64)));
        s3 = _mm256_dpbusd_avx_epi32(s3, in0, _mm256_load_si256((const void *)(w0 + 96)));
        t0 = _mm256_dpbusd_avx_epi32(t0, in1, _mm256_load_si256((const void *)(w1_)));
        t1 = _mm256_dpbusd_avx_epi32(t1, in1, _mm256_load_si256((const void *)(w1_ + 32)));
        t2 = _mm256_dpbusd_avx_epi32(t2, in1, _mm256_load_si256((const void *)(w1_ + 64)));
        t3 = _mm256_dpbusd_avx_epi32(t3, in1, _mm256_load_si256((const void *)(w1_ + 96)));
    }
    for (; gi < ng; gi++) {
        int g = idx[gi];
        uint32_t bits;
        memcpy(&bits, x + g * 4, 4);
        __m256i in = _mm256_set1_epi32((int)bits);
        const int8_t *w = wp + g * 128;
        s0 = _mm256_dpbusd_avx_epi32(s0, in, _mm256_load_si256((const void *)(w)));
        s1 = _mm256_dpbusd_avx_epi32(s1, in, _mm256_load_si256((const void *)(w + 32)));
        s2 = _mm256_dpbusd_avx_epi32(s2, in, _mm256_load_si256((const void *)(w + 64)));
        s3 = _mm256_dpbusd_avx_epi32(s3, in, _mm256_load_si256((const void *)(w + 96)));
    }
    _Alignas(64) int32_t sums[32];
    _mm256_store_si256((void *)(sums), _mm256_add_epi32(s0, t0));
    _mm256_store_si256((void *)(sums + 8), _mm256_add_epi32(s1, t1));
    _mm256_store_si256((void *)(sums + 16), _mm256_add_epi32(s2, t2));
    _mm256_store_si256((void *)(sums + 24), _mm256_add_epi32(s3, t3));
    return finish_avx2(sums, bucket);
}

__attribute__((target("avx512f,avx512bw,avx512vnni,avx2,fma")))
static int forward_vnni(const Frame *f, const Board *b) {
    _Alignas(64) uint8_t x[WIDTH];
    uint8_t idx[256 + 16];
    int ng = activate_nnz_avx512(f, b, x, idx);
    int bucket = output_bucket(b);
    const int8_t *wp = w1[bucket];
    __m512i lo0 = _mm512_setzero_si512(), hi0 = _mm512_setzero_si512();
    __m512i lo1 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
    __m512i lo2 = _mm512_setzero_si512(), hi2 = _mm512_setzero_si512();
    __m512i lo3 = _mm512_setzero_si512(), hi3 = _mm512_setzero_si512();
    int gi = 0;
    for (; gi + 3 < ng; gi += 4) {
        int g0 = idx[gi], g1 = idx[gi + 1], g2 = idx[gi + 2], g3 = idx[gi + 3];
        uint32_t b0, b1_, b2, b3_;
        memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
        memcpy(&b2, x + g2 * 4, 4); memcpy(&b3_, x + g3 * 4, 4);
        __m512i in0 = _mm512_set1_epi32((int)b0), in1 = _mm512_set1_epi32((int)b1_);
        __m512i in2 = _mm512_set1_epi32((int)b2), in3 = _mm512_set1_epi32((int)b3_);
        lo0 = _mm512_dpbusd_epi32(lo0, in0, _mm512_load_si512((const void *)(wp + g0 * 128)));
        hi0 = _mm512_dpbusd_epi32(hi0, in0, _mm512_load_si512((const void *)(wp + g0 * 128 + 64)));
        lo1 = _mm512_dpbusd_epi32(lo1, in1, _mm512_load_si512((const void *)(wp + g1 * 128)));
        hi1 = _mm512_dpbusd_epi32(hi1, in1, _mm512_load_si512((const void *)(wp + g1 * 128 + 64)));
        lo2 = _mm512_dpbusd_epi32(lo2, in2, _mm512_load_si512((const void *)(wp + g2 * 128)));
        hi2 = _mm512_dpbusd_epi32(hi2, in2, _mm512_load_si512((const void *)(wp + g2 * 128 + 64)));
        lo3 = _mm512_dpbusd_epi32(lo3, in3, _mm512_load_si512((const void *)(wp + g3 * 128)));
        hi3 = _mm512_dpbusd_epi32(hi3, in3, _mm512_load_si512((const void *)(wp + g3 * 128 + 64)));
    }
    for (; gi + 1 < ng; gi += 2) {
        int g0 = idx[gi], g1 = idx[gi + 1];
        uint32_t b0, b1_;
        memcpy(&b0, x + g0 * 4, 4); memcpy(&b1_, x + g1 * 4, 4);
        __m512i in0 = _mm512_set1_epi32((int)b0), in1 = _mm512_set1_epi32((int)b1_);
        lo0 = _mm512_dpbusd_epi32(lo0, in0, _mm512_load_si512((const void *)(wp + g0 * 128)));
        hi0 = _mm512_dpbusd_epi32(hi0, in0, _mm512_load_si512((const void *)(wp + g0 * 128 + 64)));
        lo1 = _mm512_dpbusd_epi32(lo1, in1, _mm512_load_si512((const void *)(wp + g1 * 128)));
        hi1 = _mm512_dpbusd_epi32(hi1, in1, _mm512_load_si512((const void *)(wp + g1 * 128 + 64)));
    }
    for (; gi < ng; gi++) {
        int g = idx[gi];
        uint32_t bits;
        memcpy(&bits, x + g * 4, 4);
        __m512i in = _mm512_set1_epi32((int)bits);
        lo0 = _mm512_dpbusd_epi32(lo0, in, _mm512_load_si512((const void *)(wp + g * 128)));
        hi0 = _mm512_dpbusd_epi32(hi0, in, _mm512_load_si512((const void *)(wp + g * 128 + 64)));
    }
    _Alignas(64) int32_t sums[32];
    lo0 = _mm512_add_epi32(_mm512_add_epi32(lo0, lo1), _mm512_add_epi32(lo2, lo3));
    hi0 = _mm512_add_epi32(_mm512_add_epi32(hi0, hi1), _mm512_add_epi32(hi2, hi3));
    _mm512_store_si512(sums, lo0);
    _mm512_store_si512(sums + 16, hi0);
    return finish_avx512(sums, bucket);
}

static int (*forward)(const Frame *, const Board *) = forward_scalar;

/* ---- loading ---- */

static bool valid_order(void) {
    bool seen[HALF] = {false};
    for (int i = 0; i < HALF; i++) {
        if (neuron_order[i] >= HALF || seen[neuron_order[i]]) return false;
        seen[neuron_order[i]] = true;
    }
    return true;
}

bool net_load(const unsigned char *bytes, size_t count) {
    if (count != NET_BYTES) return false;
    /* f32 parameters must be finite before installing anything. */
    for (size_t i = L1B_OFFSET; i < count; i += 4) {
        float v;
        memcpy(&v, bytes + i, 4);
        if (!isfinite(v)) return false;
    }
    const size_t page = (size_t)2 << 20;
    size_t size = (count + page - 1) & ~(page - 1);
    unsigned char *fresh = rv_aligned_alloc(page, size);
    if (!fresh) return false;
#ifdef __linux__
    madvise(fresh, size, MADV_HUGEPAGE);   /* the weights are read at random: avoid TLB misses */
    for (size_t off = 0; off < size; off += page)
        ((volatile unsigned char *)fresh)[off] = 0;
    (void)madvise(fresh, size, MADV_COLLAPSE);
#endif
    bool use_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    net_avx512_pack = use_avx512;
    /* Feature columns are stored in neuron_order: column j holds neuron order[j]. */
    bool permute = valid_order();
    uint16_t col[WIDTH];
    for (int j = 0; j < HALF; j++) {
        col[j] = permute ? neuron_order[j] : (uint16_t)j;
        col[j + HALF] = (uint16_t)(col[j] + HALF);
    }
    for (size_t r = 0; r < AUX; r++) {
        const int8_t *src = (const int8_t *)bytes + r * WIDTH;
        int8_t *dst = (int8_t *)fresh + r * WIDTH;
        for (int j = 0; j < WIDTH; j++) dst[j] = src[col[j]];
    }
    for (size_t r = 0; r < PSQT + 1; r++) {   /* piece-square rows and the bias row */
        int16_t src[WIDTH], dst[WIDTH];
        memcpy(src, bytes + AUX_BYTES + r * WIDTH * 2, sizeof src);
        for (int j = 0; j < WIDTH; j++) dst[j] = src[col[active_pack_idx(j)]];
        memcpy(fresh + AUX_BYTES + r * WIDTH * 2, dst, sizeof dst);
    }
#ifdef __linux__
    (void)mlock(fresh, size);              /* best-effort pin if RLIMIT_MEMLOCK permits */
#endif
    for (int bucket = 0; bucket < 8; bucket++) {
        bool pair_safe = true;
        for (int i = 0; i < WIDTH; i++)
            for (int j = 0; j < 32; j++) {
                int8_t v = (int8_t)bytes[L1_OFFSET + ((size_t)col[i] * 8 + bucket) * 32 + j];
                if (v < -64 || v > 64) pair_safe = false;
                w1[bucket][i / 4 * 128 + j * 4 + i % 4] = v;
            }
        w1_pair_safe[bucket] = pair_safe;
        memcpy(b1[bucket], bytes + L1B_OFFSET + bucket * 32 * 4, 32 * 4);
        for (int i = 0; i < 32; i++) memcpy(w2[bucket][i], bytes + L2_OFFSET + (i * 8 + bucket) * 64 * 4, 64 * 4);
        memcpy(b2[bucket], bytes + L2B_OFFSET + bucket * 64 * 4, 64 * 4);
        for (int i = 0; i < 32; i++) memcpy(&w3[bucket][i], bytes + L3_OFFSET + (i * 8 + bucket) * 4, 4);
        memcpy(&b3[bucket], bytes + L3B_OFFSET + bucket * 4, 4);
    }
#ifdef __linux__
    if (data && data_size) (void)munlock(data, data_size);
#endif
    rv_aligned_free(data);
    data = fresh;
    data_size = size;
    aw = (const int8_t *)data;
    pw = (const int16_t *)(data + AUX_BYTES);
    bias = (const int16_t *)(data + BIAS_OFFSET);
    feature_tables();
    psqt_rows = psqt_rows_scalar;
    aux_rows = aux_rows_scalar;
    forward = forward_scalar;
    net_tier = "scalar";
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        psqt_rows = psqt_rows_avx2;
        aux_rows = aux_rows_avx2;
        forward = forward_avx2;
        net_tier = "avx2";
        if (__builtin_cpu_supports("avxvnni")) {
            forward = forward_avxvnni;
            net_tier = "avx-vnni";
        }
    }
    if (use_avx512) {
        psqt_rows = psqt_rows_avx512;
        aux_rows = aux_rows_avx512;
        forward = forward_avx512;
        net_tier = "avx512";
        if (__builtin_cpu_supports("avx512vnni")) { forward = forward_vnni; net_tier = "avx512-vnni"; }
    }
    network_generation++;
    for (int i = 0; i < FRAMES; i++) { frames[i].ready = false; frame_source[i] = i; }
    return true;
}

void net_prepare(const Board *b) {
    base_ply = b->ply;
    for (int i = 0; i < FRAMES; i++) { frames[i].ready = false; frame_source[i] = i; }
    /* Reuse nearby positions across searches, but never across networks. */
    if (cache_generation != network_generation) {
        for (int p = 0; p < 2; p++)
            for (int e = 0; e < 32; e++) {
                memcpy(bucket_cache[p][e].acc, bias, sizeof bucket_cache[p][e].acc);
                memset(bucket_cache[p][e].squares, EMPTY_SQUARE, 64);
            }
        cache_generation = network_generation;
    }
    build_frame(&frames[0], b, NULL, true);
}

void net_push(const Board *b) {
    int i = b->ply - base_ply + 1;
    if (i > 0 && i < FRAMES) { frames[i].ready = false; frame_source[i] = i; }
}

void net_push_null(const Board *b) {
    int i = b->ply - base_ply + 1;
    if (i > 0 && i < FRAMES) {
        frames[i].ready = false;
        /* Only the side to move changes: both accumulators stay identical. */
        frame_source[i] = frame_source[i - 1];
    }
}

/* Keep the large verification frame off the ordinary evaluation stack. */
__attribute__((noinline))
static int eval_fresh(const Board *b) {
    Frame scratch;
    build_frame(&scratch, b, NULL, false);
    return forward(&scratch, b);
}

int net_eval(const Board *b, bool fresh) {
    int idx = b->ply - base_ply;
    if (fresh || idx < 0 || idx >= FRAMES) return eval_fresh(b);
    Frame *f = sync_frame(b, NULL, false);
    if (!(f->output_mask & (1 << b->side))) {
        f->output[b->side] = forward(f, b);
        f->output_mask |= 1 << b->side;
    }
    return f->output[b->side];
}
