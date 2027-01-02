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
 * Each perspective keeps a single merged int16 accumulator holding both the
 * king-bucketed piece-square part (with biases) and the un-bucketed threat
 * part (attacker->victim edges and same/adjacent-file pawn pairs, stored in
 * 4-row perspective/mirror orbits). A king move into a new bucket with the
 * same mirror applies the difference between per-bucket piece-square caches.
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
#define THREAT_ORBITS 14952
#define PP_ORBITS     390
#define PACKED_AUX    ((THREAT_ORBITS + PP_ORBITS) * 4)
#define PSQT  11264
#define CAP   512
#define FRAMES (MAX_PLY + 16)
#define AUX_BYTES        ((size_t)AUX * WIDTH)
#define PACKED_AUX_BYTES ((size_t)PACKED_AUX * WIDTH)
#define PSQT_BYTES       ((size_t)PSQT * WIDTH * 2)
#define BIAS_OFFSET      (AUX_BYTES + PSQT_BYTES)
#define PACKED_BIAS_OFF  (PACKED_AUX_BYTES + PSQT_BYTES)
#define L1_OFFSET        (BIAS_OFFSET + WIDTH * 2)
#define L1B_OFFSET       (L1_OFFSET + 1024 * 8 * 32)
#define L2_OFFSET        (L1B_OFFSET + 8 * 32 * 4)
#define L2B_OFFSET       (L2_OFFSET + 32 * 8 * 64 * 4)
#define L3_OFFSET        (L2B_OFFSET + 8 * 64 * 4)
#define L3B_OFFSET       (L3_OFFSET + 32 * 8 * 4)
_Static_assert(L3B_OFFSET + 8 * 4 == NET_BYTES, "network size");
_Static_assert(PACKED_AUX < 65536, "packed aux row id fits uint16_t");

static unsigned char *data;
static size_t data_size;
static const uint8_t *aw;             /* offset-128 threat/pawn-pair rows in 4-row orbits */
static const int16_t *pw, *bias;      /* piece-square rows, biases */
static _Alignas(64) int8_t w1[8][32768];
static bool w1_pair_safe[8];
static bool net_avx512_pack;
static _Alignas(64) float b1[8][32], w2[8][32][64], b2[8][64], w3[8][32], b3[8];
static _Alignas(64) uint8_t zero_aux_row[WIDTH];
static _Alignas(16) uint8_t group_indices[256][8];
static uint64_t network_generation;
const char *net_tier = "scalar";

#include "neuron_order.h"

typedef struct {
    _Alignas(64) int16_t acc[2][WIDTH];
    Bitboard occ, men, pawns;
    Bitboard wpawns, bpawns, knights, diag, orth;
    uint8_t squares[64], view[2], bucket[2];
    int output[2];
    uint8_t output_mask;
    bool ready, valid;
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
static _Thread_local int last_frame_idx = -1;
static _Thread_local uint64_t cache_generation;
static Bitboard pair_files[64];

static uint16_t square_offset[12][64], piece_span[12];
static uint32_t piece_base[12];
static Bitboard empty_attacks[7][64];
static const uint8_t ea_idx[12] = {0, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
static const uint8_t pt_of[12]  = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};

/* Canonical 4-row orbit tables: orbit_base[a][v] + orbit_lut2[pt][cf32][ct]. */
static int32_t key_base[12][12];
static uint8_t key_dup[12][12];
static int32_t orbit_base[12][12];
static uint16_t orbit_lut2[5][32][64];
/* Pawn-pair (p=0, m=0) packed row id indexed by [c1*2+c2][s1-8][(df+1)*6 + r2 - 1]. */
static uint16_t pp_slot[4][48][18];
static uint16_t pp_rep_ids[PP_ORBITS][4];
static bool tables_ready;

static inline uint32_t orbit_slot_id(uint32_t orbit, uint32_t vi) {
    return (orbit << 2) | (vi ^ ((orbit & 1u) << 1));
}

static inline uint32_t view_bits(uint8_t view) {
    return (uint32_t)(((view >> 5) & 1u) | ((view & 4u) >> 1));
}

static inline int16_t wrap(int v) { return (int16_t)(uint16_t)v; }
static inline int clip(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

static inline Bitboard attacks(int piece, int sq, Bitboard occ) {
    switch (pt_of[piece]) {
        case PAWN:   return pawn_attack_table[piece >= 6][sq];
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

static inline uint32_t raw_threat_id(int a, int ff, int v, int tt) {
#if defined(__BMI2__) && (defined(__x86_64__) || defined(__i386__))
    uint32_t rk = (uint32_t)__builtin_popcountll(_bzhi_u64(empty_attacks[ea_idx[a]][ff], (unsigned)tt));
#else
    uint32_t rk = (uint32_t)__builtin_popcountll(empty_attacks[ea_idx[a]][ff] & ((1ULL << tt) - 1));
#endif
    return (uint32_t)key_base[a][v] + square_offset[a][ff] + rk;
}

static inline uint32_t raw_pp_id(int s1, int c1, int s2, int c2, int view) {
    int p = (view >> 5) & 1;
    unsigned a = (unsigned)((s1 ^ view) - 8 + (c1 ^ p) * 48);
    unsigned v = (unsigned)((s2 ^ view) - 8 + (c2 ^ p) * 48);
    unsigned hi = a > v ? a : v, lo = a < v ? a : v;
    return hi * (hi - 1) / 2 + lo;
}

static void feature_tables(void) {
    if (tables_ready) return;
    tables_ready = true;
    memset(zero_aux_row, 0x80, sizeof zero_aux_row);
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
            if (pt_of[p] != PAWN || (s >= 8 && s < 56)) n += popcount(bb);
        }
        piece_base[p] = global;
        piece_span[p] = (uint16_t)n;
        global += (uint32_t)(n * target_count(pt_of[p]));
    }
    assert(global == 59808);
    for (int a = 0; a < 12; a++)
        for (int v = 0; v < 12; v++) {
            int local = targets(pt_of[a], pt_of[v]);
            key_dup[a][v] = pt_of[a] == pt_of[v] && ((a >= 6) != (v >= 6) || pt_of[a] != PAWN);
            key_base[a][v] = local < 0 ? -1
                : (int32_t)(4560 + piece_base[a] + (uint32_t)(((v >= 6) * (target_count(pt_of[a]) / 2) + local) * piece_span[a]));
        }
    /* Build canonical 4-row threat orbits (files a..d, white attacker). */
    uint32_t o_count = 0;
    int32_t c_base[5][12];
    for (int ca = 0; ca < 5; ca++) {
        int n = 0;
        for (int cf = 0; cf < 64; cf++) {
            if (cf & 4) continue;
            int cf32 = ((cf >> 3) << 2) | (cf & 3);
            if (ca == PAWN && (cf < 8 || cf >= 56)) continue;
            for (Bitboard bb = empty_attacks[ea_idx[ca]][cf]; bb; bb &= bb - 1)
                orbit_lut2[ca][cf32][__builtin_ctzll(bb)] = (uint16_t)n++;
        }
        for (int cv = 0; cv < 12; cv++) {
            if (key_base[ca][cv] >= 0) {
                c_base[ca][cv] = (int32_t)o_count;
                o_count += (uint32_t)n;
            } else {
                c_base[ca][cv] = -1;
            }
        }
    }
    assert(o_count == THREAT_ORBITS);
    for (int a = 0; a < 12; a++)
        for (int v = 0; v < 12; v++) {
            int ca = pt_of[a];
            if (ca == KING) { orbit_base[a][v] = -1; continue; }
            int cv = pt_of[v] + ((a >= 6) != (v >= 6) ? 6 : 0);
            orbit_base[a][v] = c_base[ca][cv];
        }
    /* Build canonical 4-row pawn-pair orbits (stored right after threat orbits). */
    static const uint8_t views[4] = {0, 56, 7, 63};
    static uint16_t pp_seen[4560];
    memset(pp_seen, 0xFF, sizeof pp_seen);
    uint32_t pp_orb = 0;
    for (int s1 = 8; s1 < 56; s1++)
        for (int s2 = s1 + 1; s2 < 56; s2++) {
            int df = (s2 & 7) - (s1 & 7);
            if (df < -1 || df > 1) continue;
            int col = (df + 1) * 6 + (s2 >> 3) - 1;
            for (int c1 = 0; c1 < 2; c1++)
                for (int c2 = 0; c2 < 2; c2++) {
                    uint32_t ids[4], canon = UINT32_MAX;
                    for (int vi = 0; vi < 4; vi++) {
                        ids[vi] = raw_pp_id(s1, c1, s2, c2, views[vi]);
                        if (ids[vi] < canon) canon = ids[vi];
                    }
                    uint16_t orb;
                    uint32_t local_orb;
                    if (pp_seen[canon] == 0xFFFF) {
                        local_orb = pp_orb++;
                        orb = (uint16_t)(THREAT_ORBITS + local_orb);
                        pp_seen[canon] = orb;
                        for (int vi = 0; vi < 4; vi++) pp_rep_ids[local_orb][vi] = (uint16_t)ids[vi];
                    } else {
                        orb = pp_seen[canon];
                        local_orb = (uint32_t)(orb - THREAT_ORBITS);
                    }
                    uint32_t vi_rel = 0;
                    while (vi_rel < 4 && pp_rep_ids[local_orb][vi_rel] != (uint16_t)ids[0]) vi_rel++;
                    assert(vi_rel < 4);
                    pp_slot[c1 * 2 + c2][s1 - 8][col] = (uint16_t)orbit_slot_id(orb, vi_rel);
                }
        }
    assert(pp_orb == PP_ORBITS);
}

static const unsigned char geometry[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 8, 9, 10, 11,
    12, 12, 13, 13, 12, 12, 13, 13, 14, 14, 15, 15, 14, 14, 15, 15};

static inline unsigned psqt_index(int bucket, int view, int piece, int sq, int p) {
    int t = pt_of[piece], c = t == KING ? 0 : ((piece >= 6) ^ p);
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

static inline void prefetch_aw_init(const uint8_t *q) {
    if (net_avx512_pack) {
        __builtin_prefetch(q, 0, 3);
        __builtin_prefetch(q + 64, 0, 3);
        __builtin_prefetch(q + 128, 0, 3);
        __builtin_prefetch(q + 192, 0, 3);
    } else {
        __builtin_prefetch(q, 0, 3);
        __builtin_prefetch(q + 64, 0, 3);
    }
}

static inline void prefetch_pw_init(const int16_t *q) {
    if (net_avx512_pack) {
        __builtin_prefetch(q, 0, 3);
        __builtin_prefetch(q + 32, 0, 3);
        __builtin_prefetch(q + 64, 0, 3);
        __builtin_prefetch(q + 96, 0, 3);
    } else {
        __builtin_prefetch(q, 0, 3);
        __builtin_prefetch(q + 32, 0, 3);
    }
}

static inline int emit_targets_one(const Frame *fr, int from, int ap, Bitboard targets,
                                   uint8_t view, uint32_t *out, int n) {
    int pt = pt_of[ap], a_blk = ap >= 6;
    int cflip = (a_blk ? 56 : 0) ^ ((from & 4) ? 7 : 0);
    int cf = from ^ cflip;
    uint32_t cf32 = (uint32_t)(((cf >> 3) << 2) | (cf & 3));
    const uint16_t *lut_row = orbit_lut2[pt][cf32];
    const int32_t *ob = orbit_base[ap];
    const uint8_t *kd = key_dup[ap];
    uint32_t vi = (uint32_t)((a_blk ^ ((view >> 5) & 1u)) | (((from ^ view) & 4) >> 1));
    for (Bitboard t = targets; t; t &= t - 1) {
        int to = __builtin_ctzll(t), vp = fr->squares[to];
        assert(ob[vp] >= 0);
        if (!(kd[vp] && from < to)) {
            assert(n < CAP);
            uint32_t orbit = (uint32_t)ob[vp] + lut_row[to ^ cflip];
            uint32_t id = orbit_slot_id(orbit, vi);
            out[n++] = id;
            prefetch_aw_init(aw + (size_t)id * WIDTH);
        }
    }
    return n;
}

static inline void emit_targets_both(const Frame *fr, int from, int ap, Bitboard targets,
                                     uint8_t fl0, uint32_t flip_xor,
                                     uint32_t *out0, int *n0p, uint32_t *out1, int *n1p) {
    int pt = pt_of[ap], a_blk = ap >= 6;
    int cflip = (a_blk ? 56 : 0) ^ ((from & 4) ? 7 : 0);
    int cf = from ^ cflip;
    uint32_t cf32 = (uint32_t)(((cf >> 3) << 2) | (cf & 3));
    const uint16_t *lut_row = orbit_lut2[pt][cf32];
    const int32_t *ob = orbit_base[ap];
    const uint8_t *kd = key_dup[ap];
    uint32_t vi0 = (uint32_t)(a_blk | (((from ^ fl0) & 4) >> 1));
    int n0 = *n0p, n1 = *n1p;
    for (Bitboard t = targets; t; t &= t - 1) {
        int to = __builtin_ctzll(t), vp = fr->squares[to];
        assert(ob[vp] >= 0);
        if (!(kd[vp] && from < to)) {
            assert(n0 < CAP && n1 < CAP);
            uint32_t orbit = (uint32_t)ob[vp] + lut_row[to ^ cflip];
            uint32_t id0 = orbit_slot_id(orbit, vi0);
            uint32_t id1 = id0 ^ flip_xor;
            out0[n0++] = id0;
            out1[n1++] = id1;
            prefetch_aw_init(aw + (size_t)id0 * WIDTH);
            prefetch_aw_init(aw + (size_t)id1 * WIDTH);
        }
    }
    *n0p = n0; *n1p = n1;
}

static void edge_deltas_one(const Frame *f, const Frame *old, Bitboard changed,
                            Bitboard affected_lk, Bitboard affected_d, Bitboard affected_o,
                            Bitboard cap_sq_bb, uint8_t view,
                            uint32_t *add, int *nap, uint32_t *sub, int *nsp) {
    int na = *nap, ns = *nsp;
    Bitboard keep_men = f->men & ~changed;
    for (Bitboard l = changed; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        if (f->men & bit) {
            int ap = f->squares[from];
            Bitboard t = attacks(ap, from, f->occ) & victim_mask(f, pt_of[ap]);
            if (t) na = emit_targets_one(f, from, ap, t, view, add, na);
        }
        if (old->men & bit) {
            int ap = old->squares[from];
            Bitboard t = attacks(ap, from, old->occ) & victim_mask(old, pt_of[ap]);
            if (t) ns = emit_targets_one(old, from, ap, t, view, sub, ns);
        }
    }
    for (Bitboard l = affected_lk; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        int ap = f->squares[from], pt = pt_of[ap];
        Bitboard att = (pt == PAWN ? pawn_attack_table[ap >= 6][from]
                      : pt == KNIGHT ? knight_attack_table[from]
                      : cap_sq_bb) & changed;
        Bitboard add_t = att & victim_mask(f, pt);
        Bitboard sub_t = att & victim_mask(old, pt);
        if (add_t) na = emit_targets_one(f, from, ap, add_t, view, add, na);
        if (sub_t) ns = emit_targets_one(old, from, ap, sub_t, view, sub, ns);
    }
    for (Bitboard l = affected_d | affected_o; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        int ap = f->squares[from], pt = pt_of[ap];
        Bitboard old_att = 0, new_att = 0;
        if (affected_d & bit) {
            old_att |= bishop_attacks(from, old->occ);
            new_att |= bishop_attacks(from, f->occ);
        }
        if (affected_o & bit) {
            old_att |= rook_attacks(from, old->occ);
            new_att |= rook_attacks(from, f->occ);
        }
        Bitboard add_t = (new_att & f->men & ~(old_att & keep_men)) & victim_mask(f, pt);
        Bitboard sub_t = (old_att & old->men & ~(new_att & keep_men)) & victim_mask(old, pt);
        if (add_t) na = emit_targets_one(f, from, ap, add_t, view, add, na);
        if (sub_t) ns = emit_targets_one(old, from, ap, sub_t, view, sub, ns);
    }
    *nap = na; *nsp = ns;
}

static void edge_deltas_both(const Frame *f, const Frame *old, Bitboard changed,
                             Bitboard affected_lk, Bitboard affected_d, Bitboard affected_o,
                             Bitboard cap_sq_bb, uint32_t flip_xor,
                             uint32_t *add0, int *na0p, uint32_t *add1, int *na1p,
                             uint32_t *sub0, int *ns0p, uint32_t *sub1, int *ns1p) {
    uint8_t fl0 = f->view[0];
    int na0 = *na0p, na1 = *na1p, ns0 = *ns0p, ns1 = *ns1p;
    Bitboard keep_men = f->men & ~changed;
    for (Bitboard l = changed; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        if (f->men & bit) {
            int ap = f->squares[from];
            Bitboard t = attacks(ap, from, f->occ) & victim_mask(f, pt_of[ap]);
            if (t) emit_targets_both(f, from, ap, t, fl0, flip_xor, add0, &na0, add1, &na1);
        }
        if (old->men & bit) {
            int ap = old->squares[from];
            Bitboard t = attacks(ap, from, old->occ) & victim_mask(old, pt_of[ap]);
            if (t) emit_targets_both(old, from, ap, t, fl0, flip_xor, sub0, &ns0, sub1, &ns1);
        }
    }
    for (Bitboard l = affected_lk; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        int ap = f->squares[from], pt = pt_of[ap];
        Bitboard att = (pt == PAWN ? pawn_attack_table[ap >= 6][from]
                      : pt == KNIGHT ? knight_attack_table[from]
                      : cap_sq_bb) & changed;
        Bitboard add_t = att & victim_mask(f, pt);
        Bitboard sub_t = att & victim_mask(old, pt);
        if (add_t) emit_targets_both(f, from, ap, add_t, fl0, flip_xor, add0, &na0, add1, &na1);
        if (sub_t) emit_targets_both(old, from, ap, sub_t, fl0, flip_xor, sub0, &ns0, sub1, &ns1);
    }
    for (Bitboard l = affected_d | affected_o; l; l &= l - 1) {
        int from = __builtin_ctzll(l);
        Bitboard bit = 1ULL << from;
        int ap = f->squares[from], pt = pt_of[ap];
        Bitboard old_att = 0, new_att = 0;
        if (affected_d & bit) {
            old_att |= bishop_attacks(from, old->occ);
            new_att |= bishop_attacks(from, f->occ);
        }
        if (affected_o & bit) {
            old_att |= rook_attacks(from, old->occ);
            new_att |= rook_attacks(from, f->occ);
        }
        Bitboard add_t = (new_att & f->men & ~(old_att & keep_men)) & victim_mask(f, pt);
        Bitboard sub_t = (old_att & old->men & ~(new_att & keep_men)) & victim_mask(old, pt);
        if (add_t) emit_targets_both(f, from, ap, add_t, fl0, flip_xor, add0, &na0, add1, &na1);
        if (sub_t) emit_targets_both(old, from, ap, sub_t, fl0, flip_xor, sub0, &ns0, sub1, &ns1);
    }
    *na0p = na0; *na1p = na1; *ns0p = ns0; *ns1p = ns1;
}

static inline uint32_t pp_id_from_squares(const Frame *f, int s, int to) {
    int s1 = s < to ? s : to, s2 = s < to ? to : s;
    int c1 = f->squares[s1] >= 6, c2 = f->squares[s2] >= 6;
    int col = ((s2 & 7) - (s1 & 7) + 1) * 6 + (s2 >> 3) - 1;
    return pp_slot[c1 * 2 + c2][s1 - 8][col];
}

static int pawn_pairs(const Frame *f, Bitboard changed, uint8_t view, uint32_t *out, int n) {
    Bitboard chp = changed & f->pawns;
    if (!chp) return n;
    uint32_t vi = view_bits(view);
    Bitboard pawns = f->pawns;
    for (Bitboard left = chp; left; left &= left - 1) {
        int s = lsb(left);
        pawns &= ~(1ULL << s);  /* Pairs with two changed pawns are emitted once. */
        for (Bitboard partners = pawns & pair_files[s]; partners; partners &= partners - 1) {
            int to = lsb(partners);
            assert(n < CAP);
            uint32_t id = pp_id_from_squares(f, s, to) ^ vi;
            out[n++] = id;
            prefetch_aw_init(aw + (size_t)id * WIDTH);
        }
    }
    return n;
}

static void pawn_pairs_both(const Frame *f, Bitboard changed, uint32_t flip_xor,
                            uint32_t *out0, int *n0p, uint32_t *out1, int *n1p) {
    Bitboard chp = changed & f->pawns;
    if (!chp) return;
    uint32_t vi0 = view_bits(f->view[0]);
    Bitboard pawns = f->pawns;
    int n0 = *n0p, n1 = *n1p;
    for (Bitboard left = chp; left; left &= left - 1) {
        int s = lsb(left);
        pawns &= ~(1ULL << s);
        for (Bitboard partners = pawns & pair_files[s]; partners; partners &= partners - 1) {
            int to = lsb(partners);
            assert(n0 < CAP && n1 < CAP);
            uint32_t id0 = pp_id_from_squares(f, s, to) ^ vi0;
            uint32_t id1 = id0 ^ flip_xor;
            out0[n0++] = id0;
            out1[n1++] = id1;
            prefetch_aw_init(aw + (size_t)id0 * WIDTH);
            prefetch_aw_init(aw + (size_t)id1 * WIDTH);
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
    for (int r = 0; r < o->nadd; r++) for (int j = 0; j < WIDTH; j++) dst[j] = wrap(dst[j] + ((int)aw[(size_t)o->add[r] * WIDTH + active_pack_idx(j)] - 128));
    for (int r = 0; r < o->nsub; r++) for (int j = 0; j < WIDTH; j++) dst[j] = wrap(dst[j] - ((int)aw[(size_t)o->sub[r] * WIDTH + active_pack_idx(j)] - 128));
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

/* Unified offset-128 paired threat update: aw bytes hold (w + 128) in [0, 255].
 * Adding wrap(128 * (ns - na_eff)) cancels the bias exactly mod 2^16 for any count. */
static inline int build_aux_pairs(const RowOps *o, const uint8_t **rows, int *n_ss_out, int *has_sa_out, int *n_aa_out) {
    int ns = o->nsub, na = o->nadd, n = 0;
    for (int i = 0; i < ns; i++) rows[n++] = aw + (size_t)o->sub[i] * WIDTH;
    for (int i = 0; i < na; i++) rows[n++] = aw + (size_t)o->add[i] * WIDTH;
    if (n & 1) rows[n++] = zero_aux_row;
    int n_ss = ns >> 1;
    int has_sa = ns & 1;
    int np = n >> 1;
    *n_ss_out = n_ss;
    *has_sa_out = has_sa;
    *n_aa_out = np - n_ss - has_sa;
    return n - ns;  /* na_eff */
}

__attribute__((target("avx2"), noinline))
static void aux_rows_avx2(int16_t *dst, const int16_t *src, const RowOps *o) {
    const int na = o->nadd, ns = o->nsub;
    if (!na && !ns) {
        if (dst != src) memcpy(dst, src, WIDTH * sizeof(int16_t));
        return;
    }
    const uint8_t *rows[2 * CAP + 2];
    int n_ss, has_sa, n_aa;
    int na_eff = build_aux_pairs(o, rows, &n_ss, &has_sa, &n_aa);
    const __m256i corr = _mm256_set1_epi16((int16_t)(uint16_t)((uint32_t)(ns - na_eff) * 128u));
    const __m256i s_ss = _mm256_set1_epi32((int)0xFFFFFFFFu);
    const __m256i s_sa = _mm256_set1_epi32((int)0x01FF01FFu);
    const __m256i s_aa = _mm256_set1_epi32((int)0x01010101u);
    for (int tile = 0; tile < WIDTH; tile += 128) {
#if defined(__GNUC__) && !defined(__clang__)
        __asm__("" : "+r"(tile));
#endif
        v16u16 v[8];
        for (int k = 0; k < 8; k++)
            v[k] = (v16u16)_mm256_add_epi16(_mm256_load_si256((const void *)(src + tile + k * 16)), corr);
        const uint8_t **rp = rows;
        if (tile < WIDTH - 128) {
            for (int p = 0; p < n_ss; p++, rp += 2) {
                const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
                __builtin_prefetch(r0 + 128, 0, 3);
                __builtin_prefetch(r0 + 192, 0, 3);
                __builtin_prefetch(r1 + 128, 0, 3);
                __builtin_prefetch(r1 + 192, 0, 3);
                for (int k = 0; k < 4; k++) {
                    __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                    __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                    __asm__("" : "+x"(w0), "+x"(w1));  /* keep single 256-bit load per row */
                    v[2 * k]     += (v16u16)_mm256_maddubs_epi16(_mm256_unpacklo_epi8(w0, w1), s_ss);
                    v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(_mm256_unpackhi_epi8(w0, w1), s_ss);
                }
            }
            if (has_sa) {
                const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
                rp += 2;
                __builtin_prefetch(r0 + 128, 0, 3);
                __builtin_prefetch(r0 + 192, 0, 3);
                __builtin_prefetch(r1 + 128, 0, 3);
                __builtin_prefetch(r1 + 192, 0, 3);
                for (int k = 0; k < 4; k++) {
                    __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                    __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                    __asm__("" : "+x"(w0), "+x"(w1));
                    v[2 * k]     += (v16u16)_mm256_maddubs_epi16(_mm256_unpacklo_epi8(w0, w1), s_sa);
                    v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(_mm256_unpackhi_epi8(w0, w1), s_sa);
                }
            }
            for (int p = 0; p < n_aa; p++, rp += 2) {
                const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
                __builtin_prefetch(r0 + 128, 0, 3);
                __builtin_prefetch(r0 + 192, 0, 3);
                __builtin_prefetch(r1 + 128, 0, 3);
                __builtin_prefetch(r1 + 192, 0, 3);
                for (int k = 0; k < 4; k++) {
                    __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                    __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                    __asm__("" : "+x"(w0), "+x"(w1));
                    v[2 * k]     += (v16u16)_mm256_maddubs_epi16(_mm256_unpacklo_epi8(w0, w1), s_aa);
                    v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(_mm256_unpackhi_epi8(w0, w1), s_aa);
                }
            }
        } else {
            for (int p = 0; p < n_ss; p++, rp += 2) {
                const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
                for (int k = 0; k < 4; k++) {
                    __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                    __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                    __asm__("" : "+x"(w0), "+x"(w1));
                    v[2 * k]     += (v16u16)_mm256_maddubs_epi16(_mm256_unpacklo_epi8(w0, w1), s_ss);
                    v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(_mm256_unpackhi_epi8(w0, w1), s_ss);
                }
            }
            if (has_sa) {
                const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
                rp += 2;
                for (int k = 0; k < 4; k++) {
                    __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                    __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                    __asm__("" : "+x"(w0), "+x"(w1));
                    v[2 * k]     += (v16u16)_mm256_maddubs_epi16(_mm256_unpacklo_epi8(w0, w1), s_sa);
                    v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(_mm256_unpackhi_epi8(w0, w1), s_sa);
                }
            }
            for (int p = 0; p < n_aa; p++, rp += 2) {
                const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
                for (int k = 0; k < 4; k++) {
                    __m256i w0 = _mm256_load_si256((const void *)(r0 + k * 32));
                    __m256i w1 = _mm256_load_si256((const void *)(r1 + k * 32));
                    __asm__("" : "+x"(w0), "+x"(w1));
                    v[2 * k]     += (v16u16)_mm256_maddubs_epi16(_mm256_unpacklo_epi8(w0, w1), s_aa);
                    v[2 * k + 1] += (v16u16)_mm256_maddubs_epi16(_mm256_unpackhi_epi8(w0, w1), s_aa);
                }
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

__attribute__((target("avx512f,avx512bw"), noinline))
static void aux_rows_avx512(int16_t *dst, const int16_t *src, const RowOps *o) {
    const int na = o->nadd, ns = o->nsub;
    if (!na && !ns) {
        if (dst != src) memcpy(dst, src, WIDTH * sizeof(int16_t));
        return;
    }
    const uint8_t *rows[2 * CAP + 2];
    int n_ss, has_sa, n_aa;
    int na_eff = build_aux_pairs(o, rows, &n_ss, &has_sa, &n_aa);
    const __m512i corr = _mm512_set1_epi16((int16_t)(uint16_t)((uint32_t)(ns - na_eff) * 128u));
    const __m512i s_ss = _mm512_set1_epi32((int)0xFFFFFFFFu);
    const __m512i s_sa = _mm512_set1_epi32((int)0x01FF01FFu);
    const __m512i s_aa = _mm512_set1_epi32((int)0x01010101u);
    for (int tile = 0; tile < WIDTH; tile += 512) {
#if defined(__GNUC__) && !defined(__clang__)
        __asm__("" : "+r"(tile));
#endif
        v32u16 v[16];
        for (int k = 0; k < 16; k++)
            v[k] = (v32u16)_mm512_add_epi16(_mm512_load_si512((const void *)(src + tile + k * 32)), corr);
        const uint8_t **rp = rows;
        for (int p = 0; p < n_ss; p++, rp += 2) {
            const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
            for (int k = 0; k < 8; k++) {
                __m512i w0 = _mm512_load_si512((const void *)(r0 + k * 64));
                __m512i w1 = _mm512_load_si512((const void *)(r1 + k * 64));
                __asm__("" : "+v"(w0), "+v"(w1));
                v[2 * k]     += (v32u16)_mm512_maddubs_epi16(_mm512_unpacklo_epi8(w0, w1), s_ss);
                v[2 * k + 1] += (v32u16)_mm512_maddubs_epi16(_mm512_unpackhi_epi8(w0, w1), s_ss);
            }
        }
        if (has_sa) {
            const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
            rp += 2;
            for (int k = 0; k < 8; k++) {
                __m512i w0 = _mm512_load_si512((const void *)(r0 + k * 64));
                __m512i w1 = _mm512_load_si512((const void *)(r1 + k * 64));
                __asm__("" : "+v"(w0), "+v"(w1));
                v[2 * k]     += (v32u16)_mm512_maddubs_epi16(_mm512_unpacklo_epi8(w0, w1), s_sa);
                v[2 * k + 1] += (v32u16)_mm512_maddubs_epi16(_mm512_unpackhi_epi8(w0, w1), s_sa);
            }
        }
        for (int p = 0; p < n_aa; p++, rp += 2) {
            const uint8_t *r0 = rp[0] + tile, *r1 = rp[1] + tile;
            for (int k = 0; k < 8; k++) {
                __m512i w0 = _mm512_load_si512((const void *)(r0 + k * 64));
                __m512i w1 = _mm512_load_si512((const void *)(r1 + k * 64));
                __asm__("" : "+v"(w0), "+v"(w1));
                v[2 * k]     += (v32u16)_mm512_maddubs_epi16(_mm512_unpacklo_epi8(w0, w1), s_aa);
                v[2 * k + 1] += (v32u16)_mm512_maddubs_epi16(_mm512_unpackhi_epi8(w0, w1), s_aa);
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

static void acc_diff_merge_scalar(int16_t *dst, const int16_t *base, const int16_t *add_p, const int16_t *sub_p) {
    for (int j = 0; j < WIDTH; j++) dst[j] = wrap(base[j] + add_p[j] - sub_p[j]);
}

__attribute__((target("avx2")))
static void acc_diff_merge_avx2(int16_t *dst, const int16_t *base, const int16_t *add_p, const int16_t *sub_p) {
    for (int j = 0; j < WIDTH; j += 16) {
        __m256i v = _mm256_add_epi16(_mm256_load_si256((const void *)(base + j)),
                                     _mm256_load_si256((const void *)(add_p + j)));
        v = _mm256_sub_epi16(v, _mm256_load_si256((const void *)(sub_p + j)));
        _mm256_store_si256((void *)(dst + j), v);
    }
}

__attribute__((target("avx512f,avx512bw")))
static void acc_diff_merge_avx512(int16_t *dst, const int16_t *base, const int16_t *add_p, const int16_t *sub_p) {
    for (int j = 0; j < WIDTH; j += 32) {
        __m512i v = _mm512_add_epi16(_mm512_load_si512((const void *)(base + j)),
                                     _mm512_load_si512((const void *)(add_p + j)));
        v = _mm512_sub_epi16(v, _mm512_load_si512((const void *)(sub_p + j)));
        _mm512_store_si512((void *)(dst + j), v);
    }
}

static void (*acc_diff_merge)(int16_t *, const int16_t *, const int16_t *, const int16_t *) = acc_diff_merge_scalar;

/* Piece-square accumulator from scratch (verification and fresh frames). */
static void psqt_scratch(Frame *f, int p) {
    uint32_t add[32];
    int n = 0;
    for (int sq = 0; sq < 64; sq++)
        if (f->squares[sq] != EMPTY_SQUARE) add[n++] = psqt_index(f->bucket[p], f->view[p], f->squares[sq], sq, p);
    RowOps ops = {add, NULL, n, 0};
    psqt_rows(f->acc[p], bias, &ops);
}

/* Bring the cached piece-square accumulator for (p, bucket, mirror) up to `squares`. */
static CacheEntry *psqt_cache_sync(const uint8_t squares[64], int p, int bucket, int view) {
    CacheEntry *e = &bucket_cache[p][bucket * 2 + ((view & 7) != 0)];
    uint32_t add[64], sub[64];
    int na = 0, ns = 0;
    for (uint64_t diff = square_diff(e->squares, squares); diff; diff &= diff - 1) {
        int sq = __builtin_ctzll(diff), before = e->squares[sq], after = squares[sq];
        if (before != EMPTY_SQUARE) { uint32_t id = psqt_index(bucket, view, before, sq, p); sub[ns++] = id; prefetch_pw_init(pw + (size_t)id * WIDTH); }
        if (after != EMPTY_SQUARE) { uint32_t id = psqt_index(bucket, view, after, sq, p); add[na++] = id; prefetch_pw_init(pw + (size_t)id * WIDTH); }
    }
    if (na || ns) {
        RowOps ops = {add, sub, na, ns};
        psqt_rows(e->acc, e->acc, &ops);
        memcpy(e->squares, squares, 64);
    }
    return e;
}

/* Fall back to dual-perspective scratch rebuild when >= 8 squares changed or
 * both king mirrors flipped, avoiding dual-board delta scans and old-bucket syncs. */
static void threats_scratch(Frame *f, int p, const int16_t *base) {
    uint32_t add[CAP];
    uint8_t view = f->view[p];
    int n = 0;
    for (Bitboard l = f->men; l; l &= l - 1) {
        int from = __builtin_ctzll(l), ap = f->squares[from];
        Bitboard t = attacks(ap, from, f->occ) & victim_mask(f, pt_of[ap]);
        if (t) n = emit_targets_one(f, from, ap, t, view, add, n);
    }
    n = pawn_pairs(f, f->pawns, view, add, n);
    RowOps ops = {add, NULL, n, 0};
    aux_rows(f->acc[p], base, &ops);
}

static void threats_scratch_both(Frame *f, const int16_t *base0, const int16_t *base1) {
    uint32_t add0[CAP], add1[CAP];
    int n0 = 0, n1 = 0;
    uint32_t flip_xor = ((f->view[0] ^ f->view[1]) & 4u) ? 3u : 1u;
    uint8_t fl0 = f->view[0];
    for (Bitboard l = f->men; l; l &= l - 1) {
        int from = __builtin_ctzll(l), ap = f->squares[from];
        Bitboard t = attacks(ap, from, f->occ) & victim_mask(f, pt_of[ap]);
        if (t) emit_targets_both(f, from, ap, t, fl0, flip_xor, add0, &n0, add1, &n1);
    }
    pawn_pairs_both(f, f->pawns, flip_xor, add0, &n0, add1, &n1);
    RowOps ops0 = {add0, NULL, n0, 0};
    RowOps ops1 = {add1, NULL, n1, 0};
    aux_rows(f->acc[0], base0, &ops0);
    aux_rows(f->acc[1], base1, &ops1);
}

static void build_frame_ex(Frame *f, const Board *b, const Frame *old,
                           uint64_t pre_changed, bool have_changed, bool use_cache) {
    Frame old_meta;
    const Frame *old_ref = old;
    uint64_t changed = pre_changed;
    if (old) {
        if (!have_changed) changed = square_diff(old->squares, b->piece_on);
        if (old == f) {
            /* Snapshot only board metadata (not acc); row kernels update f->acc in place. */
            old_meta.occ = f->occ; old_meta.men = f->men; old_meta.pawns = f->pawns;
            old_meta.wpawns = f->wpawns; old_meta.bpawns = f->bpawns; old_meta.knights = f->knights;
            old_meta.diag = f->diag; old_meta.orth = f->orth;
            memcpy(old_meta.squares, f->squares, 64);
            old_meta.view[0] = f->view[0]; old_meta.view[1] = f->view[1];
            old_meta.bucket[0] = f->bucket[0]; old_meta.bucket[1] = f->bucket[1];
            old_ref = &old_meta;
        }
    }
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

    bool use_scratch = !old;
    if (old) {
        if (__builtin_popcountll(changed) >= 12 ||
            (old_ref->view[0] != f->view[0] && old_ref->view[1] != f->view[1]))
            use_scratch = true;
    }

    if (use_scratch) {
        const int16_t *base[2];
        for (int p = 0; p < 2; p++) {
            if (use_cache) {
                base[p] = psqt_cache_sync(f->squares, p, f->bucket[p], f->view[p])->acc;
            } else {
                psqt_scratch(f, p);
                base[p] = f->acc[p];
            }
        }
        threats_scratch_both(f, base[0], base[1]);
        f->ready = true;
        f->valid = true;
        f->output_mask = 0;
        return;
    }

    Bitboard affected_lk = 0, affected_d = 0, affected_o = 0, cap_sq_bb = 0;
    Bitboard occ_changed = old_ref->occ ^ f->occ;
    Bitboard cap_changed = changed & ~occ_changed;
    bool single_cap = cap_changed && !(cap_changed & (cap_changed - 1));
    Bitboard cap_d = 0, cap_o = 0;
    for (Bitboard c = changed; c; c &= c - 1) {
        int sq = __builtin_ctzll(c);
        affected_lk |= (knight_attack_table[sq] & old_ref->knights)
                     | (pawn_attack_table[1][sq] & old_ref->wpawns)
                     | (pawn_attack_table[0][sq] & old_ref->bpawns);
        if (occ_changed & (1ULL << sq)) {
            if (bishop_empty_attacks[sq] & old_ref->diag)
                affected_d |= bishop_attacks(sq, old_ref->occ) & old_ref->diag;
            if (rook_empty_attacks[sq] & old_ref->orth)
                affected_o |= rook_attacks(sq, old_ref->occ) & old_ref->orth;
        } else {
            if (bishop_empty_attacks[sq] & old_ref->diag)
                cap_d |= bishop_attacks(sq, old_ref->occ) & old_ref->diag;
            if (rook_empty_attacks[sq] & old_ref->orth)
                cap_o |= rook_attacks(sq, old_ref->occ) & old_ref->orth;
        }
    }
    if (single_cap) {
        cap_sq_bb = cap_changed;
        /* Sliders hitting only the occupied capture square need no x-ray recompute;
         * promote a queen only if it hits cap_sq on its other axis. */
        Bitboard orig_d = affected_d, orig_o = affected_o;
        Bitboard cap_miss_d = cap_d & ~orig_d;
        Bitboard cap_miss_o = cap_o & ~orig_o;
        affected_lk |= (cap_miss_d | cap_miss_o) & ~(orig_d | orig_o);
        affected_o |= cap_miss_o & orig_d;
        affected_d |= cap_miss_d & orig_o;
    } else {
        affected_d |= cap_d;
        affected_o |= cap_o;
    }
    affected_lk &= ~changed;
    affected_d &= ~changed;
    affected_o &= ~changed;

    /* Piece-square part merged into the single accumulator per perspective. */
    const int16_t *thr_src[2];
    for (int p = 0; p < 2; p++) {
        if (old_ref->view[p] == f->view[p] && old_ref->bucket[p] == f->bucket[p]) {
            uint32_t add[64], sub[64];
            int na = 0, ns = 0;
            for (uint64_t left = changed; left; left &= left - 1) {
                int sq = __builtin_ctzll(left), before = old_ref->squares[sq], after = b->piece_on[sq];
                if (before != EMPTY_SQUARE) { uint32_t id = psqt_index(f->bucket[p], f->view[p], before, sq, p); sub[ns++] = id; prefetch_pw_init(pw + (size_t)id * WIDTH); }
                if (after != EMPTY_SQUARE) { uint32_t id = psqt_index(f->bucket[p], f->view[p], after, sq, p); add[na++] = id; prefetch_pw_init(pw + (size_t)id * WIDTH); }
            }
            if (na || ns) {
                RowOps ops = {add, sub, na, ns};
                psqt_rows(f->acc[p], old->acc[p], &ops);
                thr_src[p] = f->acc[p];
            } else {
                thr_src[p] = old->acc[p];
            }
        } else if (old_ref->view[p] == f->view[p] && use_cache) {
            /* Same mirror, new king bucket: apply (new_psqt - old_psqt) from bucket caches. */
            CacheEntry *e_old = psqt_cache_sync(old_ref->squares, p, old_ref->bucket[p], old_ref->view[p]);
            CacheEntry *e_new = psqt_cache_sync(f->squares, p, f->bucket[p], f->view[p]);
            acc_diff_merge(f->acc[p], old->acc[p], e_new->acc, e_old->acc);
            thr_src[p] = f->acc[p];
        } else if (use_cache) {
            thr_src[p] = psqt_cache_sync(f->squares, p, f->bucket[p], f->view[p])->acc;
        } else {
            psqt_scratch(f, p);
            thr_src[p] = f->acc[p];
        }
    }

    /* Threat part: share bitboard scanning and 4-row orbit lookups across both perspectives. */
    if (old_ref->view[0] == f->view[0] && old_ref->view[1] == f->view[1]) {
        uint32_t add0[CAP + 1], sub0[CAP + 1], add1[CAP + 1], sub1[CAP + 1];
        int na0 = 0, ns0 = 0, na1 = 0, ns1 = 0;
        uint32_t flip_xor = ((f->view[0] ^ f->view[1]) & 4u) ? 3u : 1u;
        edge_deltas_both(f, old_ref, changed, affected_lk, affected_d, affected_o, cap_sq_bb, flip_xor,
                         add0, &na0, add1, &na1, sub0, &ns0, sub1, &ns1);
        pawn_pairs_both(f, changed, flip_xor, add0, &na0, add1, &na1);
        pawn_pairs_both(old_ref, changed, flip_xor, sub0, &ns0, sub1, &ns1);
        RowOps ops0 = {add0, sub0, na0, ns0};
        RowOps ops1 = {add1, sub1, na1, ns1};
        aux_rows(f->acc[0], thr_src[0], &ops0);
        aux_rows(f->acc[1], thr_src[1], &ops1);
    } else {
        for (int p = 0; p < 2; p++) {
            if (old_ref->view[p] == f->view[p]) {
                uint32_t add[CAP], sub[CAP];
                int na = 0, ns = 0;
                edge_deltas_one(f, old_ref, changed, affected_lk, affected_d, affected_o, cap_sq_bb,
                                f->view[p], add, &na, sub, &ns);
                na = pawn_pairs(f, changed, f->view[p], add, na);
                ns = pawn_pairs(old_ref, changed, f->view[p], sub, ns);
                RowOps ops = {add, sub, na, ns};
                aux_rows(f->acc[p], thr_src[p], &ops);
            } else {
                threats_scratch(f, p, thr_src[p]);
            }
        }
    }
    f->ready = true;
    f->valid = true;
    f->output_mask = 0;
}

static void build_frame(Frame *f, const Board *b, const Frame *old, bool use_cache) {
    build_frame_ex(f, b, old, 0, false, use_cache);
}

static inline int frame_reuse_cost(const Frame *cand, uint64_t ch,
                                   uint8_t v0, uint8_t v1, uint8_t b0, uint8_t b1) {
    return __builtin_popcountll(ch) + (cand->view[0] != v0) * 16 + (cand->view[1] != v1) * 16 +
           (cand->bucket[0] != b0) * 8 + (cand->bucket[1] != b1) * 8;
}

static Frame *sync_frame(const Board *b, Frame *scratch, bool fresh) {
    int idx = b->ply - base_ply;
    if (fresh || idx < 0 || idx >= FRAMES) { build_frame_ex(scratch, b, NULL, 0, false, false); return scratch; }
    idx = frame_source[idx];
    Frame *f = &frames[idx];
    if (f->ready) return f;
    int k0 = lsb(b->pieces[0][KING]), m0 = (k0 & 7) >= 4 ? 7 : 0;
    uint8_t v0 = (uint8_t)m0, b0 = geometry[(k0 >> 3) * 4 + ((k0 ^ m0) & 7)];
    int k1 = lsb(b->pieces[1][KING]) ^ 56, m1 = (k1 & 7) >= 4 ? 7 : 0;
    uint8_t v1 = (uint8_t)(56 ^ m1), b1 = geometry[(k1 >> 3) * 4 + ((k1 ^ m1) & 7)];
    const Frame *old = NULL;
    uint64_t best_ch = 0;
    int best_sc = 1000000;
    for (int i = idx - 1; i >= 0; i--) {
        if (frames[i].ready) {
            old = &frames[i];
            best_ch = square_diff(old->squares, b->piece_on);
            best_sc = frame_reuse_cost(old, best_ch, v0, v1, b0, b1);
            break;
        }
    }
    if (best_sc > 2) {
        int lo = idx > 2 ? idx - 2 : 0;
        int hi = idx + 2 < FRAMES ? idx + 2 : FRAMES - 1;
        for (int i = lo; i <= hi; i++) {
            if (&frames[i] == old || !frames[i].valid) continue;
            uint64_t ch = square_diff(frames[i].squares, b->piece_on);
            int sc = frame_reuse_cost(&frames[i], ch, v0, v1, b0, b1);
            if (sc < best_sc) { best_sc = sc; best_ch = ch; old = &frames[i]; }
        }
        if (last_frame_idx >= 0 && (last_frame_idx < lo || last_frame_idx > hi) &&
            &frames[last_frame_idx] != old && frames[last_frame_idx].valid) {
            const Frame *lf = &frames[last_frame_idx];
            uint64_t ch = square_diff(lf->squares, b->piece_on);
            int sc = frame_reuse_cost(lf, ch, v0, v1, b0, b1);
            if (sc < best_sc) { best_sc = sc; best_ch = ch; old = lf; }
        }
    }
    if (old && best_ch == 0) {
        if (old != f) *f = *old;
        f->ready = true;
        f->valid = true;
        f->output_mask = 0;
        last_frame_idx = idx;
        return f;
    }
    build_frame_ex(f, b, old, best_ch, old != NULL, true);
    last_frame_idx = idx;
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

/* Pairwise CReLU product of the accumulator, stm half first. */
static void activate_scalar(const Frame *f, const Board *b, uint8_t *x) {
    for (int p = 0; p < 2; p++) {
        int side = b->side ^ p;
        const int16_t *a = f->acc[side];
        for (int i = 0; i < HALF; i++) {
            int k = active_unpack_idx(i);
            x[p * HALF + i] = (uint8_t)((clip(a[k]) * clip(a[k + HALF])) >> 9);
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
        const int16_t *a = f->acc[side];
        for (int i = 0; i < HALF; i += 32) {
            __m256i l0 = _mm256_load_si256((const void *)(a + i));
            __m256i l1 = _mm256_load_si256((const void *)(a + i + 16));
            __m256i r0 = _mm256_load_si256((const void *)(a + i + HALF));
            __m256i r1 = _mm256_load_si256((const void *)(a + i + HALF + 16));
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
        const int16_t *a = f->acc[side];
        for (int i = 0; i < HALF; i += 64) {
            __m512i l0 = _mm512_load_si512((const void *)(a + i));
            __m512i l1 = _mm512_load_si512((const void *)(a + i + 32));
            __m512i r0 = _mm512_load_si512((const void *)(a + i + HALF));
            __m512i r1 = _mm512_load_si512((const void *)(a + i + HALF + 32));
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
    feature_tables();
    const size_t packed_total = PACKED_AUX_BYTES + PSQT_BYTES + WIDTH * 2;
    const size_t page = (size_t)2 << 20;
    size_t size = (packed_total + page - 1) & ~(page - 1);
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
    /* Threat rows packed into 4-row (perspective, mirror) orbits XORed with 0x80. */
    for (int ca = 0; ca < 5; ca++) {
        for (int cv = 0; cv < 12; cv++) {
            if (orbit_base[ca][cv] < 0) continue;
            for (int cf = 0; cf < 64; cf++) {
                if (cf & 4) continue;
                if (ca == PAWN && (cf < 8 || cf >= 56)) continue;
                int cf32 = ((cf >> 3) << 2) | (cf & 3);
                for (Bitboard bb = empty_attacks[ea_idx[ca]][cf]; bb; bb &= bb - 1) {
                    int ct = __builtin_ctzll(bb);
                    uint32_t orbit = (uint32_t)orbit_base[ca][cv] + orbit_lut2[ca][cf32][ct];
                    for (uint32_t vi = 0; vi < 4; vi++) {
                        int cp = (int)(vi & 1u), cm = (int)((vi >> 1) & 1u);
                        int vflip = (cp ? 56 : 0) ^ (cm ? 7 : 0);
                        int va = ca + cp * 6;
                        int vv = pt_of[cv] + ((cv >= 6) ^ cp) * 6;
                        int vf = cf ^ vflip, vt = ct ^ vflip;
                        if (key_dup[va][vv] && vf < vt) {
                            int ta = va; va = vv; vv = ta;
                            int tf = vf; vf = vt; vt = tf;
                        }
                        uint8_t *dst = fresh + (size_t)orbit_slot_id(orbit, vi) * WIDTH;
                        if (pt_of[vv] == PAWN && (vt < 8 || vt >= 56)) {
                            memset(dst, 0x80, WIDTH);
                        } else {
                            const uint8_t *src = bytes + (size_t)raw_threat_id(va, vf, vv, vt) * WIDTH;
                            for (int j = 0; j < WIDTH; j++) dst[j] = (uint8_t)(src[col[j]] ^ 0x80u);
                        }
                    }
                }
            }
        }
    }
    /* Pawn-pair rows packed right after threat orbits. */
    for (uint32_t local_orb = 0; local_orb < PP_ORBITS; local_orb++) {
        uint32_t orbit = THREAT_ORBITS + local_orb;
        for (uint32_t vi = 0; vi < 4; vi++) {
            const uint8_t *src = bytes + (size_t)pp_rep_ids[local_orb][vi] * WIDTH;
            uint8_t *dst = fresh + (size_t)orbit_slot_id(orbit, vi) * WIDTH;
            for (int j = 0; j < WIDTH; j++) dst[j] = (uint8_t)(src[col[j]] ^ 0x80u);
        }
    }
    for (size_t r = 0; r < PSQT + 1; r++) {   /* piece-square rows and the bias row */
        int16_t src[WIDTH], dst[WIDTH];
        memcpy(src, bytes + AUX_BYTES + r * WIDTH * 2, sizeof src);
        for (int j = 0; j < WIDTH; j++) dst[j] = src[col[active_pack_idx(j)]];
        memcpy(fresh + PACKED_AUX_BYTES + r * WIDTH * 2, dst, sizeof dst);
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
    aw = (const uint8_t *)data;
    pw = (const int16_t *)(data + PACKED_AUX_BYTES);
    bias = (const int16_t *)(data + PACKED_BIAS_OFF);
    psqt_rows = psqt_rows_scalar;
    aux_rows = aux_rows_scalar;
    acc_diff_merge = acc_diff_merge_scalar;
    forward = forward_scalar;
    net_tier = "scalar";
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        psqt_rows = psqt_rows_avx2;
        aux_rows = aux_rows_avx2;
        acc_diff_merge = acc_diff_merge_avx2;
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
        acc_diff_merge = acc_diff_merge_avx512;
        forward = forward_avx512;
        net_tier = "avx512";
        if (__builtin_cpu_supports("avx512vnni")) { forward = forward_vnni; net_tier = "avx512-vnni"; }
    }
    network_generation++;
    for (int i = 0; i < FRAMES; i++) { frames[i].ready = false; frames[i].valid = false; frame_source[i] = i; }
    last_frame_idx = -1;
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
        for (int i = 0; i < FRAMES; i++) frames[i].valid = false;
        last_frame_idx = -1;
        cache_generation = network_generation;
    }
    build_frame_ex(&frames[0], b, NULL, 0, false, true);
    last_frame_idx = 0;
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
