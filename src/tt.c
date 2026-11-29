/* tt.c — lockless bucketed transposition table.
 *
 * A 32-byte bucket packs three 21-bit verification keys in one 64-bit word
 * alongside three 8-byte entries. Verification keys come from the low 21 bits
 * of the Zobrist hash while the bucket index comes from the high bits
 * (multiply-high), so the two never overlap. Entries are read and written
 * locklessly with atomic 64-bit accesses, and every TT move is validated
 * before use. */

#define _GNU_SOURCE
#include "bitboard.h"
#include "tt.h"
#ifdef __linux__
#include <sys/mman.h>
#endif

typedef union {
    struct {
        uint16_t move;
        int16_t  score;
        int16_t  eval;
        uint8_t  depth;      /* depth + 1, 0 = empty slot */
        uint8_t  genbound;   /* generation << 3 | pv << 2 | bound */
    };
    uint64_t raw;
} TTEntry;

#define BUCKET_SIZE 3
#define KEY_BITS    21
#define KEY_MASK    ((1ULL << KEY_BITS) - 1ULL)
#define SWAR_ONES   0x0000040000200001ULL
#define SWAR_LOW    (((1ULL << 20) - 1ULL) * SWAR_ONES)
#define SWAR_TOP    ((1ULL << 20) * SWAR_ONES)

typedef struct {
    uint64_t keys;           /* three 21-bit keys packed at offsets 0, 21, 42 */
    TTEntry  entry[BUCKET_SIZE];
} TTBucket;
_Static_assert(sizeof(TTEntry) == 8, "TT entry layout");
_Static_assert(sizeof(TTBucket) == 32, "TT bucket layout");

#define GEN_STEP  8
#define GEN_CYCLE 256

static TTBucket *table = NULL;
static uint64_t bucket_count = 0;
static uint8_t generation = 0;

static inline TTBucket *bucket_of(uint64_t hash) {
    return &table[(uint64_t)(((__uint128_t)hash * bucket_count) >> 64)];
}

bool tt_alloc(int mb) {
    if (mb < 1) mb = 1;
    uint64_t bytes = (uint64_t)mb << 20;
    uint64_t count = bytes / sizeof(TTBucket);
    size_t align = bytes >= ((size_t)2 << 20) ? ((size_t)2 << 20) : 64;
    TTBucket *fresh = rv_aligned_alloc(align, count * sizeof(TTBucket));
    if (!fresh) {
        if (table) return false;   /* keep the old table */
        fprintf(stderr, "info string TT allocation failed\n");
        exit(1);
    }
#ifdef __linux__
    madvise(fresh, count * sizeof(TTBucket), MADV_HUGEPAGE);
#endif
    rv_aligned_free(table);
    table = fresh;
    bucket_count = count;
    tt_clear();
    return true;
}

void tt_clear(void) {
    if (table) memset(table, 0, bucket_count * sizeof(TTBucket));
    generation = 0;
}

void tt_new_search(void) { generation = (uint8_t)(generation + GEN_STEP); }

static inline int score_to_tt(int score, int ply) {
    if (score == SCORE_NONE) return score;
    if (score >= TB_WIN_BOUND) return score + ply;
    if (score <= -TB_WIN_BOUND) return score - ply;
    return score;
}

static inline int score_from_tt(int score, int ply, int rule50) {
    if (score == SCORE_NONE) return score;
    /* A cached decisive distance may outlive the reversible-move budget. */
    int distance = (abs(score) >= MATE_BOUND ? MATE_SCORE : TB_WIN_SCORE) - abs(score);
    if (score >= TB_WIN_BOUND)
        return distance > 100 - rule50 ? EVAL_LIMIT : score - ply;
    if (score <= -TB_WIN_BOUND)
        return distance > 100 - rule50 ? -EVAL_LIMIT : score + ply;
    return score;
}

static inline uint32_t key21(uint64_t hash) {
    return (uint32_t)(hash & KEY_MASK);
}

static inline uint32_t slot_key(uint64_t keys, int idx) {
    return (uint32_t)((keys >> (idx * KEY_BITS)) & KEY_MASK);
}

/* SWAR comparison across all three 21-bit key lanes simultaneously. */
static inline uint64_t swar_match(uint64_t keys, uint32_t key) {
    uint64_t diff = keys ^ ((uint64_t)key * SWAR_ONES);
    return ~(((diff & SWAR_LOW) + SWAR_LOW) | diff) & SWAR_TOP;
}

/* Age in generations, robust to wraparound. */
static inline int age_of(uint8_t genbound, uint8_t gen) {
    return ((GEN_CYCLE + gen - genbound) & 0xF8) / GEN_STEP;
}

bool tt_probe(uint64_t hash, int ply, int rule50, TTHit *hit) {
    const TTBucket *bucket = bucket_of(hash);
    uint32_t key = key21(hash);
    uint64_t keys = __atomic_load_n(&bucket->keys, __ATOMIC_RELAXED);
    for (uint64_t m = swar_match(keys, key); m; m &= m - 1) {
        int i = __builtin_ctzll(m) / KEY_BITS;
        TTEntry e;
        e.raw = __atomic_load_n(&bucket->entry[i].raw, __ATOMIC_RELAXED);
        if (!e.depth) continue;
        hit->move  = e.move;
        hit->score = score_from_tt(e.score, ply, rule50);
        hit->eval  = e.eval;
        hit->depth = e.depth - 1;
        hit->bound = e.genbound & 3;
        hit->pv    = (e.genbound >> 2) & 1;
        return true;
    }
    return false;
}

void tt_store(uint64_t hash, int ply, Move move, int score, int eval,
              int bound, int depth, bool pv) {
    TTBucket *bucket = bucket_of(hash);
    uint32_t key = key21(hash);
    uint64_t keys = __atomic_load_n(&bucket->keys, __ATOMIC_RELAXED);
    uint8_t gen = generation;

    int same_idx = -1, empty_idx = -1, victim_idx = 0;
    TTEntry slot_e = { .raw = 0 }, victim_e = { .raw = 0 };
    int victim_val = 0x7fffffff;

    for (int i = 0; i < BUCKET_SIZE; i++) {
        TTEntry e;
        e.raw = __atomic_load_n(&bucket->entry[i].raw, __ATOMIC_RELAXED);
        if (!e.depth) {
            if (empty_idx < 0) empty_idx = i;
            continue;
        }
        if (slot_key(keys, i) == key) {
            same_idx = i;
            slot_e = e;
            break;
        }
        /* Replace the shallowest, oldest entry, keeping PV entries slightly longer. */
        int val = (int)e.depth - 4 * age_of(e.genbound, gen) + 2 * ((e.genbound >> 2) & 1);
        if (val < victim_val) {
            victim_val = val;
            victim_idx = i;
            victim_e = e;
        }
    }

    if (depth < 0) depth = 0;
    if (depth > 250) depth = 250;

    bool same = (same_idx >= 0);
    int slot_idx = same ? same_idx : (empty_idx >= 0 ? empty_idx : victim_idx);
    if (!same) slot_e = victim_e;

    /* Keep a deeper same-position entry unless the new one is exact or aged. */
    if (same && bound != BOUND_EXACT && depth + 4 + 2 * pv <= slot_e.depth - 1
        && age_of(slot_e.genbound, gen) == 0)
        return;

    TTEntry ne;
    ne.move     = (move != NO_MOVE || !same) ? (uint16_t)move : slot_e.move;
    ne.score    = (int16_t)score_to_tt(score, ply);
    ne.eval     = (int16_t)eval;
    ne.depth    = (uint8_t)(depth + 1);
    ne.genbound = (uint8_t)(gen | (pv ? 4 : 0) | (bound & 3));

    /* Update keys atomically via CAS so concurrent writes to sibling slots never clobber keys. */
    uint64_t mask = KEY_MASK << (slot_idx * KEY_BITS);
    uint64_t val  = (uint64_t)key << (slot_idx * KEY_BITS);
    uint64_t cur  = keys;
    while ((cur & mask) != val) {
        uint64_t next = (cur & ~mask) | val;
        if (__atomic_compare_exchange_n(&bucket->keys, &cur, next, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
    __atomic_store_n(&bucket->entry[slot_idx].raw, ne.raw, __ATOMIC_RELAXED);
}

void tt_penalize(uint64_t hash, int penalty) {
    if (penalty <= 0 || !table) return;
    TTBucket *bucket = bucket_of(hash);
    uint32_t key = key21(hash);
    uint64_t keys = __atomic_load_n(&bucket->keys, __ATOMIC_RELAXED);
    for (uint64_t m = swar_match(keys, key); m; m &= m - 1) {
        int i = __builtin_ctzll(m) / KEY_BITS;
        TTEntry e;
        e.raw = __atomic_load_n(&bucket->entry[i].raw, __ATOMIC_RELAXED);
        if (!e.depth) continue;
        TTEntry ne = e;
        ne.depth = (e.depth > penalty) ? (uint8_t)(e.depth - penalty) : 0;
        __atomic_compare_exchange_n(&bucket->entry[i].raw, &e.raw, ne.raw, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED);
        return;
    }
}

Move tt_probe_move(uint64_t hash) {
    TTHit hit;
    return tt_probe(hash, 0, 0, &hit) ? hit.move : NO_MOVE;
}

void tt_prefetch(uint64_t hash) {
    if (table) __builtin_prefetch(bucket_of(hash));
}

int tt_hashfull(void) {
    if (!table) return 0;
    int count = 0, samples = bucket_count < 1000 ? (int)bucket_count : 1000;
    uint8_t gen = generation;
    for (int i = 0; i < samples; i++)
        for (int j = 0; j < BUCKET_SIZE; j++) {
            TTEntry e;
            e.raw = __atomic_load_n(&table[i].entry[j].raw, __ATOMIC_RELAXED);
            if (e.depth && age_of(e.genbound, gen) == 0) count++;
        }
    return count * 1000 / (samples * BUCKET_SIZE);
}
