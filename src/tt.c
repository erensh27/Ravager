/* tt.c — lockless bucketed transposition table.
 *
 * A 32-byte bucket holds three 10-byte entries. The 16-bit verification key
 * comes from the low bits of the Zobrist hash, while the bucket index comes
 * from the high bits (multiply-high), so the two never overlap. Entries are
 * accessed through relaxed atomics without locks. A concurrent replacement
 * may still mix fields; probes recheck the key and search validates moves. */

#define _GNU_SOURCE
#include "bitboard.h"
#include "tt.h"
#include <stdatomic.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

typedef struct {
    _Atomic uint16_t key;
    _Atomic uint16_t move;
    _Atomic int16_t  score;
    _Atomic int16_t  eval;
    _Atomic uint8_t  depth;      /* depth + 1, 0 = empty slot */
    _Atomic uint8_t  genbound;   /* generation << 3 | pv << 2 | bound */
} TTEntry;

#define BUCKET_SIZE 3
typedef struct {
    TTEntry entry[BUCKET_SIZE];
    uint16_t pad;
} TTBucket;
_Static_assert(sizeof(TTEntry) == 10, "TT entry layout");
_Static_assert(sizeof(TTBucket) == 32, "TT bucket layout");
_Static_assert(ATOMIC_SHORT_LOCK_FREE == 2 && ATOMIC_CHAR_LOCK_FREE == 2, "lock-free TT fields required");

#define TT_READ(field) atomic_load_explicit(&(field), memory_order_relaxed)
#define TT_WRITE(field, value) atomic_store_explicit(&(field), (value), memory_order_relaxed)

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
    /* Allocation and clearing happen only while every search worker is idle. */
    for (uint64_t i = 0; i < bucket_count; i++)
        for (int j = 0; j < BUCKET_SIZE; j++) {
            TTEntry *e = &table[i].entry[j];
            atomic_init(&e->key, 0);
            atomic_init(&e->move, 0);
            atomic_init(&e->score, 0);
            atomic_init(&e->eval, 0);
            atomic_init(&e->depth, 0);
            atomic_init(&e->genbound, 0);
        }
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

/* Age in generations, robust to wraparound. */
static inline int age_of(const TTEntry *e) {
    uint8_t stored_generation = TT_READ(e->genbound) & 0xF8;
    return ((GEN_CYCLE + generation - stored_generation) & 0xF8) / GEN_STEP;
}

bool tt_probe(uint64_t hash, int ply, int rule50, TTHit *hit) {
    TTBucket *bucket = bucket_of(hash);
    uint16_t key = (uint16_t)hash;
    for (int i = 0; i < BUCKET_SIZE; i++) {
        const TTEntry *e = &bucket->entry[i];
        if (TT_READ(e->key) != key) continue;
        int depth = TT_READ(e->depth);
        if (!depth) continue;
        hit->move  = TT_READ(e->move);
        hit->score = score_from_tt(TT_READ(e->score), ply, rule50);
        hit->eval  = TT_READ(e->eval);
        hit->depth = depth - 1;
        int genbound = TT_READ(e->genbound);
        hit->bound = genbound & 3;
        hit->pv    = (genbound >> 2) & 1;
        if (TT_READ(e->key) != key) continue;
        return true;
    }
    return false;
}

void tt_store(uint64_t hash, int ply, Move move, int score, int eval,
              int bound, int depth, bool pv) {
    TTBucket *bucket = bucket_of(hash);
    uint16_t key = (uint16_t)hash;
    TTEntry *slot = &bucket->entry[0];
    for (int i = 0; i < BUCKET_SIZE; i++) {
        TTEntry *e = &bucket->entry[i];
        if (!TT_READ(e->depth) || TT_READ(e->key) == key) { slot = e; break; }
        /* Replace the shallowest, oldest entry. */
        if ((int)TT_READ(e->depth) - 4 * age_of(e) < (int)TT_READ(slot->depth) - 4 * age_of(slot)) slot = e;
    }
    if (depth < 0) depth = 0;
    if (depth > 250) depth = 250;
    bool same = TT_READ(slot->depth) && TT_READ(slot->key) == key;
    if (move != NO_MOVE || !same) TT_WRITE(slot->move, move);
    /* Keep a deeper same-position entry unless the new one is exact. */
    if (same && bound != BOUND_EXACT && depth + 4 + 2 * pv <= TT_READ(slot->depth) - 1 && age_of(slot) == 0)
        return;
    TT_WRITE(slot->key, key);
    TT_WRITE(slot->score, (int16_t)score_to_tt(score, ply));
    TT_WRITE(slot->eval, (int16_t)eval);
    TT_WRITE(slot->depth, (uint8_t)(depth + 1));
    TT_WRITE(slot->genbound, (uint8_t)(generation | (pv ? 4 : 0) | (bound & 3)));
}

Move tt_probe_move(uint64_t hash) {
    TTHit hit;
    return tt_probe(hash, 0, 0, &hit) ? hit.move : NO_MOVE;
}

/* Reduce the replacement priority of a deep bound that could not answer
 * this window. Concurrent replacement remains best-effort, as in probes. */
bool tt_decay_depth(uint64_t hash, int expected_depth, int expected_bound) {
    if (expected_depth < 7 || expected_depth > 250 ||
        (expected_bound != BOUND_LOWER && expected_bound != BOUND_UPPER)) return false;
    TTBucket *bucket = bucket_of(hash);
    for (int i = 0; i < BUCKET_SIZE; i++) {
        TTEntry *e = &bucket->entry[i];
        if (TT_READ(e->key) != (uint16_t)hash ||
            (TT_READ(e->genbound) & 3) != expected_bound) continue;
        uint8_t encoded = (uint8_t)(expected_depth + 1);
        return atomic_compare_exchange_strong_explicit(&e->depth, &encoded,
                    (uint8_t)expected_depth, memory_order_relaxed, memory_order_relaxed);
    }
    return false;
}

void tt_prefetch(uint64_t hash) {
    if (table) __builtin_prefetch(bucket_of(hash));
}

int tt_hashfull(void) {
    if (!table) return 0;
    int count = 0, samples = bucket_count < 1000 ? (int)bucket_count : 1000;
    for (int i = 0; i < samples; i++)
        for (int j = 0; j < BUCKET_SIZE; j++) {
            const TTEntry *e = &table[i].entry[j];
            if (TT_READ(e->depth) && age_of(e) == 0) count++;
        }
    return count * 1000 / (samples * BUCKET_SIZE);
}
