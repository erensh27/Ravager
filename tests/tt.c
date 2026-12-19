/* Table replacement and concurrent access invariants; no search games. */
#include "../src/tt.c"
#include <assert.h>
#include <pthread.h>

static void test_decay(void) {
    uint64_t key = UINT64_C(0x1234000000001234);
    TTHit hit;
    tt_store(key, 0, 42, 100, 50, BOUND_UPPER, 12, true);
    assert(!tt_decay_depth(key, 11, BOUND_UPPER));
    assert(!tt_decay_depth(key, 12, BOUND_LOWER));
    assert(!tt_decay_depth(key + 1, 12, BOUND_UPPER));
    assert(tt_decay_depth(key, 12, BOUND_UPPER));
    assert(tt_probe(key, 0, 0, &hit));
    assert(hit.depth == 11 && hit.score == 100 && hit.eval == 50);
    assert(hit.move == 42 && hit.bound == BOUND_UPPER && hit.pv);
    tt_store(key, 0, 43, 101, 51, BOUND_EXACT, 15, false);
    assert(!tt_decay_depth(key, 15, BOUND_EXACT));
    tt_clear();
    tt_store(key, 0, 42, 100, 50, BOUND_LOWER, 6, false);
    assert(!tt_decay_depth(key, 6, BOUND_LOWER));
}

static const TTEntry *entry_of(uint64_t key) {
    TTBucket *bucket = bucket_of(key);
    for (int i = 0; i < BUCKET_SIZE; i++) {
        const TTEntry *e = &bucket->entry[i];
        if (TT_READ(e->depth) && TT_READ(e->key) == (uint16_t)key) return e;
    }
    return NULL;
}

static void test_age(void) {
    uint64_t key = UINT64_C(0x1234000000004321);
    tt_clear();
    for (int bound = BOUND_EXACT; bound <= BOUND_NONE; bound++)
        for (int pv = 0; pv < 2; pv++) {
            tt_store(key, 0, 42, 100, 50, bound, 12, pv != 0);
            const TTEntry *e = entry_of(key);
            assert(e && age_of(e) == 0);
        }

    while (generation != 248) tt_new_search();
    tt_store(key, 0, 42, 100, 50, BOUND_UPPER, 12, true);
    const TTEntry *e = entry_of(key);
    assert(e && age_of(e) == 0);
    tt_new_search();
    assert(generation == 0);
    assert(age_of(e) == 1);
    tt_clear();
    tt_store(key, 0, 42, 100, 50, BOUND_EXACT, 12, false);
    assert(age_of(entry_of(key)) == 0);
}

static void *contend(void *arg) {
    uintptr_t id = (uintptr_t)arg;
    for (int i = 0; i < 30000; i++) {
        uint64_t key = UINT64_C(0x1234000000000000) | (1 + ((i + id) & 15));
        int bound = i & 1 ? BOUND_LOWER : BOUND_UPPER;
        tt_store(key, 0, NO_MOVE, 100, 50, bound, 12, false);
        TTHit hit;
        if (tt_probe(key, 0, 0, &hit)) {
            assert(hit.score == 100 && hit.eval == 50 && hit.move == NO_MOVE);
            assert(hit.depth >= 6 && hit.depth <= 12);
            tt_decay_depth(key, hit.depth, hit.bound);
        }
    }
    return NULL;
}

int main(void) {
    tt_alloc(1);
    test_decay();
    tt_clear();
    test_age();
    tt_clear();
    pthread_t workers[8];
    for (uintptr_t i = 0; i < 8; i++) assert(!pthread_create(&workers[i], NULL, contend, (void *)i));
    for (int i = 0; i < 8; i++) assert(!pthread_join(workers[i], NULL));
    assert(tt_hashfull() >= 0 && tt_hashfull() <= 1000);
    puts("TT depth decay and concurrent access regressions passed");
    return 0;
}
