/* search.c — Ravager's search.
 *
 * Iterative deepening with aspiration windows over a principal variation
 * search. Each thread owns its board, network state and statistics; the
 * transposition table is shared (lazy SMP).
 *
 * Move ordering: staged picker (TT move, SEE-filtered captures, killer,
 * quiets, losing captures) scored by threat-aware butterfly/piece-to
 * history, 1/2/4-ply continuation history, pawn-structure history and
 * capture history.
 *
 * Static evaluation: network output scaled by remaining material, damped by
 * the fifty-move counter and corrected by pawn, non-pawn, minor-piece and
 * continuation correction histories.
 *
 * Selectivity: razoring, reverse futility pruning, null-move pruning with
 * verification, ProbCut with adaptive depth, internal iterative reduction,
 * hindsight depth adjustment, late move pruning, futility pruning, history
 * pruning, SEE pruning, singular/double/triple and negative extensions,
 * multi-cut, and history/node-type aware late move reductions with
 * deeper/shallower re-searches. Quiescence uses stand-pat, SEE ordering and
 * futility pruning, and searches all evasions when in check. */

#define _GNU_SOURCE

#include "bitboard.h"
#include "tt.h"
#include "search.h"
#include "nnue.h"
#include "tb_syzygy.h"
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#ifdef __linux__
#include <sys/mman.h>
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

void eval_clear_pawn_hash(void);                /* evaluate.c */

int search_verbose = 1;
int move_overhead_ms = 20;

static int multi_pv = 1;

/* ------------------------------------------------------------------ */
/* Parameters (search-scale units: the network's centipawn-like scale). */

enum {
    ASP_DELTA = 13, ASP_DIVISOR = 32838, ASP_GROWTH = 43,
    RFP_MARGIN = 58, RFP_IMPROVING = 85,
    NMP_IMPROVING = 117, NMP_DEPTH_MUL = -8, NMP_EVAL_DIV = 158,
    NMP_NEAR_MARGIN = 39,
    SEE_QUIET_MARGIN = -77, SEE_NOISY_MARGIN = -26, SEE_HIST_MUL = 24,
    FUT_BASE = 74, FUT_MUL = 74,
    RAZOR_BASE = 123, RAZOR_MUL = 250,
    DEXT_MARGIN = 13, TEXT_MARGIN = 197,
    PROBCUT_MARGIN = 195, PROBCUT_IMPROVING = 79, PROBCUT_EVAL_DIV = 287,
    PROBCUT_SEE_SCALE = 265, PROBCUT_ADA_OFFSET = 48, PROBCUT_ADA_DIV = 305,
    HIST_LMR_DIV = 16436, QS_SEE_BOUND = -131, MAIN_SEE_BOUND = -104,
    QS_SEE_HIST_DIV = 50,
    DEEPER_BASE = 32, DEEPER_MUL = 8, SHALLOWER_MARGIN = 16,
    HIST_PRUNE_MARGIN = -3756, QS_FUTILITY = 339,
    LMR_KILLER = 829, LMR_NON_PV = 901, LMR_TTPV = 1559, LMR_TTPV_FAIL_LOW = 1037,
    LMR_CUT = 1576, LMR_NON_IMPROVING = 499, LMR_TT_CAPTURE = 966, LMR_CHECK = 1286,
    LMR_CORR = 494, LMR_ALPHA_RAISE = 396, LMR_OFFSET = 405, LMR_TTPV_DEPTH = 2057,
    LMR_DEPTH_OFFSET = -400, LMR_CUTOFFS = 900,
    LMR_CHAIN = 128,
    MAIN_STAT = 23, CONT1_STAT = 28, CONT2_STAT = 29, CONT4_STAT = 13, TACT_STAT = 46,
    CORR_PAWN_W = 1416, CORR_MINOR_W = 1113, CORR_NONPAWN_W = 1867, CORR_CONT_W = 2034,
    POLICY_SCALE = 227, POLICY_OFFSET = -16, POLICY_MAX = 94,
    HINDSIGHT_EXT = 1419, HINDSIGHT_RED = 2494, HINDSIGHT_RED_EVAL = 128,
    OPTIMISM_OFFSET = 196, OPTIMISM_MAT_BASE = 1869, MATERIAL_SCALE_BASE = 856,
    QUIET_CHECK_SEE = 177,
};

typedef struct { int bonus_mul, bonus_off, bonus_max, malus_mul, malus_off, malus_max; } HistConf;
static const HistConf H_MAIN  = {357, 226, 2241, 111, 561, 915};
static const HistConf H_CONT1 = {287, 150, 3729, 270, 267, 1178};
static const HistConf H_CONT2 = {177, 178, 1596, 280, 130, 943};
static const HistConf H_CONT4 = {177, 185, 1630, 201, -32, 945};
static const HistConf H_PAWN  = {169, 162, 2208, 251, 188, 1281};
static const HistConf H_TACT  = {104, 328, 1248, 29, 394, 1122};

#define MAX_HISTORY     16383
#define CORR_SIZE       16384
#define CORR_MAX        1024
#define PAWN_HIST_SIZE  1024
#define KEY_HISTORY     1024
#define WINNING_BONUS   10000000
#define MIN_WINNING     (WINNING_BONUS - MAX_HISTORY * 4)
#define STACK_OFFSET    6
#define LOW_PLY         4

/* ------------------------------------------------------------------ */
/* Per-thread state. */

typedef int16_t PieceTo[12][64];

typedef struct {
    Bitboard threats, threat_pawn, threat_minor, threat_rook;
    PieceTo *cont;             /* continuation entry of the move made here */
    Move     move, excluded, killer;
    int16_t  static_eval, eval;
    int16_t  reduction;        /* 1024ths of a ply */
    int16_t  ply;
    int16_t  plies_from_null;
    int16_t  critical_ply;     /* start of the current first-choice chain */
    int8_t   piece;            /* moved piece (colour*6+type), -1 for null */
    uint8_t  to;
    uint8_t  dext;             /* double extensions on the path */
    uint8_t  cutoffs;          /* fail-highs among this ply's siblings so far */
    bool     ttpv, tactical;
} Stack;
_Static_assert(sizeof(Stack) == 64, "Stack must fit in one cache line");

typedef struct {
    Board    board;
    int      id;
    _Atomic uint64_t nodes;
    uint64_t local_nodes;
    _Atomic uint64_t tbhits;
    int      seldepth, root_depth, completed, score;
    Move     best_pv[MAX_PLY + 1];
    int      best_pv_len;
    Move     pv[MAX_PLY + 2][MAX_PLY + 2];
    int      pv_len[MAX_PLY + 2];
    _Alignas(64) Stack stack[MAX_PLY + STACK_OFFSET + 4];
    uint64_t keys[KEY_HISTORY + MAX_PLY + 8];
    int      key_root;
    int      optimism[2];
    bool     nmp_banned[2];
    uint64_t root_nodes[64][64];
    Move     root_moves[MAX_MOVES];      /* legal root moves after searchmoves */
    int      root_scores[MAX_MOVES];
    int      root_move_count;
    Move     root_skip[MAX_MULTIPV];     /* MultiPV: already reported moves */
    int      root_skip_count;
    int16_t  from_to[2][2][2][64][64];   /* [side][from threatened][to threatened] */
    int16_t  piece_to[2][2][12][64];
    int16_t  tactical[2][6][12][64];     /* [to threatened][captured][piece][to] */
    PieceTo  cont[2][2][12][64];        /* [in check][tactical][piece][to] */
    int16_t  low_ply[LOW_PLY][64][64];
    PieceTo  pawn_hist[PAWN_HIST_SIZE];
    int16_t  corr_pawn[2][CORR_SIZE][2];  /* queenless / queens present */
    int16_t  corr_nonpawn[2][CORR_SIZE][2];
    int16_t  corr_minor[CORR_SIZE][2];
    int16_t  corr_cont[CORR_SIZE][2];
} ThreadData;

static ThreadData **threads = NULL;
static int thread_count = 0;
static int lmr_table[64][64];
static int lmp_table[2][12];
static int quiet_malus_scale[MAX_MOVES];
static uint64_t cont_keys[13][64];

/* ------------------------------------------------------------------ */
/* Limits and time management (owned by the main thread). */

static atomic_bool stop_flag = false;
static atomic_bool pondering = false;
static pthread_mutex_t wake_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  wake_cond = PTHREAD_COND_INITIALIZER;
static SearchLimits limits;
static struct timespec start_ts;
static bool  time_managed;            /* clock-based ("dynamic") limits */
static double opt_time, hard_time, max_time, base_opt, base_hard;
static int   tm_stability, tm_failed_low;
static double tm_forced;              /* time multiplier once the best move is shown forced */
static Move  tm_prev_best;

static int64_t elapsed_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)(now.tv_sec - start_ts.tv_sec) * 1000 +
           (now.tv_nsec - start_ts.tv_nsec) / 1000000;
}

static uint64_t total_nodes(void) {
    uint64_t n = 0;
    for (int i = 0; i < thread_count; i++)
        n += atomic_load_explicit(&threads[i]->nodes, memory_order_relaxed);
    return n;
}

static uint64_t total_tbhits(void) {
    uint64_t n = 0;
    for (int i = 0; i < thread_count; i++)
        n += atomic_load_explicit(&threads[i]->tbhits, memory_order_relaxed);
    return n;
}

static void setup_time(const Board *b) {
    int us = b->side;
    time_managed = false;
    opt_time = hard_time = max_time = 1e18;
    if (limits.infinite) return;
    if (limits.movetime > 0) {
        hard_time = opt_time = max_time = limits.movetime - move_overhead_ms > 1
                                        ? limits.movetime - move_overhead_ms : 1;
        return;
    }
    if (limits.time[us] <= 0 && limits.inc[us] <= 0) return;   /* depth/nodes/mate only */
    time_managed = true;
    double clock = limits.time[us] > 0 ? limits.time[us] : 0, inc = limits.inc[us];
    max_time = clock * 0.6 - move_overhead_ms;
    if (max_time < 1) max_time = 1;
    double hard = clock * 0.46;
    double opt;
    if (limits.movestogo > 0) {
        int mtg = limits.movestogo < 2 ? 2 : limits.movestogo > 24 ? 24 : limits.movestogo;
        opt = (clock / mtg < max_time ? clock / mtg : max_time) * 0.73;
        if (limits.movestogo == 1) opt = max_time * 0.73;
    } else {
        double computed = clock / 24 + inc * 0.94 - move_overhead_ms;
        if (computed < 1) computed = 1;
        opt = (computed < max_time ? computed : max_time) * 0.73;
    }
    if (hard > opt * 5) hard = opt * 5;
    if (hard > max_time) hard = max_time;
    if (opt > hard) opt = hard;
    base_opt = opt_time = opt;
    base_hard = hard_time = hard;
    tm_stability = 0;
    tm_failed_low = 0;
    tm_forced = 1.0;
    tm_prev_best = NO_MOVE;
}

static void tm_rescale(double node_fraction) {
    static const double stability_scale[5] = {2.50, 1.20, 0.90, 0.80, 0.75};
    double mult = stability_scale[tm_stability < 4 ? tm_stability : 4];
    mult *= 1.0 + 0.34 * tm_failed_low;
    if (node_fraction >= 0) mult *= (1.62 - node_fraction) * 1.40;
    mult *= tm_forced;
    opt_time = base_opt * mult;
    hard_time = base_hard * mult;
    if (opt_time > max_time) opt_time = max_time;
    if (hard_time > max_time) hard_time = max_time;
}

/* Called by the main thread inside the search. */
static inline bool should_stop(ThreadData *t) {
    if (atomic_load_explicit(&stop_flag, memory_order_relaxed)) return true;
    if (t->id != 0) return false;
    if (t->local_nodes & 1023) return false;
    if (limits.nodes && total_nodes() >= limits.nodes) {
        atomic_store(&stop_flag, true);
        return true;
    }
    if (!atomic_load_explicit(&pondering, memory_order_relaxed) && elapsed_ms() >= hard_time) {
        atomic_store(&stop_flag, true);
        return true;
    }
    return false;
}

static inline bool stopped(void) {
    return atomic_load_explicit(&stop_flag, memory_order_relaxed);
}

/* ------------------------------------------------------------------ */
/* Small helpers. */

static inline bool is_decisive(int s) { return s >= TB_WIN_BOUND || s <= -TB_WIN_BOUND; }
static inline int  clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int  mated_in(int ply) { return -MATE_SCORE + ply; }
static inline int  mate_in(int ply) { return MATE_SCORE - ply; }

static inline void add_node(ThreadData *t) {
    uint64_t n = ++t->local_nodes;
    if (__builtin_expect((n & 1023) == 0, 0))
        atomic_store_explicit(&t->nodes, n, memory_order_relaxed);
}

static inline int draw_score(ThreadData *t) {
    return (int)(t->local_nodes & 2) - 1;
}

static inline int captured_type(const Board *b, Move m) {
    if (move_is_ep(m) || b->piece_on[move_to(m)] == EMPTY_SQUARE) return PAWN;
    return b->piece_on[move_to(m)] - (b->side ^ 1) * 6;
}

static inline bool has_bit(Bitboard bb, int sq) { return (bb >> sq) & 1; }

/* Root move filter: go searchmoves and the current MultiPV line. */
static inline bool root_move_allowed(const ThreadData *t, Move m) {
    for (int i = 0; i < t->root_skip_count; i++)
        if (t->root_skip[i] == m) return false;
    for (int i = 0; i < t->root_move_count; i++)
        if (t->root_moves[i] == m) return true;
    return t->root_move_count == 0;
}

/* Preserve the previous order among fail-low moves. Their scout bounds do
 * not establish an ordering, but earlier iterations may have done so. */
static void sort_root_moves(ThreadData *t) {
    for (int i = 1; i < t->root_move_count; i++) {
        Move move = t->root_moves[i];
        int score = t->root_scores[i], j = i;
        while (j > 0 && score > t->root_scores[j - 1]) {
            t->root_moves[j] = t->root_moves[j - 1];
            t->root_scores[j] = t->root_scores[j - 1];
            j--;
        }
        t->root_moves[j] = move;
        t->root_scores[j] = score;
    }
}

static bool searchmoves_allows(const SearchLimits *lim, Move m) {
    if (lim->searchmoves_count == 0) return true;
    for (int i = 0; i < lim->searchmoves_count; i++)
        if (lim->searchmoves[i] == m) return true;
    return false;
}

#if defined(__AVX512VL__) && defined(__AVX512F__)
static inline Bitboard kogge_stone_256(Bitboard sliders, Bitboard occ, __m256i sh1, __m256i sh2, __m256i sh4, __m256i mask) {
    __m256i g = _mm256_set1_epi64x((long long)sliders);
    __m256i p = _mm256_and_si256(_mm256_set1_epi64x((long long)~occ), mask);
    g = _mm256_or_si256(g, _mm256_and_si256(_mm256_rolv_epi64(g, sh1), p));
    p = _mm256_and_si256(p, _mm256_rolv_epi64(p, sh1));
    g = _mm256_or_si256(g, _mm256_and_si256(_mm256_rolv_epi64(g, sh2), p));
    p = _mm256_and_si256(p, _mm256_rolv_epi64(p, sh2));
    g = _mm256_or_si256(g, _mm256_and_si256(_mm256_rolv_epi64(g, sh4), p));
    __m256i a = _mm256_and_si256(_mm256_rolv_epi64(g, sh1), mask);
    __m128i lo = _mm_or_si128(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    return (Bitboard)_mm_cvtsi128_si64(lo) | (Bitboard)_mm_extract_epi64(lo, 1);
}
static inline Bitboard bishop_attacks_sw(Bitboard b, Bitboard occ) {
    const __m256i m = _mm256_set_epi64x((long long)~(FILE_H | RANK_8), (long long)~(FILE_A | RANK_8),
                                        (long long)~(FILE_A | RANK_1), (long long)~(FILE_H | RANK_1));
    return kogge_stone_256(b, occ, _mm256_set_epi64x(55, 57, 9, 7),
                           _mm256_set_epi64x(46, 50, 18, 14), _mm256_set_epi64x(28, 36, 36, 28), m);
}
static inline Bitboard rook_attacks_sw(Bitboard r, Bitboard occ) {
    const __m256i m = _mm256_set_epi64x((long long)~RANK_8, (long long)~FILE_H,
                                        (long long)~RANK_1, (long long)~FILE_A);
    return kogge_stone_256(r, occ, _mm256_set_epi64x(56, 63, 8, 1),
                           _mm256_set_epi64x(48, 62, 16, 2), _mm256_set_epi64x(32, 60, 32, 4), m);
}
#elif defined(__AVX2__)
static inline __m256i shift_4dir(__m256i v, __m256i sh) {
    return _mm256_blend_epi32(_mm256_sllv_epi64(v, sh), _mm256_srlv_epi64(v, sh), 0xF0);
}
static inline Bitboard kogge_stone_256(Bitboard sliders, Bitboard occ, __m256i sh1, __m256i sh2, __m256i sh4, __m256i mask) {
    __m256i g = _mm256_set1_epi64x((long long)sliders);
    __m256i p = _mm256_and_si256(_mm256_set1_epi64x((long long)~occ), mask);
    g = _mm256_or_si256(g, _mm256_and_si256(shift_4dir(g, sh1), p));
    p = _mm256_and_si256(p, shift_4dir(p, sh1));
    g = _mm256_or_si256(g, _mm256_and_si256(shift_4dir(g, sh2), p));
    p = _mm256_and_si256(p, shift_4dir(p, sh2));
    g = _mm256_or_si256(g, _mm256_and_si256(shift_4dir(g, sh4), p));
    __m256i a = _mm256_and_si256(shift_4dir(g, sh1), mask);
    __m128i lo = _mm_or_si128(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    return (Bitboard)_mm_cvtsi128_si64(lo) | (Bitboard)_mm_extract_epi64(lo, 1);
}
static inline Bitboard bishop_attacks_sw(Bitboard b, Bitboard occ) {
    const __m256i m = _mm256_set_epi64x((long long)NOT_FILE_H, (long long)NOT_FILE_A,
                                        (long long)NOT_FILE_A, (long long)NOT_FILE_H);
    return kogge_stone_256(b, occ, _mm256_set_epi64x(9, 7, 9, 7),
                           _mm256_set_epi64x(18, 14, 18, 14), _mm256_set_epi64x(36, 28, 36, 28), m);
}
static inline Bitboard rook_attacks_sw(Bitboard r, Bitboard occ) {
    const __m256i m = _mm256_set_epi64x(-1LL, (long long)NOT_FILE_H, -1LL, (long long)NOT_FILE_A);
    return kogge_stone_256(r, occ, _mm256_set_epi64x(8, 1, 8, 1),
                           _mm256_set_epi64x(16, 2, 16, 2), _mm256_set_epi64x(32, 4, 32, 4), m);
}
#endif

/* Squares attacked by the opponent, split by attacker class. */
static void compute_threats(const Board *b, Stack *ss) {
    int them = b->side ^ 1;
    Bitboard occ = b->occ_all, p = b->pieces[them][PAWN], att;
    att = them == WHITE ? (((p & NOT_FILE_A) << 7) | ((p & NOT_FILE_H) << 9))
                        : (((p & NOT_FILE_A) >> 9) | ((p & NOT_FILE_H) >> 7));
    ss->threat_pawn = att;
    Bitboard kn = b->pieces[them][KNIGHT];
    att |= ((kn & ~(FILE_A | FILE_B)) << 6)  | ((kn & ~(FILE_G | FILE_H)) << 10)
         | ((kn & ~FILE_A) << 15)            | ((kn & ~FILE_H) << 17)
         | ((kn & ~(FILE_G | FILE_H)) >> 6)  | ((kn & ~(FILE_A | FILE_B)) >> 10)
         | ((kn & ~FILE_H) >> 15)            | ((kn & ~FILE_A) >> 17);
#if defined(__AVX2__) || (defined(__AVX512VL__) && defined(__AVX512F__))
    Bitboard bi = b->pieces[them][BISHOP];
    if (bi) att |= bishop_attacks_sw(bi, occ);
    ss->threat_minor = att;
    Bitboard rk = b->pieces[them][ROOK];
    if (rk) att |= rook_attacks_sw(rk, occ);
    ss->threat_rook = att;
    Bitboard qn = b->pieces[them][QUEEN];
    if (qn) att |= bishop_attacks_sw(qn, occ) | rook_attacks_sw(qn, occ);
#else
    for (Bitboard n = b->pieces[them][BISHOP]; n; n &= n - 1) att |= bishop_attacks(lsb(n), occ);
    ss->threat_minor = att;
    for (Bitboard n = b->pieces[them][ROOK]; n; n &= n - 1) att |= rook_attacks(lsb(n), occ);
    ss->threat_rook = att;
    for (Bitboard n = b->pieces[them][QUEEN]; n; n &= n - 1) att |= queen_attacks(lsb(n), occ);
#endif
    att |= king_attack_table[lsb(b->pieces[them][KING])];
    ss->threats = att;
}

static int material_scale(const Board *b) {
    int n = popcount(b->pieces[0][KNIGHT] | b->pieces[1][KNIGHT] | b->pieces[0][BISHOP] | b->pieces[1][BISHOP]);
    int r = popcount(b->pieces[0][ROOK] | b->pieces[1][ROOK]);
    int q = popcount(b->pieces[0][QUEEN] | b->pieces[1][QUEEN]);
    return (see_values[KNIGHT] * n + see_values[ROOK] * r + see_values[QUEEN] * q) / 32;
}

/* ------------------------------------------------------------------ */
/* Histories. */

static inline int hist_bonus(const HistConf *c, int depth) {
    int v = c->bonus_mul * depth + c->bonus_off;
    return v < c->bonus_max ? v : c->bonus_max;
}
static inline int hist_malus(const HistConf *c, int depth) {
    int v = c->malus_mul * depth + c->malus_off;
    return v < c->malus_max ? v : c->malus_max;
}
static inline int hist_delta(const HistConf *c, int depth, bool good) {
    return good ? hist_bonus(c, depth) : -hist_malus(c, depth);
}

static inline int quiet_delta(const HistConf *c, int depth, bool good, int scale) {
    return good ? hist_bonus(c, depth) : -hist_malus(c, depth) * scale / 1024;
}

static inline void gravity(int16_t *v, int modulator, int delta, int max) {
    int nv = *v + delta - modulator * abs(delta) / max;
    *v = (int16_t)clampi(nv, -max, max);
}

static inline int main_history(const ThreadData *t, const Stack *ss, int side, int from, int to, int piece) {
    int ft = has_bit(ss->threats, from), tt = has_bit(ss->threats, to);
    return (t->piece_to[ft][tt][piece][to] + t->from_to[side][ft][tt][from][to]) / 2;
}

static inline int pawn_index(const Board *b) { return (int)(b->pawn_key % PAWN_HIST_SIZE); }

static inline int cont_value(const Stack *ss, int back, int piece, int to) {
    const Stack *p = ss - back;
    return p->cont ? (*p->cont)[piece][to] : 0;
}

static int quiet_stat(const ThreadData *t, const Stack *ss, Move m, int piece) {
    int from = move_from(m), to = move_to(m);
    return main_history(t, ss, t->board.side, from, to, piece) * MAIN_STAT
         + cont_value(ss, 1, piece, to) * CONT1_STAT
         + cont_value(ss, 2, piece, to) * CONT2_STAT
         + cont_value(ss, 4, piece, to) * CONT4_STAT;
}

static int tactical_stat(const ThreadData *t, const Stack *ss, Move m, int piece) {
    int to = move_to(m);
    return t->tactical[has_bit(ss->threats, to)][captured_type(&t->board, m)][piece][to] * TACT_STAT;
}

static void update_main(ThreadData *t, Bitboard threats, int side, int from, int to, int piece, int delta) {
    if (!delta) return;
    int ft = has_bit(threats, from), tt = has_bit(threats, to);
    gravity(&t->piece_to[ft][tt][piece][to], t->piece_to[ft][tt][piece][to], delta, MAX_HISTORY);
    gravity(&t->from_to[side][ft][tt][from][to], t->from_to[side][ft][tt][from][to], delta, MAX_HISTORY);
}

static void update_cont_scaled(Stack *ss, int piece, int to, int depth, bool good, int scale) {
    static const int backs[3] = {1, 2, 4}, muls[3] = {CONT1_STAT, CONT2_STAT, CONT4_STAT};
    static const HistConf *confs[3] = {&H_CONT1, &H_CONT2, &H_CONT4};
    int sum = 0;
    for (int i = 0; i < 3; i++) sum += muls[i] * cont_value(ss, backs[i], piece, to);
    sum /= 32;
    for (int i = 0; i < 3; i++) {
        Stack *p = ss - backs[i];
        if (!p->cont) continue;
        int d = quiet_delta(confs[i], depth, good, scale);
        if (d) gravity(&(*p->cont)[piece][to], sum, d, MAX_HISTORY);
    }
}

static void update_cont(Stack *ss, int piece, int to, int depth, bool good) {
    update_cont_scaled(ss, piece, to, depth, good, 1024);
}

static void update_quiet_scaled(ThreadData *t, Stack *ss, Move m, int depth, bool good, int scale) {
    const Board *b = &t->board;
    int from = move_from(m), to = move_to(m), piece = b->piece_on[from];
    int md = quiet_delta(&H_MAIN, depth, good, scale);
    if (md) {
        update_main(t, ss->threats, b->side, from, to, piece, md);
        if (ss->ply < LOW_PLY && (md / 2)) {
            int16_t *lp = &t->low_ply[ss->ply][from][to];
            gravity(lp, *lp, md / 2, MAX_HISTORY);
        }
    }
    update_cont_scaled(ss, piece, to, depth, good, scale);
    int pd = quiet_delta(&H_PAWN, depth, good, scale);
    if (pd) {
        int16_t *ph = &t->pawn_hist[pawn_index(b)][piece][to];
        gravity(ph, *ph, pd, MAX_HISTORY);
    }
}

static void update_quiet_single(ThreadData *t, Stack *ss, Move m, int depth, bool good) {
    update_quiet_scaled(t, ss, m, depth, good, 1024);
}

static void update_tactical(ThreadData *t, Stack *ss, const Move *moves, int n, Move best, int depth) {
    const Board *b = &t->board;
    int good = hist_delta(&H_TACT, depth, true), bad = hist_delta(&H_TACT, depth, false);
    for (int i = 0; i < n; i++) {
        Move m = moves[i];
        int to = move_to(m);
        int16_t *v = &t->tactical[has_bit(ss->threats, to)][captured_type(b, m)][b->piece_on[move_from(m)]][to];
        gravity(v, *v, m == best ? good : bad, MAX_HISTORY);
    }
}

/* Bonus/malus for the move that led to this node, from its own perspective. */
static void update_inbound(ThreadData *t, Stack *ss, int delta) {
    Stack *prev = ss - 1;
    if (prev->move == NO_MOVE || prev->tactical || prev->piece < 0) return;
    update_main(t, prev->threats, t->board.side ^ 1, move_from(prev->move), prev->to, prev->piece, delta);
}

/* Correction history. */
static inline int corr_sign(uint64_t key) { return 1 - 2 * (int)(key >> 63); }
static inline int queen_context(const Board *b) {
    return (b->pieces[WHITE][QUEEN] | b->pieces[BLACK][QUEEN]) != 0;
}
static inline int16_t *corr_slot(int16_t table[][2], uint64_t key, int side) {
    return &table[key & (CORR_SIZE - 1)][side];
}
static inline uint64_t cont_corr_key(const Stack *ss, int back) {
    const Stack *a = ss - 1, *c = ss - back;
    return cont_keys[a->piece < 0 ? 12 : a->piece][a->to] ^ cont_keys[c->piece < 0 ? 12 : c->piece][c->to];
}

static int correction(const ThreadData *t, const Stack *ss) {
    const Board *b = &t->board;
    int us = b->side;
    int32_t adj = 0;
    adj += CORR_PAWN_W * corr_sign(b->pawn_key) *
           t->corr_pawn[queen_context(b)][b->pawn_key & (CORR_SIZE - 1)][us];
    adj += CORR_MINOR_W * corr_sign(b->minor_key) * t->corr_minor[b->minor_key & (CORR_SIZE - 1)][us];
    for (int c = 0; c < 2; c++)
        adj += CORR_NONPAWN_W * corr_sign(b->nonpawn_key[c]) *
               t->corr_nonpawn[c][b->nonpawn_key[c] & (CORR_SIZE - 1)][us];
    if (ss->ply > 2) {
        uint64_t k = cont_corr_key(ss, 2);
        adj += CORR_CONT_W * corr_sign(k) * t->corr_cont[k & (CORR_SIZE - 1)][us];
    }
    if (ss->ply > 4) {
        uint64_t k = cont_corr_key(ss, 4);
        adj += CORR_CONT_W * corr_sign(k) * t->corr_cont[k & (CORR_SIZE - 1)][us];
    }
    /* Exact signed division toward zero by 0x40000 (1 << 18). */
    int32_t v = adj * 12;
    return (v + ((v >> 31) & ((1 << 18) - 1))) >> 18;
}

/* Exact integer equivalent of (int)((1.0f + log2f(complexity + 1.0f) / 10.0f) * 8.0f). */
static inline int complexity_factor(int complexity) {
    if (complexity < 2)     return 8;
    if (complexity < 5)     return 9;
    if (complexity < 13)    return 10;
    if (complexity < 31)    return 11;
    if (complexity < 76)    return 12;
    if (complexity < 181)   return 13;
    if (complexity < 430)   return 14;
    if (complexity < 1023)  return 15;
    if (complexity < 2435)  return 16;
    if (complexity < 5792)  return 17;
    if (complexity < 13777) return 18;
    if (complexity < 32767) return 19;
    if (complexity < 77935) return 20;
    return (int)((1.0f + log2f((float)complexity + 1.0f) / 10.0f) * 8.0f);
}

static void update_correction(ThreadData *t, const Stack *ss, int depth, int complexity, int diff) {
    const Board *b = &t->board;
    int us = b->side;
    int factor = complexity_factor(complexity);
    int bonus = clampi(diff * depth * factor / 64, -CORR_MAX / 4, CORR_MAX / 4);
    if (!bonus) return;
    int16_t *e;
#define CORR_UPDATE(slot, key) do { e = (slot); int sb = bonus * corr_sign(key); gravity(e, *e, sb, CORR_MAX); } while (0)
    CORR_UPDATE(corr_slot(t->corr_pawn[queen_context(b)], b->pawn_key, us), b->pawn_key);
    CORR_UPDATE(corr_slot(t->corr_minor, b->minor_key, us), b->minor_key);
    for (int c = 0; c < 2; c++)
        CORR_UPDATE(corr_slot(t->corr_nonpawn[c], b->nonpawn_key[c], us), b->nonpawn_key[c]);
    if (ss->ply > 2) { uint64_t k = cont_corr_key(ss, 2); CORR_UPDATE(corr_slot(t->corr_cont, k, us), k); }
    if (ss->ply > 4) { uint64_t k = cont_corr_key(ss, 4); CORR_UPDATE(corr_slot(t->corr_cont, k, us), k); }
#undef CORR_UPDATE
}

/* ------------------------------------------------------------------ */
/* Evaluation. */

static int raw_eval(ThreadData *t) {
    Board *b = &t->board;
    int v = (nnue_loaded && nnue_enabled) ? nnue_raw_output(b, false) : evaluate(b);
    return clampi(v, -EVAL_LIMIT + 1024, EVAL_LIMIT - 1024);
}

static int adjust_eval(const ThreadData *t, int raw, int corr) {
    const Board *b = &t->board;
    int material = material_scale(b);
    int v = (raw * (MATERIAL_SCALE_BASE + material) +
             t->optimism[b->side] * (OPTIMISM_MAT_BASE + material) / 32) / 1024;
    int clock = b->half_move_clock < 100 ? b->half_move_clock : 100;
    v = v * (200 - clock) / 200;
    return clampi(v + corr, -EVAL_LIMIT, EVAL_LIMIT);
}

/* ------------------------------------------------------------------ */
/* Draw detection. */

static bool is_draw(ThreadData *t, const Stack *ss) {
    const Board *b = &t->board;
    if (b->half_move_clock >= 100) {
        if (!b->checkers) return true;
        MoveList evasions;
        generate_evasions(&t->board, &evasions);
        return evasions.count != 0;  /* Checkmate takes precedence. */
    }
    if (is_insufficient_material(b)) return true;
    int idx = t->key_root + ss->ply;
    int span = b->half_move_clock < ss->plies_from_null ? b->half_move_clock : ss->plies_from_null;
    int stop = idx - span, matches = 0;
    if (stop < 0) stop = 0;
    for (int i = idx - 4; i >= stop; i -= 2)
        if (t->keys[i] == b->hash && (i > t->key_root || ++matches == 2)) return true;
    return false;
}

/* A reversible move reaches a position seen earlier in the search tree. */
static bool upcoming_repetition(ThreadData *t, const Stack *ss) {
    int span = t->board.half_move_clock;
    if (span > ss->plies_from_null) span = ss->plies_from_null;
    if (span > ss->ply - 1) span = ss->ply - 1;
    return board_upcoming_repetition(&t->board, t->keys, t->key_root + ss->ply, span);
}

/* ------------------------------------------------------------------ */
/* Move picker. */

typedef enum { ST_TT, ST_GEN_NOISY, ST_GOOD_NOISY, ST_KILLER, ST_GEN_QUIET, ST_REMAINING,
               ST_GEN_EVASIONS, ST_EVASIONS, ST_DONE } Stage;

typedef struct {
    MoveList list;
    int   idx;
    Stage stage;
    Move  tt_move, killer;
    bool  skip_quiets, quiets_compacted;
    bool  noisy_only, in_check, history_see, threats_ready;
    int   see_threshold;
} Picker;

static void picker_init(Picker *p, const Board *b, Move tt_move, Move killer, int see_threshold, bool noisy_only) {
    p->list.count = 0;
    p->idx = 0;
    p->stage = ST_TT;
    p->tt_move = tt_move;
    p->killer = killer;
    p->skip_quiets = false;
    p->quiets_compacted = false;
    p->in_check = b->checkers != 0;
    p->noisy_only = noisy_only && !p->in_check;
    p->see_threshold = see_threshold;
    p->history_see = false;
    p->threats_ready = true;
}

static void score_noisy(const ThreadData *t, const Stack *ss, MoveList *ml, int start) {
    static const int mvv[6] = {0, 2400, 2400, 4800, 9600, 0};
    const Board *b = &t->board;
    for (int i = start; i < ml->count; i++) {
        Move m = ml->moves[i];
        int to = move_to(m), cap = captured_type(b, m);
        ml->scores[i] = WINNING_BONUS + mvv[cap] +
                        t->tactical[has_bit(ss->threats, to)][cap][b->piece_on[move_from(m)]][to];
        if (move_is_promo(m)) {
            static const int promotion_gain[4] = {2400, 2400, 4800, 9600};
            ml->scores[i] += promotion_gain[move_promo(m)];
        }
    }
}

static void score_quiets(const ThreadData *t, const Stack *ss, MoveList *ml, int start) {
    if (start >= ml->count) return;
    const Board *b = &t->board;
    int us = b->side, them = us ^ 1;
    const PieceTo *c1 = (ss - 1)->cont, *c2 = (ss - 2)->cont;
    const PieceTo *ph = &t->pawn_hist[pawn_index(b)];
    Bitboard occ = b->occ_all;
    Bitboard their_king = b->pieces[them][KING], their_queens = b->pieces[them][QUEEN];
    Bitboard their_rooks = b->pieces[them][ROOK];
    Bitboard their_minors = b->pieces[them][KNIGHT] | b->pieces[them][BISHOP];
    Bitboard their_pawns = b->pieces[them][PAWN], our_pawns = b->pieces[us][PAWN];
    int eksq = lsb(their_king);
    Bitboard check_sq[6];
    check_sq[PAWN]   = pawn_attack_table[them][eksq];
    check_sq[KNIGHT] = knight_attack_table[eksq];
    check_sq[BISHOP] = bishop_attacks(eksq, occ);
    check_sq[ROOK]   = rook_attacks(eksq, occ);
    check_sq[QUEEN]  = check_sq[BISHOP] | check_sq[ROOK];
    check_sq[KING]   = king_attack_table[eksq]; /* match pseudo-legal move_gives_check() */
    Bitboard rq = b->pieces[us][ROOK] | b->pieces[us][QUEEN];
    Bitboard bq = b->pieces[us][BISHOP] | b->pieces[us][QUEEN];
    Bitboard snipers = (rook_empty_attacks[eksq] & rq) | (bishop_empty_attacks[eksq] & bq);
    Bitboard dc = 0;
    while (snipers) {
        int sq = lsb_pop(&snipers);
        Bitboard btw = between_table[eksq][sq] & occ;
        if (btw && !(btw & (btw - 1))) dc |= btw;
    }
    for (int i = start; i < ml->count; i++) {
        Move m = ml->moves[i];
        int from = move_from(m), to = move_to(m), piece = b->piece_on[from], pt = piece - us * 6;
        int s = main_history(t, ss, us, from, to, piece);
        if (ss->ply < LOW_PLY) s += t->low_ply[ss->ply][from][to];
        if (c1) s += (*c1)[piece][to];
        if (c2) s += (*c2)[piece][to];
        s += (*ph)[piece][to];
        bool gives_check = (__builtin_expect(move_flags(m) == FLAG_NORMAL, 1) && !(dc & (1ULL << from)))
            ? ((check_sq[pt] & (1ULL << to)) != 0)
            : move_gives_check(b, m);
        if (gives_check && see_ge(b, m, -QUIET_CHECK_SEE)) s += 10000;
        switch (pt) {
            case PAWN:
                if (pawn_attack_table[them][to] & our_pawns) {   /* the pawn is defended there */
                    Bitboard a = pawn_attack_table[us][to];
                    if (a & their_king) s += 10000;
                    else if (a & their_queens) s += 8000;
                    else if (a & their_rooks) s += 6000;
                    else if (a & their_minors) s += 4000;
                    else if (a & their_pawns) s += 1000;
                }
                break;
            case KNIGHT: case BISHOP:
                if (has_bit(ss->threat_pawn, from)) s += 4000;
                if (has_bit(ss->threat_pawn, to)) s -= 4000;
                break;
            case ROOK:
                if (has_bit(ss->threat_minor, from)) s += 8000;
                if (has_bit(ss->threat_minor, to)) s -= 8000;
                break;
            case QUEEN:
                if (has_bit(ss->threat_rook, from)) s += 12000;
                if (has_bit(ss->threat_rook, to)) s -= 12000;
                break;
            default: break;
        }
        ml->scores[i] = s;
    }
}

/* First index attaining the maximum score in [start, count). */
static int picker_best_index_scalar(const int *s, int start, int count) {
    int best = start;
    for (int i = start + 1; i < count; i++)
        if (s[i] > s[best]) best = i;
    return best;
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
static int picker_best_index_avx2(const int *s, int start, int count) {
    if (count - start < 8) return picker_best_index_scalar(s, start, count);
    __m256i mx = _mm256_loadu_si256((const void *)(s + start));
    int i = start + 8;
    for (; i + 7 < count; i += 8)
        mx = _mm256_max_epi32(mx, _mm256_loadu_si256((const void *)(s + i)));
    __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(mx), _mm256_extracti128_si256(mx, 1));
    m128 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0x4E));
    m128 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0xB1));
    int best_val = _mm_cvtsi128_si32(m128);
    for (int t = i; t < count; t++)
        if (s[t] > best_val) best_val = s[t];
    __m256i target = _mm256_set1_epi32(best_val);
    for (int j = start; j + 7 < count; j += 8) {
        int mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_loadu_si256((const void *)(s + j)), target)));
        if (mask) return j + __builtin_ctz((unsigned)mask);
    }
    for (int j = i; j < count; j++)
        if (s[j] == best_val) return j;
    return start;
}

__attribute__((target("avx512f,avx2")))
static int picker_best_index_avx512(const int *s, int start, int count) {
    if (count - start < 16) return picker_best_index_avx2(s, start, count);
    __m512i mx = _mm512_loadu_si512((const void *)(s + start));
    int i = start + 16;
    for (; i + 15 < count; i += 16)
        mx = _mm512_max_epi32(mx, _mm512_loadu_si512((const void *)(s + i)));
    int best_val = _mm512_reduce_max_epi32(mx);
    for (int t = i; t < count; t++)
        if (s[t] > best_val) best_val = s[t];
    __m512i target = _mm512_set1_epi32(best_val);
    for (int j = start; j + 15 < count; j += 16) {
        __mmask16 mask = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512((const void *)(s + j)), target);
        if (mask) return j + __builtin_ctz((unsigned)mask);
    }
    for (int j = i; j < count; j++)
        if (s[j] == best_val) return j;
    return start;
}
#endif

static int (*picker_best_index)(const int *, int, int) = picker_best_index_scalar;

/* Best remaining move, demoting captures that fail the SEE threshold. */
static int picker_see_threshold(const Picker *p, const ThreadData *t, const Stack *ss, Move m) {
    if (!p->history_see) return p->see_threshold;
    const Board *b = &t->board;
    int to = move_to(m);
    int history = t->tactical[has_bit(ss->threats, to)][captured_type(b, m)][b->piece_on[move_from(m)]][to];
    return p->see_threshold - history / QS_SEE_HIST_DIV;
}

static int picker_select(Picker *p, const ThreadData *t, const Stack *ss) {
    const Board *b = &t->board;
    MoveList *ml = &p->list;
    while (p->idx < ml->count) {
        int best = (ml->count - p->idx <= 1) ? p->idx : picker_best_index(ml->scores, p->idx, ml->count);
        if (!p->in_check && ml->scores[best] >= MIN_WINNING &&
            !see_ge(b, ml->moves[best], picker_see_threshold(p, t, ss, ml->moves[best]))) {
            ml->scores[best] -= WINNING_BONUS;
            continue;
        }
        Move tm = ml->moves[p->idx]; ml->moves[p->idx] = ml->moves[best]; ml->moves[best] = tm;
        int ts = ml->scores[p->idx]; ml->scores[p->idx] = ml->scores[best]; ml->scores[best] = ts;
        return p->idx;
    }
    return -1;
}

static Move picker_next(Picker *p, ThreadData *t, Stack *ss) {
    Board *b = &t->board;
    for (;;) switch (p->stage) {
    case ST_TT:
        p->stage = p->in_check ? ST_GEN_EVASIONS : ST_GEN_NOISY;
        if (p->tt_move != NO_MOVE) {
            if (!p->noisy_only) return p->tt_move;
            if (move_is_noisy(b, p->tt_move)) {
                if (!p->threats_ready) { compute_threats(b, ss); p->threats_ready = true; }
                if (see_ge(b, p->tt_move, picker_see_threshold(p, t, ss, p->tt_move)))
                    return p->tt_move;
            }
        }
        break;
    case ST_GEN_NOISY:
        generate_captures(b, &p->list);
        if (p->list.count == 0) {
            p->stage = p->noisy_only ? ST_DONE : ST_KILLER;
            break;
        }
        if (!p->threats_ready) { compute_threats(b, ss); p->threats_ready = true; }
        score_noisy(t, ss, &p->list, 0);
        p->stage = ST_GOOD_NOISY;
        break;
    case ST_GOOD_NOISY: {
        int i = picker_select(p, t, ss);
        if (i >= 0 && p->list.scores[i] >= MIN_WINNING) {
            p->idx++;
            if (p->list.moves[i] == p->tt_move) continue;
            return p->list.moves[i];
        }
        p->stage = p->noisy_only ? ST_DONE : ST_KILLER;
        break;
    }
    case ST_KILLER:
        p->stage = ST_GEN_QUIET;
        if (!p->skip_quiets && p->killer != NO_MOVE && p->killer != p->tt_move &&
            !move_is_noisy(b, p->killer) && move_is_pseudo_legal(b, p->killer))
            return p->killer;
        break;
    case ST_GEN_QUIET:
        p->stage = ST_REMAINING;
        if (!p->skip_quiets) {
            int start = p->list.count;
            generate_quiets_into(b, &p->list);
            score_quiets(t, ss, &p->list, start);
        }
        break;
    case ST_REMAINING: {
        if (p->skip_quiets && !p->quiets_compacted) {
            /* Drop remaining quiets in one pass so picker_select never rescans them. */
            int out = p->idx;
            for (int k = p->idx; k < p->list.count; k++) {
                Move m = p->list.moves[k];
                if (move_is_noisy(b, m)) {
                    p->list.moves[out] = m;
                    p->list.scores[out++] = p->list.scores[k];
                }
            }
            p->list.count = out;
            p->quiets_compacted = true;
        }
        int i = picker_select(p, t, ss);
        if (i < 0) { p->stage = ST_DONE; return NO_MOVE; }
        p->idx++;
        Move m = p->list.moves[i];
        if (m == p->tt_move || m == p->killer) continue;
        return m;
    }
    case ST_GEN_EVASIONS:
        if (!p->threats_ready) { compute_threats(b, ss); p->threats_ready = true; }
        generate_evasions(b, &p->list);
        for (int i = 0; i < p->list.count; i++) {
            Move m = p->list.moves[i];
            int from = move_from(m), to = move_to(m), piece = b->piece_on[from];
            p->list.scores[i] = move_is_noisy(b, m)
                ? WINNING_BONUS + see_values[captured_type(b, m)]
                : main_history(t, ss, b->side, from, to, piece) + cont_value(ss, 1, piece, to);
        }
        p->stage = ST_EVASIONS;
        break;
    case ST_EVASIONS: {
        int i = picker_select(p, t, ss);
        if (i < 0) { p->stage = ST_DONE; return NO_MOVE; }
        p->idx++;
        if (p->list.moves[i] == p->tt_move) continue;
        return p->list.moves[i];
    }
    case ST_DONE:
    default:
        return NO_MOVE;
    }
}

/* ------------------------------------------------------------------ */
/* Make/unmake wrappers that maintain the search stack. */

static inline void do_move(ThreadData *t, Stack *ss, Move m, bool tactical) {
    Board *b = &t->board;
    int piece = b->piece_on[move_from(m)];
    ss->move = m;
    ss->piece = piece;
    ss->to = move_to(m);
    ss->tactical = tactical;
    ss->cont = &t->cont[b->checkers != 0][tactical][piece][ss->to];
    ss->reduction = 0;
    tt_prefetch(board_hash_after(b, m));
    nnue_push_move(b, m);
    make_move(b, m);
    int child_side = b->side;
    __builtin_prefetch(&t->corr_pawn[queen_context(b)][b->pawn_key & (CORR_SIZE - 1)][child_side], 0, 1);
    __builtin_prefetch(&t->corr_minor[b->minor_key & (CORR_SIZE - 1)][child_side], 0, 1);
    __builtin_prefetch(&t->corr_nonpawn[0][b->nonpawn_key[0] & (CORR_SIZE - 1)][child_side], 0, 1);
    __builtin_prefetch(&t->corr_nonpawn[1][b->nonpawn_key[1] & (CORR_SIZE - 1)][child_side], 0, 1);
    if (ss->ply + 1 > 2) {
        uint64_t k = cont_corr_key(ss + 1, 2);
        __builtin_prefetch(&t->corr_cont[k & (CORR_SIZE - 1)][child_side], 0, 1);
    }
    if (ss->ply + 1 > 4) {
        uint64_t k = cont_corr_key(ss + 1, 4);
        __builtin_prefetch(&t->corr_cont[k & (CORR_SIZE - 1)][child_side], 0, 1);
    }
    t->keys[t->key_root + ss->ply + 1] = b->hash;
    (ss + 1)->plies_from_null = ss->plies_from_null + 1;
    (ss + 1)->critical_ply = ss->critical_ply;
    add_node(t);
}

static inline void undo_move(ThreadData *t, Move m) { unmake_move(&t->board, m); }

static inline void do_null(ThreadData *t, Stack *ss) {
    Board *b = &t->board;
    ss->move = NO_MOVE;
    ss->piece = -1;
    ss->to = 0;
    ss->tactical = false;
    ss->cont = NULL;
    nnue_push_null(b);
    make_null_move(b);
    tt_prefetch(b->hash);
    t->keys[t->key_root + ss->ply + 1] = b->hash;
    (ss + 1)->plies_from_null = 0;
    (ss + 1)->critical_ply = ss->ply + 1;
    add_node(t);
}

static inline void update_pv(ThreadData *t, int ply, Move m) {
    t->pv[ply][0] = m;
    int n = t->pv_len[ply + 1];
    memcpy(&t->pv[ply][1], t->pv[ply + 1], (size_t)n * sizeof(Move));
    t->pv_len[ply] = n + 1;
}

static inline Move validated(const Board *b, Move m) {
    return (m != NO_MOVE && move_is_pseudo_legal(b, m) && move_is_legal(b, m)) ? m : NO_MOVE;
}

/* ------------------------------------------------------------------ */
/* Quiescence search. */

static int qsearch(ThreadData *t, Stack *ss, int alpha, int beta, bool pv_node) {
    Board *b = &t->board;
    int ply = ss->ply;
    if (should_stop(t)) return 0;
    if (pv_node) t->pv_len[ply] = 0;
    if (ply > t->seldepth) t->seldepth = ply;
    if (is_draw(t, ss)) return draw_score(t);
    bool in_check = b->checkers != 0;
    if (ply >= MAX_PLY - 1) return in_check ? 0 : adjust_eval(t, raw_eval(t), correction(t, ss));
    alpha = alpha > mated_in(ply) ? alpha : mated_in(ply);
    beta = beta < mate_in(ply + 1) ? beta : mate_in(ply + 1);
    if (alpha >= beta) return alpha;
    if (alpha < 0 && upcoming_repetition(t, ss)) {
        alpha = 0;
        if (alpha >= beta) return alpha;
    }

    TTHit hit = {0};
    bool tt_hit = tt_probe(b->hash, ply, b->half_move_clock, &hit);
    Move tt_move = NO_MOVE;
    if (tt_hit) {
        tt_move = validated(b, hit.move);
        if (hit.move != NO_MOVE && tt_move == NO_MOVE) tt_hit = false;
    }
    if (tt_hit && !pv_node && hit.score != SCORE_NONE && b->half_move_clock < 90 &&
        (hit.bound == BOUND_EXACT || (hit.bound == BOUND_LOWER && hit.score >= beta) ||
         (hit.bound == BOUND_UPPER && hit.score <= alpha)))
        return hit.score;
    ss->ttpv = pv_node || (tt_hit && hit.pv);

    int original_alpha = alpha;
    int raw = SCORE_NONE, stand_pat, corr = 0;
    if (in_check) {
        stand_pat = -INFINITY_SCORE;
        ss->static_eval = SCORE_NONE;
    } else {
        corr = correction(t, ss);
        if (tt_hit) {
            raw = hit.eval != SCORE_NONE ? hit.eval : raw_eval(t);
            stand_pat = ss->static_eval = adjust_eval(t, raw, corr);
            if (hit.score != SCORE_NONE && !is_decisive(hit.score) &&
                (hit.bound == BOUND_EXACT || (hit.bound == BOUND_UPPER && hit.score < stand_pat) ||
                 (hit.bound == BOUND_LOWER && hit.score > stand_pat)))
                stand_pat = hit.score;
        } else {
            raw = raw_eval(t);
            tt_store(b->hash, ply, NO_MOVE, SCORE_NONE, raw, BOUND_NONE, 0, ss->ttpv);
            stand_pat = ss->static_eval = adjust_eval(t, raw, corr);
        }
        if (stand_pat >= beta) {
            int score = is_decisive(stand_pat) ? stand_pat : (stand_pat + beta) / 2;
            if (!tt_hit)
                tt_store(b->hash, ply, NO_MOVE, score, raw, BOUND_LOWER, 0, ss->ttpv);
            return score;
        }
        if (stand_pat > alpha) alpha = stand_pat;
    }

    int best_score = stand_pat, moves_made = 0;
    Move best_move = NO_MOVE;
    int futility = stand_pat + QS_FUTILITY;
    Picker p;
    picker_init(&p, b, tt_move, NO_MOVE, QS_SEE_BOUND, true);
    p.history_see = true;
    p.threats_ready = false;
    Move m;
    while ((m = picker_next(&p, t, ss)) != NO_MOVE) {
        if (!move_is_legal(b, m)) continue;
        bool tactical = move_is_noisy(b, m);
        if (best_score > -TB_WIN_BOUND && tactical && !in_check && futility <= alpha &&
            !is_decisive(futility) && move_to(m) != (ss - 1)->to &&
            !see_ge(b, m, 1) && !move_gives_check(b, m)) {
            if (best_score < futility) best_score = futility;
            continue;
        }
        do_move(t, ss, m, tactical);
        (ss + 1)->ply = ply + 1;
        moves_made++;
        int score = -qsearch(t, ss + 1, -beta, -alpha, pv_node);
        undo_move(t, m);
        if (stopped()) return 0;
        if (score > best_score) {
            best_score = score;
            if (score > alpha) {
                best_move = m;
                alpha = score;
                if (pv_node) update_pv(t, ply, m);
            }
            if (alpha >= beta) break;
        }
    }
    if (moves_made == 0 && in_check) return mated_in(ply);
    if (!is_decisive(best_score) && best_score > beta) best_score = (best_score + beta) / 2;
    int bound = best_score >= beta ? BOUND_LOWER : best_score > original_alpha ? BOUND_EXACT : BOUND_UPPER;
    tt_store(b->hash, ply, best_move, best_score, raw, bound, 0, ss->ttpv);
    return best_score;
}

/* ------------------------------------------------------------------ */
/* Main search. */

static bool zugzwang_unlikely(const Board *b) {
    int us = b->side;
    return (b->occupancy[us] & ~(b->pieces[us][PAWN] | b->pieces[us][KING])) != 0;
}

/* True when one of our pieces is attacked by a cheaper enemy piece. */
static bool hanging_material(const Board *b, const Stack *ss) {
    int us = b->side;
    Bitboard q = b->pieces[us][QUEEN], r = b->pieces[us][ROOK];
    Bitboard minors = b->pieces[us][BISHOP] | b->pieces[us][KNIGHT];
    return (ss->threat_rook & q) || (ss->threat_minor & (q | r)) || (ss->threat_pawn & (q | r | minors));
}

static int estimated_gain(const Board *b, Move m) {
    int v = (b->occ_all & (1ULL << move_to(m))) ? see_values[b->piece_on[move_to(m)] - (b->side ^ 1) * 6] : 0;
    if (move_is_promo(m)) {
        static const int promo_piece[] = {KNIGHT, BISHOP, ROOK, QUEEN};
        v += see_values[promo_piece[move_promo(m)]] - see_values[PAWN];
    } else if (move_is_ep(m)) v = see_values[PAWN];
    return v;
}

static int negamax(ThreadData *t, Stack *ss, int alpha, int beta, int depth, bool cut_node, bool pv_node) {
    if (depth <= 0) return qsearch(t, ss, alpha, beta, pv_node);
    Board *b = &t->board;
    int ply = ss->ply;
    bool root = ply == 0;
    if (root) ss->critical_ply = 0;
    if (should_stop(t)) return 0;
    if (pv_node) t->pv_len[ply] = 0;
    if (ply > t->seldepth) t->seldepth = ply;
    if (depth > MAX_PLY - 1) depth = MAX_PLY - 1;
    bool in_check = b->checkers != 0;

    if (!root) {
        if (is_draw(t, ss)) return draw_score(t);
        if (ply >= MAX_PLY - 1) return in_check ? 0 : adjust_eval(t, raw_eval(t), correction(t, ss));
        alpha = alpha > mated_in(ply) ? alpha : mated_in(ply);
        beta = beta < mate_in(ply + 1) ? beta : mate_in(ply + 1);
        if (alpha >= beta) return alpha;
        if (alpha < 0 && upcoming_repetition(t, ss)) {
            alpha = 0;
            if (alpha >= beta) return alpha;
        }
    }

    Move excluded = ss->excluded;
    TTHit hit;
    bool tt_hit = false;
    Move tt_move = NO_MOVE;
    if (excluded == NO_MOVE && tt_probe(b->hash, ply, b->half_move_clock, &hit)) {
        tt_hit = true;
        tt_move = validated(b, hit.move);
        if (hit.move != NO_MOVE && tt_move == NO_MOVE) tt_hit = false;
    }
    if (!tt_hit) { hit.score = SCORE_NONE; hit.eval = SCORE_NONE; hit.depth = -1; hit.bound = BOUND_NONE; hit.pv = false; }

    if (tt_hit && !pv_node && hit.score != SCORE_NONE && b->half_move_clock < 90) {
        bool proven = (hit.score >= TB_WIN_BOUND && hit.bound == BOUND_LOWER && hit.score >= beta) ||
                      (hit.score <= -TB_WIN_BOUND && hit.bound == BOUND_UPPER && hit.score <= alpha);
        if ((proven || hit.depth >= depth + (hit.score >= beta)) &&
            (hit.bound == BOUND_EXACT || (hit.bound == BOUND_LOWER && hit.score >= beta) ||
             (hit.bound == BOUND_UPPER && hit.score <= alpha))) {
            if (tt_move != NO_MOVE && hit.score >= beta && !move_is_noisy(b, tt_move)) {
                compute_threats(b, ss);
                update_quiet_single(t, ss, tt_move, depth, true);
            }
            return hit.score;
        }
        if (depth >= 7 && hit.depth >= depth + (hit.score >= beta) && !is_decisive(hit.score) &&
            ((hit.bound == BOUND_UPPER && hit.score >= beta) ||
             (hit.bound == BOUND_LOWER && hit.score <= alpha)))
            tt_decay_depth(b->hash, hit.depth, hit.bound);
    }
    bool threats_ready = false;
    if (excluded == NO_MOVE) ss->ttpv = pv_node || (tt_hit && hit.pv);

    /* Tablebases. */
    int syzygy_min = -MATE_SCORE, syzygy_max = MATE_SCORE, wdl;
    if (!root && excluded == NO_MOVE && syzygy_probe_wdl(b, &wdl)) {
        atomic_store_explicit(&t->tbhits,
                              atomic_load_explicit(&t->tbhits, memory_order_relaxed) + 1,
                              memory_order_relaxed);
        int tb_score = wdl > 0 ? TB_WIN_SCORE - ply : wdl < 0 ? -TB_WIN_SCORE + ply : draw_score(t);
        int tb_bound = wdl > 0 ? BOUND_LOWER : wdl < 0 ? BOUND_UPPER : BOUND_EXACT;
        if (tb_bound == BOUND_EXACT || (tb_bound == BOUND_LOWER && tb_score >= beta) ||
            (tb_bound == BOUND_UPPER && tb_score <= alpha)) {
            tt_store(b->hash, ply, NO_MOVE, tb_score, SCORE_NONE, tb_bound,
                     depth + 6 < MAX_PLY - 1 ? depth + 6 : MAX_PLY - 1, ss->ttpv);
            return tb_score;
        }
        if (pv_node && tb_bound == BOUND_LOWER) { if (tb_score > alpha) alpha = tb_score; syzygy_min = tb_score; }
        if (pv_node && tb_bound == BOUND_UPPER) syzygy_max = tb_score;
    }

    /* Static evaluation. */
    int raw = SCORE_NONE, static_eval, eval, corr = correction(t, ss);
    if (in_check) {
        static_eval = eval = SCORE_NONE;
    } else if (excluded != NO_MOVE) {
        static_eval = ss->static_eval;
        eval = ss->eval;
    } else if (tt_hit) {
        raw = hit.eval != SCORE_NONE ? hit.eval : raw_eval(t);
        static_eval = eval = adjust_eval(t, raw, corr);
        if (hit.score != SCORE_NONE &&
            (hit.bound == BOUND_EXACT || (hit.bound == BOUND_UPPER && hit.score < static_eval) ||
             (hit.bound == BOUND_LOWER && hit.score > static_eval)))
            eval = hit.score;
    } else {
        raw = raw_eval(t);
        tt_store(b->hash, ply, NO_MOVE, SCORE_NONE, raw, BOUND_NONE, 0, ss->ttpv);
        static_eval = eval = adjust_eval(t, raw, corr);
    }
    ss->static_eval = static_eval;
    ss->eval = eval;

    int complexity = 0;
    if (tt_hit && static_eval != SCORE_NONE && hit.score != SCORE_NONE && !is_decisive(hit.score) &&
        (hit.bound == BOUND_EXACT || (hit.bound == BOUND_UPPER && hit.score < static_eval) ||
         (hit.bound == BOUND_LOWER && hit.score > static_eval)))
        complexity = abs(static_eval - hit.score);

    /* The previous quiet move is rewarded when it improved the mover's eval. */
    if (!root && (ss - 1)->move != NO_MOVE && (ss - 1)->static_eval != SCORE_NONE &&
        static_eval != SCORE_NONE && !(ss - 1)->tactical && excluded == NO_MOVE) {
        int improvement = -((ss - 1)->static_eval + static_eval) + POLICY_OFFSET;
        update_inbound(t, ss, clampi(improvement * POLICY_SCALE / 32, -POLICY_MAX, POLICY_MAX));
    }

    bool improving = false;
    if (!in_check) {
        if (ply >= 2 && (ss - 2)->static_eval != SCORE_NONE) improving = static_eval > (ss - 2)->static_eval;
        else if (ply >= 4 && (ss - 4)->static_eval != SCORE_NONE) improving = static_eval > (ss - 4)->static_eval;
        else improving = true;
    }
    ss->dext = root ? 0 : (ss - 1)->dext;
    (ss + 1)->killer = NO_MOVE;
    (ss + 2)->cutoffs = 0;
    bool tt_capture = tt_move != NO_MOVE && move_is_noisy(b, tt_move);

    if (!root && !pv_node && !in_check && excluded == NO_MOVE) {
        /* Hindsight depth adjustment from the parent's reduction. */
        if ((ss - 1)->reduction >= HINDSIGHT_EXT && (ss - 1)->static_eval != SCORE_NONE &&
            static_eval + (ss - 1)->static_eval < 0)
            depth++;
        if (depth >= 2 && (ss - 1)->reduction >= HINDSIGHT_RED && (ss - 1)->static_eval != SCORE_NONE &&
            static_eval + (ss - 1)->static_eval > HINDSIGHT_RED_EVAL)
            depth--;

        /* Razoring. */
        if (alpha < 2000 && static_eval < alpha - RAZOR_BASE - RAZOR_MUL * depth) {
            int v = qsearch(t, ss, alpha, beta, false);
            if (v <= alpha) return v;
        }

        /* Reverse futility pruning. */
        if (!ss->ttpv && depth < 9 && beta > -TB_WIN_BOUND && eval < TB_WIN_BOUND && eval >= beta &&
            (tt_move == NO_MOVE || tt_capture)) {
            int base_rfp = RFP_MARGIN * depth + abs(corr) / 2;
            int rfp = base_rfp;
            if (improving && eval - base_rfp < beta && eval - (base_rfp - RFP_IMPROVING) >= beta) {
                compute_threats(b, ss);
                threats_ready = true;
                if (!hanging_material(b, ss)) rfp -= RFP_IMPROVING;
            } else if (improving && eval - (base_rfp - RFP_IMPROVING) >= beta) {
                rfp -= RFP_IMPROVING;
            }
            if (eval - rfp >= beta)
                return beta + (eval - beta) / 3;
        }

        /* Null-move pruning. */
        if (cut_node && (ss - 1)->move != NO_MOVE && depth > 2 &&
            static_eval + improving * NMP_IMPROVING + depth * NMP_DEPTH_MUL >= beta &&
            !t->nmp_banned[b->side] && zugzwang_unlikely(b) &&
            !(tt_hit && hit.bound == BOUND_UPPER && hit.score != SCORE_NONE && hit.score < beta) &&
            !(tt_hit && hit.bound == BOUND_LOWER && tt_move != NO_MOVE &&
              estimated_gain(b, tt_move) > see_values[PAWN] * 2)) {
            int r = 4 + depth / 3 + clampi((static_eval - beta) / NMP_EVAL_DIV, -100, 4) + tt_capture;
            int nm_depth = depth - r;
            ss->reduction = 0;
            do_null(t, ss);
            (ss + 1)->ply = ply + 1;
            int null_score = nm_depth <= 0
                ? -qsearch(t, ss + 1, -beta, -beta + 1, false)
                : -negamax(t, ss + 1, -beta, -beta + 1, nm_depth, false, false);
            unmake_null_move(b);
            if (stopped()) return 0;
            if (null_score >= beta) {
                if (depth < 12 && !is_decisive(beta))
                    return is_decisive(null_score) ? beta : null_score;
                t->nmp_banned[b->side] = true;
                int verify = nm_depth <= 0
                    ? qsearch(t, ss, beta - 1, beta, false)
                    : negamax(t, ss, beta - 1, beta, nm_depth, false, false);
                t->nmp_banned[b->side] = false;
                if (verify >= beta) return verify;
            } else if (!is_decisive(beta) && !is_decisive(null_score) &&
                       null_score >= beta - NMP_NEAR_MARGIN) {
                /* A narrow null fail-low suggests a real move can hold. */
                depth--;
            }
        }
    }
    if (!threats_ready) compute_threats(b, ss);

    /* Internal iterative reduction. */
    if (excluded == NO_MOVE) {
        if (cut_node && depth >= 8 && (tt_move == NO_MOVE || hit.depth + 4 <= depth)) depth--;
        else if (pv_node && depth >= 4 && tt_move == NO_MOVE) depth--;
    }

    /* ProbCut. */
    int pc_beta = beta + PROBCUT_MARGIN - improving * PROBCUT_IMPROVING;
    if (pc_beta > TB_WIN_BOUND - 1) pc_beta = TB_WIN_BOUND - 1;
    if (cut_node && !in_check && excluded == NO_MOVE && depth >= 3 && !is_decisive(beta) &&
        !(tt_hit && hit.score != SCORE_NONE && hit.score < pc_beta)) {
        int depth_base = depth - 3 - (static_eval - beta) / PROBCUT_EVAL_DIV;
        int see_pivot = (pc_beta - static_eval) * PROBCUT_SEE_SCALE / 256;
        Picker p;
        picker_init(&p, b, tt_capture ? tt_move : NO_MOVE, NO_MOVE, see_pivot, true);
        Move m;
        while ((m = picker_next(&p, t, ss)) != NO_MOVE) {
            if (!move_is_legal(b, m)) continue;
            do_move(t, ss, m, true);
            (ss + 1)->ply = ply + 1;
            int value = -qsearch(t, ss + 1, -pc_beta, -pc_beta + 1, false);
            int pc_depth = clampi(depth_base - clampi((value - pc_beta - PROBCUT_ADA_OFFSET) / PROBCUT_ADA_DIV, 0, 3),
                                  0, depth - 1);
            int base_depth = clampi(depth_base, 0, depth - 1);
            int ada_beta = clampi(pc_beta + (base_depth - pc_depth) * PROBCUT_ADA_DIV,
                                  -TB_WIN_BOUND + 1, TB_WIN_BOUND - 1);
            if (value >= pc_beta && pc_depth > 0) {
                value = -negamax(t, ss + 1, -ada_beta, -ada_beta + 1, pc_depth, false, false);
                if (value < ada_beta && pc_beta < ada_beta) {
                    pc_depth = base_depth;
                    value = -negamax(t, ss + 1, -pc_beta, -pc_beta + 1, pc_depth, false, false);
                } else {
                    pc_beta = ada_beta;
                }
            }
            undo_move(t, m);
            if (stopped()) return 0;
            if (value >= pc_beta) {
                tt_store(b->hash, ply, m, value, raw, BOUND_LOWER, pc_depth + 1, ss->ttpv);
                return is_decisive(value) ? value : value - (pc_beta - beta);
            }
        }
    }

    /* Singular extension. */
    int sext = 0;
    if (!root && tt_move != NO_MOVE && excluded == NO_MOVE && depth >= 6 + ss->ttpv &&
        hit.score != SCORE_NONE && !is_decisive(hit.score) &&
        (hit.bound == BOUND_LOWER || hit.bound == BOUND_EXACT) && hit.depth >= depth - 3 &&
        ply < t->root_depth * 2) {
        int r_beta = hit.score - depth * 48 / 64;
        int r_depth = (depth - 1) / 2;
        bool quiet = !move_is_noisy(b, tt_move);
        ss->excluded = tt_move;
        int saved_critical = ss->critical_ply;
        ss->critical_ply = ply;
        int value = negamax(t, ss, r_beta - 1, r_beta, r_depth, cut_node, false);
        ss->critical_ply = saved_critical;
        ss->excluded = NO_MOVE;
        if (stopped()) return 0;
        if (value == SCORE_NONE) sext = 1;
        else if (value < r_beta) {
            if (!pv_node && ss->dext <= 12 && value < r_beta - DEXT_MARGIN)
                sext = 2 + (quiet && value < r_beta - TEXT_MARGIN);
            else
                sext = 1;
        } else if (!pv_node && value >= beta) {
            return value;   /* multi-cut */
        } else if (hit.score >= beta) {
            sext = -3 + pv_node;
        } else if (cut_node) {
            sext = -2;
        }
    }

    int original_alpha = alpha, best_score = -INFINITY_SCORE, moves_made = 0, alpha_raises = 0;
    Move best_move = NO_MOVE;
    Move quiets[MAX_MOVES], tacticals[MAX_MOVES];
    int n_quiets = 0, n_tacticals = 0;
    int lmp_threshold = lmp_table[improving][depth < 11 ? depth : 11];
    Move killer = (ss->killer != NO_MOVE && !move_is_noisy(b, ss->killer)) ? ss->killer : NO_MOVE;
    int see_table[2] = {SEE_NOISY_MARGIN * depth * depth, SEE_QUIET_MARGIN * depth};

    Picker p;
    picker_init(&p, b, tt_move, killer, MAIN_SEE_BOUND, false);
    int root_index = 0;
    if (root && excluded == NO_MOVE)
        for (int i = 0; i < t->root_move_count; i++)
            if (root_move_allowed(t, t->root_moves[i])) t->root_scores[i] = -INFINITY_SCORE;
    Move m;
    while ((m = root ? (root_index < t->root_move_count ? t->root_moves[root_index++] : NO_MOVE)
                     : picker_next(&p, t, ss)) != NO_MOVE) {
        if (m == excluded) continue;
        if (!move_is_legal(b, m)) continue;
        if (root && !root_move_allowed(t, m)) continue;
        bool quiet = !move_is_noisy(b, m);
        int from = move_from(m), piece = b->piece_on[from];
        int stat = quiet ? quiet_stat(t, ss, m, piece) / 32 : tactical_stat(t, ss, m, piece) / 32;

        int lmr = lmr_table[depth < 63 ? depth : 63][moves_made + 1 < 63 ? moves_made + 1 : 63];
        lmr += LMR_OFFSET;
        lmr -= LMR_CHAIN * clampi(ply - ss->critical_ply, 0, 8);
        lmr += !pv_node * LMR_NON_PV;
        lmr -= ss->ttpv * LMR_TTPV;
        lmr += (ss->ttpv && hit.score != SCORE_NONE && hit.score <= alpha) * LMR_TTPV_FAIL_LOW;
        lmr += cut_node * LMR_CUT;
        lmr -= stat * 1024 / HIST_LMR_DIV;
        lmr -= (m == killer) * LMR_KILLER;
        lmr += !improving * LMR_NON_IMPROVING;
        lmr += tt_capture * LMR_TT_CAPTURE;
        lmr -= abs(corr) * LMR_CORR / 16384;
        lmr += alpha_raises * LMR_ALPHA_RAISE;
        lmr += ((ss + 1)->cutoffs > 2) * LMR_CUTOFFS;
        if (!root && beta >= TB_WIN_BOUND) lmr += 1024;
        if (quiet && moves_made > 0 && eval != SCORE_NONE && !is_decisive(eval) && !is_decisive(alpha))
            lmr += 3 * clampi(alpha - eval, -64, 96);
        int lmr_depth = depth - (lmr + LMR_TTPV_DEPTH * ss->ttpv + LMR_DEPTH_OFFSET) / 1024;
        if (lmr_depth < 0) lmr_depth = 0;

        if (!root && !pv_node && !in_check && best_score > -TB_WIN_BOUND) {
            if (lmr_depth < 9 && moves_made >= lmp_threshold) p.skip_quiets = true;
            if (quiet && m != killer && lmr_depth < 7 && stat < HIST_PRUNE_MARGIN * (depth - 1)) {
                p.skip_quiets = true;
                continue;
            }
            if (quiet && lmr_depth < 6 && static_eval + lmr_depth * FUT_MUL + FUT_BASE + stat / 128 <= alpha &&
                !move_gives_check(b, m))
                p.skip_quiets = true;
        }
        if (!root && !in_check && best_score > -TB_WIN_BOUND && p.stage > ST_GOOD_NOISY &&
            !see_ge(b, m, see_table[quiet] - stat * SEE_HIST_MUL / 1024))
            continue;

        if (quiet) { if (n_quiets < MAX_MOVES) quiets[n_quiets++] = m; }
        else if (n_tacticals < MAX_MOVES) tacticals[n_tacticals++] = m;

        uint64_t nodes_before = t->local_nodes;
        moves_made++;
        int ext = m == tt_move ? sext : 0;
        if (ext >= 2) ss->dext++;
        bool pv_floor = pv_node && ((root && t->root_depth >= 2) ||
            (m == tt_move && hit.depth > 0 &&
             (hit.depth > 1 || (hit.score != SCORE_NONE && is_decisive(hit.score)))));

        do_move(t, ss, m, !quiet);
        (ss + 1)->ply = ply + 1;
        int score;
        if (moves_made == 1) {
            ss->reduction = 0;
            int child_depth = depth + ext - 1;
            if (pv_floor && child_depth < 1) child_depth = 1;
            score = -negamax(t, ss + 1, -beta, -alpha, child_depth, !pv_node && !cut_node, pv_node);
        } else {
            int r;
            if (depth > 2 && moves_made > 1 + root) {
                r = lmr - (b->checkers != 0) * LMR_CHECK;
                ss->reduction = r;
                r /= 1024;
            } else {
                ss->reduction = 1024;
                r = 1;
            }
            int new_depth = depth + ext;
            int reduced = clampi(new_depth - r, 0, new_depth + 1);
            (ss + 1)->critical_ply = ply + 1;
            score = -negamax(t, ss + 1, -alpha - 1, -alpha, reduced, true, false);
            (ss + 1)->critical_ply = ss->critical_ply;
            ss->reduction = 1024;
            if (score > alpha && r > 1) {
                bool deeper = score > best_score + DEEPER_BASE + DEEPER_MUL * r;
                bool shallower = score < best_score + new_depth;
                new_depth += deeper - shallower;
                ss->reduction = 1024 * (1 + shallower - deeper);
                if (new_depth - 1 > reduced && score < TB_WIN_BOUND)
                    score = -negamax(t, ss + 1, -alpha - 1, -alpha, new_depth - 1, !cut_node, false);
                ss->reduction = 1024;
                if (quiet && (score <= alpha || score >= beta))
                    update_cont(ss, piece, move_to(m), new_depth, score > alpha);
            } else if (score > alpha && score < best_score + SHALLOWER_MARGIN) {
                new_depth--;
            }
            if (pv_node && score > alpha && score < beta) {
                int child_depth = new_depth - 1;
                if (pv_floor && child_depth < 1) child_depth = 1;
                score = -negamax(t, ss + 1, -beta, -alpha, child_depth, false, true);
            }
        }
        undo_move(t, m);
        if (ext >= 2) ss->dext--;

        if (root && t->id == 0 && excluded == NO_MOVE)
            t->root_nodes[from][move_to(m)] += t->local_nodes - nodes_before;
        if (stopped()) return 0;

        if (root && excluded == NO_MOVE && (moves_made == 1 || score > alpha))
            t->root_scores[root_index - 1] = score;

        if (score > best_score) {
            best_score = score;
            if (score > alpha) {
                best_move = m;
                alpha = score;
                alpha_raises++;
                if (pv_node) update_pv(t, ply, m);
            }
            if (alpha >= beta) { if (ss->cutoffs < 255) ss->cutoffs++; break; }
        }
    }

    if (moves_made == 0) {
        if (excluded != NO_MOVE) return SCORE_NONE;
        return in_check ? mated_in(ply) : 0;
    }

    if (best_score >= beta && !is_decisive(best_score) && !is_decisive(alpha) && !is_decisive(beta))
        best_score = (best_score * depth + beta) / (depth + 1);
    best_score = clampi(best_score, syzygy_min, syzygy_max);

    int bound = best_score >= beta ? BOUND_LOWER : best_score > original_alpha ? BOUND_EXACT : BOUND_UPPER;

    if (best_move != NO_MOVE) {
        if (!move_is_noisy(b, best_move)) {
            ss->killer = best_move;
            int bonus_depth = depth + (!in_check && static_eval <= best_score) + (!root && (ss - 1)->move == NO_MOVE);
            int failed = 0;
            for (int i = 0; i < n_quiets; i++) {
                bool good = quiets[i] == best_move;
                /* Later alternatives carried less expectation of success. */
                int scale = good ? 1024 : quiet_malus_scale[failed++];
                update_quiet_scaled(t, ss, quiets[i], bonus_depth, good, scale);
            }
        }
        update_tactical(t, ss, tacticals, n_tacticals, best_move, depth);
    }

    if (!root && bound == BOUND_UPPER && (n_quiets > 0 || depth > 3))
        update_inbound(t, ss, hist_bonus(&H_MAIN, depth));

    /* A failed reply to a PV move remains relevant to later iterations. */
    if (!root && bound == BOUND_UPPER && moves_made > 2)
        ss->ttpv |= (ss - 1)->ttpv;

    if (excluded == NO_MOVE && !(root && t->root_skip_count > 0)) {
        if (raw != SCORE_NONE && !in_check && !is_decisive(best_score) &&
            !(best_move != NO_MOVE && move_is_noisy(b, best_move) && see_ge(b, best_move, 0))) {
            int fresh = adjust_eval(t, raw, correction(t, ss));
            if (!(bound == BOUND_LOWER && best_score <= fresh) &&
                !(bound == BOUND_UPPER && best_score >= fresh))
                update_correction(t, ss, depth, complexity, best_score - fresh);
        }
        tt_store(b->hash, ply, best_move, best_score, raw, bound, depth, ss->ttpv);
    }
    if (root && excluded == NO_MOVE) sort_root_moves(t);
    return best_score;
}

/* ------------------------------------------------------------------ */
/* Iterative deepening. */

static void print_score(char *buf, size_t n, int score) {
    if (score >= MATE_BOUND) snprintf(buf, n, "mate %d", (MATE_SCORE - score + 1) / 2);
    else if (score <= -MATE_BOUND) snprintf(buf, n, "mate -%d", (MATE_SCORE + score) / 2);
    else snprintf(buf, n, "cp %d", score);
}

static void report(ThreadData *t, int depth, int score, int bound, const Move *pv, int pv_len,
                   int multipv) {
    if (!search_verbose) return;
    int64_t ms = elapsed_ms();
    uint64_t nodes = total_nodes();
    char sc[32], mp[24] = "";
    print_score(sc, sizeof sc, score);
    if (multipv > 0) snprintf(mp, sizeof mp, " multipv %d", multipv);
    printf("info depth %d seldepth %d%s score %s%s nodes %llu nps %llu hashfull %d tbhits %llu time %lld pv",
           depth, t->seldepth, mp, sc,
           bound == BOUND_LOWER ? " lowerbound" : bound == BOUND_UPPER ? " upperbound" : "",
           (unsigned long long)nodes, (unsigned long long)(ms > 0 ? nodes * 1000 / (uint64_t)ms : nodes),
           tt_hashfull(), (unsigned long long)total_tbhits(), (long long)ms);
    Board pvb = t->board;
    for (int i = 0; i < pv_len; i++) {
        if (!move_is_pseudo_legal(&pvb, pv[i]) || !move_is_legal(&pvb, pv[i])) break;
        printf(" %s", move_to_uci(&pvb, pv[i]));
        make_move(&pvb, pv[i]);
        pvb.ply = 0;
    }
    printf("\n");
    fflush(stdout);
}

static void iterative_deepening(ThreadData *t) {
    Board *b = &t->board;
    int max_depth = limits.depth > 0 ? (limits.depth < MAX_PLY - 1 ? limits.depth : MAX_PLY - 1) : MAX_PLY - 1;
    int average = SCORE_NONE;
    Stack *ss = &t->stack[STACK_OFFSET];
    int mate_hits = 0;
    int n_lines = 1;
    if (t->id == 0 && multi_pv > 1) {
        n_lines = multi_pv < t->root_move_count ? multi_pv : t->root_move_count;
        if (n_lines < 1) n_lines = 1;
    }

    for (int depth = 1; depth <= max_depth; depth++) {
        t->root_depth = depth;
        t->seldepth = 0;
        t->root_skip_count = 0;
        t->optimism[0] = t->optimism[1] = 0;
        int alpha = -INFINITY_SCORE, beta = INFINITY_SCORE, delta = ASP_DELTA, fail_high = 0;
        if (depth > 1 && average != SCORE_NONE) {
            t->optimism[b->side] = 128 * average / (abs(average) + OPTIMISM_OFFSET);
            t->optimism[b->side ^ 1] = -t->optimism[b->side];
            delta += average * average / ASP_DIVISOR;
            alpha = clampi(average - delta, -INFINITY_SCORE, INFINITY_SCORE);
            beta = clampi(average + delta, -INFINITY_SCORE, INFINITY_SCORE);
        }
        int score;
        if (n_lines == 1) {
            for (;;) {
                int draft = depth - fail_high;
                if (draft < (depth + 1) / 2) draft = (depth + 1) / 2;
                if (draft < 1) draft = 1;
                score = negamax(t, ss, alpha, beta, draft, false, true);
                if (stopped()) break;
                if (score <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = clampi(score - delta, -INFINITY_SCORE, INFINITY_SCORE);
                    fail_high = 0;
                    if (t->id == 0) {
                        if (time_managed && tm_failed_low < 2) { tm_failed_low++; tm_rescale(-1); }
                        if (elapsed_ms() > 2000) report(t, depth, score, BOUND_UPPER, t->best_pv, t->best_pv_len, 0);
                    }
                } else if (score >= beta) {
                    beta = clampi(score + delta, -INFINITY_SCORE, INFINITY_SCORE);
                    if (!is_decisive(score)) fail_high++;
                    if (t->pv_len[0] > 0) {
                        memcpy(t->best_pv, t->pv[0], (size_t)t->pv_len[0] * sizeof(Move));
                        t->best_pv_len = t->pv_len[0];
                    }
                    if (t->id == 0 && elapsed_ms() > 2000) report(t, depth, score, BOUND_LOWER, t->best_pv, t->best_pv_len, 0);
                } else {
                    if (t->pv_len[0] > 0) {
                        memcpy(t->best_pv, t->pv[0], (size_t)t->pv_len[0] * sizeof(Move));
                        t->best_pv_len = t->pv_len[0];
                    }
                    break;
                }
                delta += delta * (ASP_GROWTH + 19 * fail_high) / 128;
            }
            if (stopped()) break;

            t->completed = depth;
            t->score = score;
            average = average == SCORE_NONE ? score : (2 * score + average) / 3;

            if (t->id != 0) continue;
            report(t, depth, score, BOUND_EXACT, t->best_pv, t->best_pv_len, 0);
        } else {
            /* Analysis mode: one full-window search per line, excluding the
             * moves already found for this depth. The lines are sorted by
             * score before being reported, so multipv 1 is always the best. */
            Move pvs[MAX_MULTIPV][MAX_PLY + 2];
            int lens[MAX_MULTIPV], values[MAX_MULTIPV], order[MAX_MULTIPV];
            int searched = 0;
            score = SCORE_NONE;
            for (int line = 0; line < n_lines; line++) {
                int value = negamax(t, ss, -INFINITY_SCORE, INFINITY_SCORE, depth, false, true);
                if (stopped() || t->pv_len[0] == 0) break;
                int len = t->pv_len[0];
                memcpy(pvs[searched], t->pv[0], (size_t)len * sizeof(Move));
                lens[searched] = len;
                values[searched] = value;
                order[searched] = searched;
                searched++;
                t->root_skip[t->root_skip_count++] = t->pv[0][0];
            }
            t->root_skip_count = 0;
            if (searched == 0) break;

            for (int i = 1; i < searched; i++) {
                int idx = order[i], j = i;
                while (j > 0 && values[idx] > values[order[j - 1]]) {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = idx;
            }
            int best_line = order[0];
            memcpy(t->best_pv, pvs[best_line], (size_t)lens[best_line] * sizeof(Move));
            t->best_pv_len = lens[best_line];
            t->score = score = values[best_line];

            /* Keep the completed lines available if the search is stopped. */
            t->completed = depth;
            average = average == SCORE_NONE ? score : (2 * score + average) / 3;
            for (int i = 0; i < searched; i++)
                report(t, depth, values[order[i]], BOUND_EXACT, pvs[order[i]],
                       lens[order[i]], i + 1);
            if (stopped()) break;
        }
        if (t->id != 0) continue;

        Move best = t->best_pv_len ? t->best_pv[0] : NO_MOVE;
        /* A best move that beats every alternative by a wide margin needs less time. */
        if (time_managed && tm_forced == 1.0 && depth >= 8 && best != NO_MOVE && !is_decisive(score)) {
            int margin = depth >= 12 ? 170 : 400;
            int r_beta = clampi(score - margin, -TB_WIN_BOUND + 1, TB_WIN_BOUND - 1);
            int r_depth = ((depth - 1) / 2 < 12 ? (depth - 1) / 2 : 12) - 1;
            int saved_seldepth = t->seldepth;
            ss->excluded = best;
            int v = negamax(t, ss, r_beta - 1, r_beta, r_depth > 1 ? r_depth : 1, false, false);
            ss->excluded = NO_MOVE;
            t->seldepth = saved_seldepth;
            if (stopped()) break;
            if (v < r_beta) tm_forced = depth >= 12 ? 0.627 : 0.386;
        }
        if (time_managed && depth > 4) {
            tm_stability = best == tm_prev_best ? tm_stability + 1 : 0;
            double frac = -1;
            if (depth > 8 && best != NO_MOVE) {
                uint64_t n = t->local_nodes;
                frac = n ? (double)t->root_nodes[move_from(best)][move_to(best)] / (double)n : -1;
            }
            tm_rescale(frac);
        }
        tm_prev_best = best;

        if (limits.mate > 0 && score >= MATE_BOUND && (MATE_SCORE - score + 1) / 2 <= limits.mate) break;
        if (time_managed && depth > 10 && abs(score) >= MATE_BOUND) {
            if (++mate_hits >= 3) break;
        } else mate_hits = 0;
        if (!atomic_load(&pondering) && elapsed_ms() >= opt_time) break;
    }
}

static void *thread_main(void *arg) {
    ThreadData *t = arg;
    nnue_prepare_search(&t->board);   /* network state is thread-local */
    iterative_deepening(t);
    atomic_store_explicit(&t->nodes, t->local_nodes, memory_order_relaxed);
    return NULL;
}

/* Thread voting: weight each thread's move by depth and relative score. */
static ThreadData *select_best_thread(void) {
    ThreadData *best = threads[0];
    if (thread_count == 1) return best;
    int min_score = INFINITY_SCORE;
    for (int i = 0; i < thread_count; i++)
        if (threads[i]->completed > 0 && threads[i]->score < min_score) min_score = threads[i]->score;
    int64_t votes[thread_count];
    int vote_index[thread_count];
    memset(votes, 0, sizeof votes);
    for (int i = 0; i < thread_count; i++) {
        ThreadData *t = threads[i];
        vote_index[i] = i;
        if (!t->completed || !t->best_pv_len) continue;
        for (int j = 0; j < i; j++)
            if (threads[j]->completed && threads[j]->best_pv_len && threads[j]->best_pv[0] == t->best_pv[0]) {
                vote_index[i] = vote_index[j];
                break;
            }
        votes[vote_index[i]] += (int64_t)(t->score - min_score + 10) * t->completed;
    }
    for (int i = 1; i < thread_count; i++) {
        ThreadData *t = threads[i];
        if (!t->completed || !t->best_pv_len) continue;
        if (!best->best_pv_len) { best = t; continue; }
        if (best->score >= TB_WIN_BOUND || t->score >= TB_WIN_BOUND) {
            if (t->score > best->score) best = t;
            continue;
        }
        if (best->score <= -TB_WIN_BOUND || t->score <= -TB_WIN_BOUND) {
            if (t->score > best->score) best = t;
            continue;
        }
        int64_t bv = votes[vote_index[best->id]], tv = votes[vote_index[t->id]];
        if (tv > bv || (tv == bv && (int64_t)(t->score - min_score + 10) * t->completed >
                                    (int64_t)(best->score - min_score + 10) * best->completed))
            best = t;
    }
    return best;
}

static int legal_moves(Board *b, Move *out);

static void reset_thread(ThreadData *t, const Board *root, const uint64_t *history, int history_len) {
    t->board = *root;
    t->board.ply = 0;
    t->local_nodes = 0;
    atomic_store(&t->nodes, 0);
    t->tbhits = 0;
    t->seldepth = t->root_depth = t->completed = 0;
    t->score = -INFINITY_SCORE;
    t->best_pv_len = 0;
    t->nmp_banned[0] = t->nmp_banned[1] = false;
    memset(t->root_nodes, 0, sizeof t->root_nodes);
    memset(t->stack, 0, sizeof t->stack);
    memset(t->pv_len, 0, sizeof t->pv_len);
    /* Root distance changes between searches; retain only a weak prior. */
    for (int p = 0; p < LOW_PLY; p++)
        for (int from = 0; from < 64; from++)
            for (int to = 0; to < 64; to++) t->low_ply[p][from][to] /= 2;
    for (int i = 0; i < MAX_PLY + STACK_OFFSET + 4; i++) {
        t->stack[i].piece = -1;
        t->stack[i].static_eval = t->stack[i].eval = SCORE_NONE;
        t->stack[i].ply = i - STACK_OFFSET;
        t->stack[i].plies_from_null = root->half_move_clock + MAX_PLY;
    }
    int n = history_len > KEY_HISTORY - 1 ? KEY_HISTORY - 1 : history_len;
    if (n > 0) memcpy(t->keys, history + (history_len - n), (size_t)n * sizeof(uint64_t));
    t->key_root = n;
    t->keys[n] = root->hash;

    Move legal[MAX_MOVES];
    int n_legal = legal_moves(&t->board, legal);
    t->root_move_count = 0;
    for (int i = 0; i < n_legal; i++)
        if (searchmoves_allows(&limits, legal[i]))
            t->root_moves[t->root_move_count++] = legal[i];
    if (t->root_move_count == 0)   /* no usable searchmoves: search all legal moves */
        for (int i = 0; i < n_legal; i++)
            t->root_moves[t->root_move_count++] = legal[i];
    t->root_skip_count = 0;
    for (int i = 0; i < t->root_move_count; i++) t->root_scores[i] = -INFINITY_SCORE;
}

static int legal_moves(Board *b, Move *out) {
    MoveList ml;
    generate_moves(b, &ml);
    int n = 0;
    for (int i = 0; i < ml.count; i++)
        if (move_is_legal(b, ml.moves[i])) out[n++] = ml.moves[i];
    return n;
}

void search_run(const Board *root, const uint64_t *history, int history_len,
                const SearchLimits *lim, SearchResult *result) {
    clock_gettime(CLOCK_MONOTONIC, &start_ts);
    limits = *lim;
    atomic_store(&pondering, lim->ponder);
    memset(result, 0, sizeof *result);
    if (!threads) search_set_threads(1);

    Board rb = *root;
    rb.ply = 0;
    Move legal[MAX_MOVES];
    int n_legal = legal_moves(&rb, legal);
    setup_time(&rb);
    tt_new_search();

    if (n_legal == 0) {
        if (search_verbose) {
            printf("info depth 0 score %s\nbestmove 0000\n", rb.checkers ? "mate 0" : "cp 0");
            fflush(stdout);
        }
        atomic_store(&stop_flag, false);
        return;
    }

    /* Tablebase root: play the DTZ-optimal move under a real clock. */
    if (time_managed && !lim->ponder && syzygy_available() && multi_pv == 1) {
        Move tb = syzygy_probe_root(&rb);
        if (tb != NO_MOVE && searchmoves_allows(lim, tb)) {
            result->best = tb;
            if (search_verbose) {
                printf("info depth 1 string syzygy root move\nbestmove %s\n", move_to_uci(&rb, tb));
                fflush(stdout);
            }
            atomic_store(&stop_flag, false);
            return;
        }
    }
    if (n_legal == 1 && time_managed) { opt_time = 0; base_opt = 0; }

    for (int i = 0; i < thread_count; i++) reset_thread(threads[i], &rb, history, history_len);

    pthread_t handles[thread_count > 1 ? thread_count : 1];
    int launched = 1;
    for (int i = 1; i < thread_count; i++) {
        if (pthread_create(&handles[i], NULL, thread_main, threads[i])) break;
        launched++;
    }
    thread_main(threads[0]);

    /* UCI: never answer before "stop"/"ponderhit" in infinite or ponder mode. */
    pthread_mutex_lock(&wake_mutex);
    while (!stopped() && (atomic_load(&pondering) || limits.infinite))
        pthread_cond_wait(&wake_cond, &wake_mutex);
    pthread_mutex_unlock(&wake_mutex);
    atomic_store(&stop_flag, true);
    for (int i = 1; i < launched; i++) pthread_join(handles[i], NULL);

    /* Stopped before the first iteration finished: still answer with a searched move. */
    if (!threads[0]->best_pv_len) {
        ThreadData *t = threads[0];
        atomic_store(&stop_flag, false);
        negamax(t, &t->stack[STACK_OFFSET], -INFINITY_SCORE, INFINITY_SCORE, 1, false, true);
        if (t->pv_len[0] > 0) {
            t->best_pv[0] = t->pv[0][0];
            t->best_pv_len = 1;
        }
        atomic_store(&stop_flag, true);
    }

    ThreadData *best = multi_pv > 1 ? threads[0] : select_best_thread();
    if (best != threads[0] && best->best_pv_len)
        report(best, best->completed, best->score, BOUND_EXACT, best->best_pv, best->best_pv_len, 0);

    Move bm = best->best_pv_len ? validated(&rb, best->best_pv[0]) : NO_MOVE;
    if (bm == NO_MOVE && threads[0]->root_move_count > 0) bm = threads[0]->root_moves[0];
    if (bm == NO_MOVE) bm = legal[0];
    Move pm = NO_MOVE;
    {
        Board after = rb;
        make_move(&after, bm);
        after.ply = 0;
        if (best->best_pv_len > 1 && bm == best->best_pv[0]) pm = validated(&after, best->best_pv[1]);
        if (pm == NO_MOVE) pm = validated(&after, tt_probe_move(after.hash));
        result->best = bm;
        result->ponder = pm;
        result->score = best->score;
        result->depth = best->completed;
        result->nodes = total_nodes();
        result->time_ms = (int)elapsed_ms();
        if (search_verbose) {
            printf("bestmove %s", move_to_uci(&rb, bm));
            if (pm != NO_MOVE) printf(" ponder %s", move_to_uci(&after, pm));
            printf("\n");
            fflush(stdout);
        }
    }
    atomic_store(&stop_flag, false);
}

void search_stop(void) {
    pthread_mutex_lock(&wake_mutex);
    atomic_store(&pondering, false);
    atomic_store(&stop_flag, true);
    pthread_cond_broadcast(&wake_cond);
    pthread_mutex_unlock(&wake_mutex);
}

void search_ponderhit(void) {
    pthread_mutex_lock(&wake_mutex);
    atomic_store(&pondering, false);
    pthread_cond_broadcast(&wake_cond);
    pthread_mutex_unlock(&wake_mutex);
}

/* ------------------------------------------------------------------ */
/* Setup. */

static void clear_thread(ThreadData *t) {
    memset(t->from_to, 0, sizeof t->from_to);
    memset(t->piece_to, 0, sizeof t->piece_to);
    memset(t->tactical, 0, sizeof t->tactical);
    memset(t->cont, 0, sizeof t->cont);
    memset(t->low_ply, 0, sizeof t->low_ply);
    memset(t->pawn_hist, 0, sizeof t->pawn_hist);
    memset(t->corr_pawn, 0, sizeof t->corr_pawn);
    memset(t->corr_nonpawn, 0, sizeof t->corr_nonpawn);
    memset(t->corr_minor, 0, sizeof t->corr_minor);
    memset(t->corr_cont, 0, sizeof t->corr_cont);
}

void search_clear(void) {
    for (int i = 0; i < thread_count; i++) clear_thread(threads[i]);
    eval_clear_pawn_hash();
}

void search_set_threads(int n) {
    if (n < 1) n = 1;
    for (int i = 0; i < thread_count; i++) rv_aligned_free(threads[i]);
    free(threads);
    threads = calloc((size_t)n, sizeof *threads);
    thread_count = 0;
    if (!threads) { fprintf(stderr, "thread allocation failed\n"); exit(1); }
    for (int i = 0; i < n; i++) {
#ifdef __linux__
        const size_t hp_align = 2u * 1024u * 1024u;
        size_t alloc_sz = (sizeof(ThreadData) + hp_align - 1) & ~(hp_align - 1);
        ThreadData *t = rv_aligned_alloc(hp_align, alloc_sz);
#else
        ThreadData *t = rv_aligned_alloc(64, sizeof(ThreadData));
#endif
        if (!t) {
            if (i == 0) { fprintf(stderr, "thread allocation failed\n"); exit(1); }
            fprintf(stderr, "info string only %d threads could be allocated\n", i);
            break;
        }
#ifdef __linux__
        madvise(t, alloc_sz, MADV_HUGEPAGE);
#endif
        memset(t, 0, sizeof *t);
#ifdef __linux__
        madvise(t, alloc_sz, MADV_COLLAPSE);
#endif
        t->id = i;
        threads[i] = t;
        thread_count++;
    }
}

int search_get_threads(void) { return thread_count; }

void search_set_multipv(int n) {
    multi_pv = n < 1 ? 1 : n > MAX_MULTIPV ? MAX_MULTIPV : n;
}

int search_get_multipv(void) { return multi_pv; }

void search_init(void) {
    for (int i = 0; i < MAX_MOVES; i++) {
        int denominator = 1024 + 45 * i;
        quiet_malus_scale[i] = 1024 * 1024 / (denominator * denominator / 1024);
    }
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++)
            lmr_table[d][m] = (d && m) ? (int)((0.99 + log((double)d) * log((double)m) / 2.60) * 1024.0) : 0;
    for (int d = 0; d < 12; d++) {
        lmp_table[0][d] = (int)(2.5 + 2.0 * d * d / 4.5);
        lmp_table[1][d] = (int)(4.0 + 4.0 * d * d / 4.5);
    }
    uint64_t s = 0x2545F4914F6CDD1DULL;
    for (int p = 0; p < 13; p++)
        for (int sq = 0; sq < 64; sq++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            cont_keys[p][sq] = s;
        }
#if defined(__x86_64__) || defined(__i386__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2"))
        picker_best_index = picker_best_index_avx512;
    else if (__builtin_cpu_supports("avx2"))
        picker_best_index = picker_best_index_avx2;
#endif
}
