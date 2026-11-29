/* search.c — Ravager's search.
 *
 * Iterative deepening with aspiration windows over a principal variation
 * search. Each thread owns its board, network state and move-ordering tables;
 * the transposition table and correction histories are shared locklessly
 * across threads.
 *
 * Move ordering: staged picker (TT move, dynamic-SEE captures, killer,
 * quiets, losing captures) scored by threat-aware butterfly/piece-to history,
 * 1/2/3/4/6-ply continuation history, pawn-structure history, capture history,
 * tactical offense maps and null-move threat escape.
 *
 * Static evaluation: network output scaled by remaining material, damped by
 * the fifty-move counter and corrected by queen-split pawn, non-pawn,
 * minor-piece and 2/4/6-ply asymmetric continuation correction histories.
 *
 * Selectivity: razoring, reverse futility pruning, null-move pruning with
 * min-ply verification and threat detection, ProbCut & TT ProbCut, IIR,
 * hindsight depth adjustment, LMP, history/futility/capture-futility/SEE
 * pruning, singular/double/triple and negative extensions with shuffle guard
 * and multi-cut, and history/node-type aware LMR with deeper/shallower
 * re-searches. */

#define _POSIX_C_SOURCE 200809L

#include "bitboard.h"
#include "tt.h"
#include "search.h"
#include "nnue.h"
#include "tb_syzygy.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

bool is_insufficient_material(const Board *b);  /* evaluate.c */
void eval_clear_pawn_hash(void);                /* evaluate.c */

int  search_verbose = 1;
int  move_overhead_ms = 20;
bool uci_ponder = false;

static int multi_pv = 1;

/* ------------------------------------------------------------------ */
/* Parameters (search-scale units: the network's centipawn-like scale). */

enum {
    ASP_DELTA = 12, ASP_DIVISOR = 30155, ASP_GROWTH = 43,
    RFP_MARGIN = 65, RFP_IMPROVING = 76,
    NMP_IMPROVING = 132, NMP_DEPTH_MUL = -8, NMP_EVAL_DIV = 174,
    SEE_QUIET_MARGIN = -28, SEE_NOISY_MARGIN = -175, SEE_HIST_MUL = 25,
    FUT_BASE = 86, FUT_MUL = 70,
    RAZOR_BASE = 123, RAZOR_MUL = 295,
    DEXT_MARGIN = 13, TEXT_MARGIN = 201,
    PROBCUT_MARGIN = 176, PROBCUT_IMPROVING = 78, PROBCUT_EVAL_DIV = 289,
    PROBCUT_SEE_SCALE = 266, PROBCUT_ADA_OFFSET = 50, PROBCUT_ADA_DIV = 300,
    TT_PROBCUT_MARGIN = 404,
    HIST_LMR_DIV = 18500, QS_SEE_BOUND = -141, MAIN_SEE_BOUND = -93,
    DEEPER_BASE = 32, DEEPER_MUL = 8, SHALLOWER_MARGIN = 12,
    HIST_PRUNE_MARGIN = -3400, QS_FUTILITY = 350,
    LMR_KILLER = 775, LMR_NON_PV = 987, LMR_TTPV = 1150, LMR_TTPV_FAIL_LOW = 1136,
    LMR_CUT = 1601, LMR_NON_IMPROVING = 613, LMR_TT_CAPTURE = 999, LMR_CHECK = 1361,
    LMR_CORR = 448, LMR_ALPHA_RAISE = 384, LMR_OFFSET = 226, LMR_TTPV_DEPTH = 1900,
    LMR_DEPTH_OFFSET = -400, LMR_CUTOFFS = 900,
    MAIN_STAT = 26, CONT1_STAT = 37, CONT2_STAT = 33, CONT3_STAT = 10,
    CONT4_STAT = 13, CONT6_STAT = 10, PAWN_STAT = 12, TACT_STAT = 43,
    CORR_PAWN_W = 1890, CORR_MINOR_W = 1292, CORR_NONPAWN_W = 1887,
    CORR_CONT_W = 1942, CORR_CONT6_W = 1400,
    POLICY_SCALE = 227, POLICY_OFFSET = -16, POLICY_MAX = 94,
    HINDSIGHT_EXT = 1419, HINDSIGHT_RED = 2494, HINDSIGHT_RED_EVAL = 128,
    OPTIMISM_OFFSET = 196, OPTIMISM_MAT_BASE = 1869, MATERIAL_SCALE_BASE = 856,
    QUIET_CHECK_SEE = 175,
};

typedef struct { int bonus_mul, bonus_off, bonus_max, malus_mul, malus_off, malus_max; } HistConf;
static const HistConf H_MAIN  = {357, 226, 2241, 111, 561, 915};
static const HistConf H_CONT1 = {287, 150, 3729, 270, 267, 1178};
static const HistConf H_CONT2 = {177, 178, 1596, 280, 130, 943};
static const HistConf H_CONT3 = {177, 178, 1596, 250, 100, 943};
static const HistConf H_CONT4 = {177, 185, 1630, 201, -32, 945};
static const HistConf H_CONT6 = {177, 178, 1596, 250, 100, 943};
static const HistConf H_PAWN  = {169, 162, 2208, 251, 188, 1281};
static const HistConf H_TACT  = {104, 328, 1248, 29, 394, 1122};

#define MAX_HISTORY     16383
#define CORR_SIZE       16384
#define CORR_MAX        1024
#define PAWN_HIST_SIZE  1024
#define KEY_HISTORY     1024
#define WINNING_BONUS   10000000
#define MIN_WINNING     (WINNING_BONUS - MAX_HISTORY * 4)
#define STACK_OFFSET    8
#define LOW_PLY         4

/* ------------------------------------------------------------------ */
/* Shared & per-thread state. */

typedef int16_t PieceTo[12][64];

typedef struct {
    _Atomic int16_t pawn[2][CORR_SIZE][2];        /* [has_queen][pawn_key][side] */
    _Atomic int16_t nonpawn[2][CORR_SIZE][2];     /* [piece_colour][nonpawn_key][side] */
    _Atomic int16_t minor[CORR_SIZE][2];
    _Atomic int16_t cont[3][CORR_SIZE][2];        /* [0:back=2, 1:back=4, 2:back=6] */
} SharedCorr;

static SharedCorr shared_corr;

typedef struct {
    Move     move, excluded, killer;
    int      piece;            /* moved piece (colour*6+type), -1 for null */
    int      to;
    int      cap;              /* captured piece type when tactical */
    PieceTo *cont;             /* continuation entry of the move made here */
    int      static_eval, eval;
    int      reduction;        /* 1024ths of a ply */
    int      dext;             /* double extensions on the path */
    int      ply;
    int      plies_from_null;
    int      cutoffs;          /* fail-highs among this ply's siblings so far */
    int      move_count;       /* legal moves searched at this ply */
    int      threat_sq;        /* square threatened by opponent null-move refutation, or -1 */
    bool     ttpv, tactical, tt_hit;
    Bitboard threats, threat_pawn, threat_minor, threat_rook;
} Stack;

typedef struct {
    Board    board;
    int      id;
    _Atomic uint64_t nodes;
    _Atomic uint64_t tbhits;
    int      seldepth, root_depth, completed, score;
    Move     best_pv[MAX_PLY + 1];
    int      best_pv_len;
    Move     pv[MAX_PLY + 2][MAX_PLY + 2];
    int      pv_len[MAX_PLY + 2];
    Stack    stack[MAX_PLY + STACK_OFFSET + 4];
    uint64_t keys[KEY_HISTORY + MAX_PLY + 8];
    int      key_root;
    int      optimism[2];
    int      nmp_min_ply;
    int      best_move_changes;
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
} ThreadData;

static ThreadData **threads = NULL;
static int thread_count = 0;
static int lmr_table[64][64];
static int lmp_table[2][12];
static uint64_t cont_keys[13][64];

/* ------------------------------------------------------------------ */
/* Limits and time management (owned by the main thread). */

static atomic_bool stop_flag = false;
static atomic_bool pondering = false;
static atomic_bool tm_root_failing_low = false;
static pthread_mutex_t wake_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  wake_cond = PTHREAD_COND_INITIALIZER;
static SearchLimits limits;
static struct timespec start_ts;
static bool  time_managed;            /* clock-based ("dynamic") limits */
static double opt_time, hard_time, max_time, base_opt, base_hard;
static int   tm_stability, tm_failed_low;
static double tm_forced;              /* time multiplier once the best move is shown forced */
static double tm_instability;         /* cross-thread root-move change factor */
static int   tm_prev_score = SCORE_NONE;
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
    max_time = clock * 0.65 - move_overhead_ms;
    if (max_time < 1) max_time = 1;
    double hard = clock * 0.48;
    double opt;
    if (limits.movestogo > 0) {
        int mtg = limits.movestogo < 2 ? 2 : limits.movestogo > 24 ? 24 : limits.movestogo;
        double computed = clock / mtg + (limits.movestogo > 1 ? inc * 0.70 : 0.0);
        opt = (computed < max_time ? computed : max_time) * 0.73;
        if (limits.movestogo == 1) opt = max_time * 0.73;
    } else {
        int mv = b->full_move_number > 0 ? b->full_move_number : 1;
        double phase = 0.74 + 0.28 * (1.0 - exp(-0.04 * (double)(mv - 1)));
        double computed = (inc > 0 ? clock / 24.0 + inc * 0.94 : clock / 30.0) - move_overhead_ms;
        if (clock < 1000.0 && inc <= 0.0) computed *= 0.80;
        if (computed < 1) computed = 1;
        opt = (computed < max_time ? computed : max_time) * 0.73 * phase;
    }
    if (limits.movestogo != 1 && limits.time[us] > 0 && limits.time[us ^ 1] > 0) {
        double opp = (double)limits.time[us ^ 1];
        double adv = (clock - opp) / (1.0 + clock + opp);
        if (adv < 0.0) opt *= 1.0 + 0.65 * adv;
    }
    if (uci_ponder && limits.movestogo != 1) opt *= 1.25;
    if (hard > opt * 5) hard = opt * 5;
    if (hard > max_time) hard = max_time;
    if (opt > hard) opt = hard;
    if (opt < 1) opt = 1;
    base_opt = opt_time = opt;
    base_hard = hard_time = hard;
    tm_stability = 0;
    tm_failed_low = 0;
    tm_forced = 1.0;
    tm_instability = 0.0;
    tm_prev_best = NO_MOVE;
    atomic_store_explicit(&tm_root_failing_low, false, memory_order_relaxed);
}

static void tm_rescale(double node_fraction, double falling) {
    static const double stability_scale[5] = {2.50, 1.20, 0.90, 0.80, 0.75};
    double mult = stability_scale[tm_stability < 4 ? tm_stability : 4];
    mult *= 1.0 + 0.34 * tm_failed_low;
    if (node_fraction >= 0) mult *= (1.62 - node_fraction) * 1.40;
    mult *= tm_forced;
    mult *= falling;
    mult *= 1.0 + (tm_instability < 0.45 ? tm_instability : 0.45);
    opt_time = base_opt * mult;
    hard_time = base_hard * mult;
    if (opt_time < 1) opt_time = 1;
    if (opt_time > max_time) opt_time = max_time;
    if (hard_time > max_time) hard_time = max_time;
}

/* Called by the main thread inside the search. */
static inline bool should_stop(ThreadData *t) {
    if (atomic_load_explicit(&stop_flag, memory_order_relaxed)) return true;
    if (t->id != 0) return false;
    uint64_t n = atomic_load_explicit(&t->nodes, memory_order_relaxed);
    if (n & 1023) return false;
    if (limits.nodes && total_nodes() >= limits.nodes) {
        atomic_store(&stop_flag, true);
        return true;
    }
    if (!atomic_load_explicit(&pondering, memory_order_relaxed)) {
        double limit = atomic_load_explicit(&tm_root_failing_low, memory_order_relaxed) ? max_time : hard_time;
        if (elapsed_ms() >= limit) {
            atomic_store(&stop_flag, true);
            return true;
        }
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
    atomic_store_explicit(&t->nodes, atomic_load_explicit(&t->nodes, memory_order_relaxed) + 1,
                          memory_order_relaxed);
}

static inline int draw_score(ThreadData *t) {
    return (int)(atomic_load_explicit(&t->nodes, memory_order_relaxed) & 2) - 1;
}

static inline int captured_type(const Board *b, Move m) {
    if (move_is_ep(m) || b->piece_on[move_to(m)] == EMPTY_SQUARE) return PAWN;
    return b->piece_on[move_to(m)] % 6;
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

/* Squares attacked by the opponent, split by attacker class. */
static void compute_threats(const Board *b, Stack *ss) {
    int them = b->side ^ 1;
    Bitboard occ = b->occ_all, p = b->pieces[them][PAWN], att;
    att = them == WHITE ? (((p & NOT_FILE_A) << 7) | ((p & NOT_FILE_H) << 9))
                        : (((p & NOT_FILE_A) >> 9) | ((p & NOT_FILE_H) >> 7));
    ss->threat_pawn = att;
    for (Bitboard n = b->pieces[them][KNIGHT]; n; n &= n - 1) att |= knight_attack_table[lsb(n)];
    for (Bitboard n = b->pieces[them][BISHOP]; n; n &= n - 1) att |= bishop_attacks(lsb(n), occ);
    ss->threat_minor = att;
    for (Bitboard n = b->pieces[them][ROOK]; n; n &= n - 1) att |= rook_attacks(lsb(n), occ);
    ss->threat_rook = att;
    for (Bitboard n = b->pieces[them][QUEEN]; n; n &= n - 1) att |= queen_attacks(lsb(n), occ);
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
         + cont_value(ss, 3, piece, to) * CONT3_STAT
         + cont_value(ss, 4, piece, to) * CONT4_STAT
         + cont_value(ss, 6, piece, to) * CONT6_STAT
         + t->pawn_hist[pawn_index(&t->board)][piece][to] * PAWN_STAT;
}

static int tactical_stat(const ThreadData *t, const Stack *ss, Move m, int piece) {
    int to = move_to(m);
    return t->tactical[has_bit(ss->threats, to)][captured_type(&t->board, m)][piece][to] * TACT_STAT;
}

static void update_main(ThreadData *t, Bitboard threats, int side, int from, int to, int piece, int delta) {
    int ft = has_bit(threats, from), tt = has_bit(threats, to);
    gravity(&t->piece_to[ft][tt][piece][to], t->piece_to[ft][tt][piece][to], delta, MAX_HISTORY);
    gravity(&t->from_to[side][ft][tt][from][to], t->from_to[side][ft][tt][from][to], delta, MAX_HISTORY);
}

static void update_cont_scaled(Stack *ss, int piece, int to, int scale_1024, int depth, bool good) {
    static const int backs[5] = {1, 2, 3, 4, 6};
    static const int muls[5]  = {CONT1_STAT, CONT2_STAT, CONT3_STAT, CONT4_STAT, CONT6_STAT};
    static const HistConf *confs[5] = {&H_CONT1, &H_CONT2, &H_CONT3, &H_CONT4, &H_CONT6};
    int sum = 0;
    for (int i = 0; i < 5; i++) sum += muls[i] * cont_value(ss, backs[i], piece, to);
    sum /= 32;
    for (int i = 0; i < 5; i++) {
        Stack *p = ss - backs[i];
        if (!p->cont) continue;
        int d = hist_delta(confs[i], depth, good) * scale_1024 / 1024;
        if (d) gravity(&(*p->cont)[piece][to], sum, d, MAX_HISTORY);
    }
}

static void update_cont(Stack *ss, int piece, int to, int depth, bool good) {
    update_cont_scaled(ss, piece, to, 1024, depth, good);
}

static void update_quiet_scaled(ThreadData *t, Stack *ss, Move m, int scale_1024, int depth, bool good) {
    const Board *b = &t->board;
    int from = move_from(m), to = move_to(m), piece = b->piece_on[from];
    int md = hist_delta(&H_MAIN, depth, good) * scale_1024 / 1024;
    update_main(t, ss->threats, b->side, from, to, piece, md);
    if (ss->ply < LOW_PLY) {
        int16_t *lp = &t->low_ply[ss->ply][from][to];
        gravity(lp, *lp, md / 2, MAX_HISTORY);
    }
    update_cont_scaled(ss, piece, to, scale_1024, depth, good);
    int16_t *ph = &t->pawn_hist[pawn_index(b)][piece][to];
    gravity(ph, *ph, hist_delta(&H_PAWN, depth, good) * scale_1024 / 1024, MAX_HISTORY);
}

static void update_quiet_single(ThreadData *t, Stack *ss, Move m, int depth, bool good) {
    update_quiet_scaled(t, ss, m, 1024, depth, good);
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
static void update_inbound(ThreadData *t, Stack *ss, int delta, bool allow_pawn) {
    Stack *prev = ss - 1;
    if (prev->move == NO_MOVE || prev->tactical || prev->piece < 0) return;
    update_main(t, prev->threats, t->board.side ^ 1, move_from(prev->move), prev->to, prev->piece, delta);
    if (allow_pawn && prev->piece % 6 != PAWN) {
        int16_t *ph = &t->pawn_hist[pawn_index(&t->board)][prev->piece][prev->to];
        gravity(ph, *ph, delta * 2 / 3, MAX_HISTORY);
    }
}

/* Shared lockless correction history across threads. */
static inline int corr_sign(uint64_t key) { return 1 - 2 * (int)(key >> 63); }
static inline int corr_load(const _Atomic int16_t *p) {
    return (int)atomic_load_explicit(p, memory_order_relaxed);
}
static inline void corr_update_atomic(_Atomic int16_t *p, int delta) {
    int old = corr_load(p);
    int nv = old + delta - old * abs(delta) / CORR_MAX;
    atomic_store_explicit(p, (int16_t)clampi(nv, -CORR_MAX, CORR_MAX), memory_order_relaxed);
}
static inline uint64_t cont_corr_key(const Stack *ss, int back) {
    const Stack *a = ss - 1, *c = ss - back;
    uint64_t ka = cont_keys[a->piece < 0 ? 12 : a->piece][a->to];
    uint64_t kc = cont_keys[c->piece < 0 ? 12 : c->piece][c->to];
    return ((ka << 19) | (ka >> 45)) ^ kc;
}

static int correction(const ThreadData *t, const Stack *ss) {
    const Board *b = &t->board;
    int us = b->side;
    int hq = (b->pieces[WHITE][QUEEN] | b->pieces[BLACK][QUEEN]) != 0;
    int64_t adj = 0;
    adj += (int64_t)CORR_PAWN_W * corr_sign(b->pawn_key) *
           corr_load(&shared_corr.pawn[hq][b->pawn_key % CORR_SIZE][us]);
    adj += (int64_t)CORR_MINOR_W * corr_sign(b->minor_key) *
           corr_load(&shared_corr.minor[b->minor_key % CORR_SIZE][us]);
    for (int c = 0; c < 2; c++)
        adj += (int64_t)CORR_NONPAWN_W * corr_sign(b->nonpawn_key[c]) *
               corr_load(&shared_corr.nonpawn[c][b->nonpawn_key[c] % CORR_SIZE][us]);
    if (ss->ply > 2) {
        uint64_t k = cont_corr_key(ss, 2);
        adj += (int64_t)CORR_CONT_W * corr_sign(k) * corr_load(&shared_corr.cont[0][k % CORR_SIZE][us]);
    }
    if (ss->ply > 4) {
        uint64_t k = cont_corr_key(ss, 4);
        adj += (int64_t)CORR_CONT_W * corr_sign(k) * corr_load(&shared_corr.cont[1][k % CORR_SIZE][us]);
    }
    if (ss->ply > 6) {
        uint64_t k = cont_corr_key(ss, 6);
        adj += (int64_t)CORR_CONT6_W * corr_sign(k) * corr_load(&shared_corr.cont[2][k % CORR_SIZE][us]);
    }
    return (int)(adj * 12 / 0x40000);
}

static void update_correction(const ThreadData *t, const Stack *ss, int depth, int complexity, int diff) {
    const Board *b = &t->board;
    int us = b->side;
    int hq = (b->pieces[WHITE][QUEEN] | b->pieces[BLACK][QUEEN]) != 0;
    int log_c = complexity > 0 ? 31 - __builtin_clz((unsigned)(complexity + 1)) : 0;
    int factor = 8 + log_c * 8 / 10;
    int bonus = clampi(diff * depth * factor / 64, -CORR_MAX / 4, CORR_MAX / 4);
#define CORR_UPD(slot, key) corr_update_atomic((slot), bonus * corr_sign(key))
    CORR_UPD(&shared_corr.pawn[hq][b->pawn_key % CORR_SIZE][us], b->pawn_key);
    CORR_UPD(&shared_corr.minor[b->minor_key % CORR_SIZE][us], b->minor_key);
    for (int c = 0; c < 2; c++)
        CORR_UPD(&shared_corr.nonpawn[c][b->nonpawn_key[c] % CORR_SIZE][us], b->nonpawn_key[c]);
    if (ss->ply > 2) { uint64_t k = cont_corr_key(ss, 2); CORR_UPD(&shared_corr.cont[0][k % CORR_SIZE][us], k); }
    if (ss->ply > 4) { uint64_t k = cont_corr_key(ss, 4); CORR_UPD(&shared_corr.cont[1][k % CORR_SIZE][us], k); }
    if (ss->ply > 6) { uint64_t k = cont_corr_key(ss, 6); CORR_UPD(&shared_corr.cont[2][k % CORR_SIZE][us], k); }
#undef CORR_UPD
}

/* ------------------------------------------------------------------ */
/* Fast check-giving detection. */

typedef struct {
    Bitboard dc_candidates;
    Bitboard check_sq[6];
    int      ksq;
} CheckInfo;

static inline void compute_check_info(const Board *b, CheckInfo *ci) {
    int us = b->side, them = us ^ 1;
    int eksq = lsb(b->pieces[them][KING]);
    Bitboard occ = b->occ_all;
    ci->ksq = eksq;
    ci->check_sq[PAWN]   = pawn_attack_table[them][eksq];
    ci->check_sq[KNIGHT] = knight_attack_table[eksq];
    ci->check_sq[BISHOP] = bishop_attacks(eksq, occ);
    ci->check_sq[ROOK]   = rook_attacks(eksq, occ);
    ci->check_sq[QUEEN]  = ci->check_sq[BISHOP] | ci->check_sq[ROOK];
    ci->check_sq[KING]   = 0;

    Bitboard dc = 0;
    Bitboard snipers = (rook_attacks(eksq, 0) & (b->pieces[us][ROOK] | b->pieces[us][QUEEN])) |
                       (bishop_attacks(eksq, 0) & (b->pieces[us][BISHOP] | b->pieces[us][QUEEN]));
    while (snipers) {
        int s = lsb_pop(&snipers);
        Bitboard between = between_table[eksq][s] & occ;
        if (between && (between & (between - 1)) == 0) dc |= between;
    }
    ci->dc_candidates = dc & b->occupancy[us];
}

static inline bool fast_gives_check(const Board *b, const CheckInfo *ci, Move m) {
    if (move_flags(m) != FLAG_NORMAL) return move_gives_check(b, m);
    int from = move_from(m), to = move_to(m), pt = b->piece_on[from] % 6;
    if (has_bit(ci->check_sq[pt], to)) return true;
    return has_bit(ci->dc_candidates, from) && !has_bit(ray_table[ci->ksq][from], to);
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

typedef enum { ST_TT, ST_GEN_NOISY, ST_GOOD_NOISY, ST_KILLER, ST_GEN_QUIET, ST_QUIETS,
               ST_BAD_NOISY, ST_GEN_EVASIONS, ST_EVASIONS, ST_DONE } Stage;

typedef struct {
    MoveList  list;
    Move      bad_moves[MAX_MOVES];
    int       idx, bad_count, bad_idx;
    Stage     stage;
    Move      tt_move, killer;
    bool      skip_quiets, noisy_only, in_check, ci_ready;
    int       see_threshold;
    CheckInfo ci;
} Picker;

static void picker_init(Picker *p, const Board *b, Move tt_move, Move killer, int see_threshold, bool noisy_only) {
    p->list.count = 0;
    p->idx = p->bad_count = p->bad_idx = 0;
    p->stage = ST_TT;
    p->tt_move = tt_move;
    p->killer = killer;
    p->skip_quiets = false;
    p->in_check = b->checkers != 0;
    p->noisy_only = noisy_only && !p->in_check;
    p->see_threshold = see_threshold;
    p->ci_ready = false;
}

static void score_noisy(const ThreadData *t, const Stack *ss, MoveList *ml, int start) {
    static const int mvv[6] = {0, 2400, 2400, 4800, 9600, 0};
    static const int promo_gain[4] = {500, -3500, -3000, 9600};
    const Board *b = &t->board;
    for (int i = start; i < ml->count; i++) {
        Move m = ml->moves[i];
        int to = move_to(m), cap = captured_type(b, m);
        bool is_cap = (b->occ_all & (1ULL << to)) || move_is_ep(m);
        ml->scores[i] = (is_cap ? mvv[cap] : 0) +
                        t->tactical[has_bit(ss->threats, to)][cap][b->piece_on[move_from(m)]][to];
        if (move_is_promo(m)) ml->scores[i] += promo_gain[move_promo(m)];
    }
}

static void score_quiets(const ThreadData *t, const Stack *ss, const CheckInfo *ci, MoveList *ml, int start) {
    const Board *b = &t->board;
    int us = b->side, them = us ^ 1;
    Bitboard occ = b->occ_all;
    Bitboard their_king = b->pieces[them][KING], their_queens = b->pieces[them][QUEEN];
    Bitboard their_rooks = b->pieces[them][ROOK];
    Bitboard their_minors = b->pieces[them][KNIGHT] | b->pieces[them][BISHOP];
    Bitboard their_pawns = b->pieces[them][PAWN], our_pawns = b->pieces[us][PAWN];
    Bitboard safe = ~ss->threats;

    /* Safe tactical destination masks computed once for all quiet moves. */
    Bitboard knight_off = 0, bishop_off = 0;
    Bitboard kn_targets = (b->pieces[them][BISHOP] & safe) | their_rooks | their_queens;
    while (kn_targets) knight_off |= knight_attack_table[lsb_pop(&kn_targets)];
    knight_off &= safe;
    for (Bitboard bb = their_rooks | (their_queens & safe); bb;)
        bishop_off |= bishop_attacks(lsb_pop(&bb), occ);
    bishop_off &= safe;
    Bitboard rook_off = file_bitboard[file_of(ci->ksq)] & safe;

    int my_ksq = lsb(b->pieces[us][KING]);
    Bitboard wall_pawns = relative_rank(us, my_ksq) <= 1 ? (king_attack_table[my_ksq] & our_pawns) : 0;

    for (int i = start; i < ml->count; i++) {
        Move m = ml->moves[i];
        int from = move_from(m), to = move_to(m), piece = b->piece_on[from], pt = piece % 6;
        int s = quiet_stat(t, ss, m, piece) / 32;
        if (ss->ply < LOW_PLY) s += t->low_ply[ss->ply][from][to];
        if (fast_gives_check(b, ci, m) && see_ge(b, m, -QUIET_CHECK_SEE)) s += 10000;
        if (from == ss->threat_sq) s += 5000;
        switch (pt) {
            case PAWN:
                if (has_bit(wall_pawns, from)) s -= 2500;
                if (pawn_attack_table[them][to] & our_pawns) {   /* defended pawn advance */
                    Bitboard a = pawn_attack_table[us][to];
                    if (a & their_king) s += 10000;
                    else if (a & their_queens) s += 8000;
                    else if (a & their_rooks) s += 6000;
                    else if (a & their_minors) s += 4000;
                    else if (a & their_pawns) s += 1000;
                }
                break;
            case KNIGHT:
                if (has_bit(ss->threat_pawn, from)) s += 5500;
                if (has_bit(ss->threat_pawn, to)) s -= 5000;
                if (has_bit(knight_off, to)) s += 2500;
                break;
            case BISHOP:
                if (has_bit(ss->threat_pawn, from)) s += 5500;
                if (has_bit(ss->threat_pawn, to)) s -= 5000;
                if (has_bit(bishop_off, to)) s += 2500;
                break;
            case ROOK:
                if (has_bit(ss->threat_minor, from)) s += 9000;
                if (has_bit(ss->threat_minor, to)) s -= 8500;
                if (has_bit(rook_off, to)) s += 2000;
                break;
            case QUEEN:
                if (has_bit(ss->threat_rook, from)) s += 14000;
                if (has_bit(ss->threat_rook, to)) s -= 13000;
                break;
            default: break;
        }
        ml->scores[i] = s;
    }
}

/* Best remaining move; in ST_GOOD_NOISY moves failing SEE go to bad_moves. */
static int picker_select(Picker *p, const Board *b) {
    MoveList *ml = &p->list;
    while (p->idx < ml->count) {
        int best = p->idx;
        for (int i = p->idx + 1; i < ml->count; i++)
            if (ml->scores[i] > ml->scores[best]) best = i;
        if (p->stage == ST_GOOD_NOISY) {
            int th = p->noisy_only ? p->see_threshold : clampi(-ml->scores[best] / 48, -220, 120);
            if (!see_ge(b, ml->moves[best], th)) {
                if (ml->moves[best] != p->tt_move)
                    p->bad_moves[p->bad_count++] = ml->moves[best];
                ml->count--;
                ml->moves[best] = ml->moves[ml->count];
                ml->scores[best] = ml->scores[ml->count];
                continue;
            }
        }
        Move tm = ml->moves[p->idx]; ml->moves[p->idx] = ml->moves[best]; ml->moves[best] = tm;
        int ts = ml->scores[p->idx]; ml->scores[p->idx] = ml->scores[best]; ml->scores[best] = ts;
        return p->idx;
    }
    return -1;
}

static Move picker_next(Picker *p, ThreadData *t, const Stack *ss) {
    Board *b = &t->board;
    for (;;) switch (p->stage) {
    case ST_TT:
        p->stage = p->in_check ? ST_GEN_EVASIONS : ST_GEN_NOISY;
        if (p->tt_move != NO_MOVE && (!p->noisy_only ||
            (move_is_noisy(b, p->tt_move) && see_ge(b, p->tt_move, p->see_threshold))))
            return p->tt_move;
        break;
    case ST_GEN_NOISY:
        generate_captures(b, &p->list);
        score_noisy(t, ss, &p->list, 0);
        p->stage = ST_GOOD_NOISY;
        break;
    case ST_GOOD_NOISY: {
        int i = picker_select(p, b);
        if (i >= 0) {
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
        if (p->skip_quiets) {
            p->stage = ST_BAD_NOISY;
            break;
        }
        p->idx = 0;
        generate_quiets(b, &p->list);
        if (!p->ci_ready) { compute_check_info(b, &p->ci); p->ci_ready = true; }
        score_quiets(t, ss, &p->ci, &p->list, 0);
        p->stage = ST_QUIETS;
        break;
    case ST_QUIETS: {
        if (p->skip_quiets) { p->stage = ST_BAD_NOISY; break; }
        int i = picker_select(p, b);
        if (i < 0) { p->stage = ST_BAD_NOISY; break; }
        p->idx++;
        Move m = p->list.moves[i];
        if (m == p->tt_move || m == p->killer) continue;
        return m;
    }
    case ST_BAD_NOISY:
        if (p->bad_idx < p->bad_count) {
            Move m = p->bad_moves[p->bad_idx++];
            if (m == p->tt_move) continue;
            return m;
        }
        p->stage = ST_DONE;
        return NO_MOVE;
    case ST_GEN_EVASIONS: {
        generate_evasions(b, &p->list);
        int pi = pawn_index(b);
        for (int i = 0; i < p->list.count; i++) {
            Move m = p->list.moves[i];
            int from = move_from(m), to = move_to(m), piece = b->piece_on[from];
            if (move_is_noisy(b, m)) {
                int cap = captured_type(b, m);
                bool is_cap = (b->occ_all & (1ULL << to)) || move_is_ep(m);
                p->list.scores[i] = WINNING_BONUS + (is_cap ? see_values[cap] : 0) +
                                    (move_is_promo(m) && move_promo(m) == PROMO_QUEEN ? 1000 : 0) +
                                    t->tactical[has_bit(ss->threats, to)][cap][piece][to] / 32;
            } else {
                p->list.scores[i] = main_history(t, ss, b->side, from, to, piece) +
                                    cont_value(ss, 1, piece, to) +
                                    cont_value(ss, 2, piece, to) / 2 +
                                    t->pawn_hist[pi][piece][to] / 2;
            }
        }
        p->stage = ST_EVASIONS;
        break;
    }
    case ST_EVASIONS: {
        int i = picker_select(p, b);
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
    ss->cap = tactical ? captured_type(b, m) : PAWN;
    ss->tactical = tactical;
    ss->cont = &t->cont[b->checkers != 0][tactical][piece][ss->to];
    ss->reduction = 0;
    nnue_push_move(b, m);
    make_move(b, m);
    tt_prefetch(b->hash);
    t->keys[t->key_root + ss->ply + 1] = b->hash;
    (ss + 1)->plies_from_null = ss->plies_from_null + 1;
    add_node(t);
}

static inline void undo_move(ThreadData *t, Move m) { unmake_move(&t->board, m); }

static inline void do_null(ThreadData *t, Stack *ss) {
    Board *b = &t->board;
    ss->move = NO_MOVE;
    ss->piece = -1;
    ss->to = 0;
    ss->cap = PAWN;
    ss->tactical = false;
    ss->cont = NULL;
    nnue_push_null(b);
    make_null_move(b);
    tt_prefetch(b->hash);
    t->keys[t->key_root + ss->ply + 1] = b->hash;
    (ss + 1)->plies_from_null = 0;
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

static inline bool is_shuffling(const Board *b, const Stack *ss, Move m) {
    if (ss->ply < 5 || b->half_move_clock < 8 || b->checkers || move_is_noisy(b, m))
        return false;
    Move p2 = (ss - 2)->move, p4 = (ss - 4)->move;
    if (p2 == NO_MOVE || p4 == NO_MOVE) return false;
    return move_from(m) == move_to(p2) && move_to(m) == move_from(p2) &&
           move_to(p4) == move_from(p2);
}

static int estimated_gain(const Board *b, Move m) {
    int v = (b->occ_all & (1ULL << move_to(m))) ? see_values[b->piece_on[move_to(m)] % 6] : 0;
    if (move_is_promo(m)) {
        static const int promo_piece[] = {KNIGHT, BISHOP, ROOK, QUEEN};
        v += see_values[promo_piece[move_promo(m)]] - see_values[PAWN];
    } else if (move_is_ep(m)) v = see_values[PAWN];
    return v;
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

    TTHit hit;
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
    ss->tt_hit = tt_hit;
    ss->threat_sq = -1;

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
    compute_threats(b, ss);
    CheckInfo ci;
    compute_check_info(b, &ci);

    int best_score = stand_pat, moves_made = 0;
    Move best_move = NO_MOVE;
    int futility = stand_pat + QS_FUTILITY;
    Picker p;
    picker_init(&p, b, tt_move, NO_MOVE, QS_SEE_BOUND, true);
    Move m;
    while ((m = picker_next(&p, t, ss)) != NO_MOVE) {
        if (!move_is_legal(b, m)) continue;
        bool tactical = move_is_noisy(b, m);
        bool gives_check = fast_gives_check(b, &ci, m);
        if (best_score > -TB_WIN_BOUND) {
            if (in_check && !tactical) continue;
            if (!in_check && tactical && move_to(m) != (ss - 1)->to && !gives_check) {
                if (!move_is_promo(m)) {
                    if (moves_made >= 2) continue;
                    int cap_fut = stand_pat + 160 + estimated_gain(b, m);
                    if (!is_decisive(stand_pat) && cap_fut <= alpha) {
                        if (best_score < cap_fut) best_score = cap_fut;
                        continue;
                    }
                }
                if (futility <= alpha && !is_decisive(futility) && !see_ge(b, m, 1)) {
                    if (best_score < futility) best_score = futility;
                    continue;
                }
            }
        }
        do_move(t, ss, m, tactical);
        (ss + 1)->ply = ply + 1;
        moves_made++;
        ss->move_count = moves_made;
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

static int negamax(ThreadData *t, Stack *ss, int alpha, int beta, int depth, bool cut_node, bool pv_node) {
    if (depth <= 0) return qsearch(t, ss, alpha, beta, pv_node);
    Board *b = &t->board;
    int ply = ss->ply;
    bool root = ply == 0;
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
    ss->tt_hit = tt_hit;
    ss->threat_sq = -1;

    if (tt_hit && !pv_node && hit.score != SCORE_NONE && b->half_move_clock < 90) {
        bool proven = (hit.score >= TB_WIN_BOUND && hit.bound == BOUND_LOWER && hit.score >= beta) ||
                      (hit.score <= -TB_WIN_BOUND && hit.bound == BOUND_UPPER && hit.score <= alpha);
        bool sufficient = proven || hit.depth >= depth + (hit.score >= beta);
        if (sufficient) {
            bool can_use = hit.bound == BOUND_EXACT ||
                           (hit.bound == BOUND_LOWER && hit.score >= beta) ||
                           (hit.bound == BOUND_UPPER && hit.score <= alpha);
            if (can_use) {
                bool consistent = true;
                if (depth >= 7 && tt_move != NO_MOVE && !is_decisive(hit.score)) {
                    TTHit next_hit;
                    make_move(b, tt_move);
                    if (tt_probe(b->hash, ply + 1, b->half_move_clock, &next_hit) &&
                        next_hit.score != SCORE_NONE &&
                        (hit.score >= beta) != (-next_hit.score >= beta))
                        consistent = false;
                    unmake_move(b, tt_move);
                }
                if (consistent) {
                    if (tt_move != NO_MOVE && hit.score >= beta && !move_is_noisy(b, tt_move)) {
                        compute_threats(b, ss);
                        update_quiet_single(t, ss, tt_move, depth, true);
                    }
                    if (!root && hit.score >= beta && (ss - 1)->move != NO_MOVE &&
                        !(ss - 1)->tactical && (ss - 1)->move_count < 5 && (ss - 1)->piece >= 0) {
                        int pen_d = depth < 4 ? depth : 4;
                        update_cont(ss - 1, (ss - 1)->piece, (ss - 1)->to, pen_d, false);
                    }
                    return hit.score;
                }
            } else if (depth > 5) {
                tt_penalize(b->hash, 1);
            }
        }
    }
    compute_threats(b, ss);
    if (excluded == NO_MOVE) ss->ttpv = pv_node || (tt_hit && hit.pv);

    /* Tablebases. */
    int syzygy_min = -MATE_SCORE, syzygy_max = MATE_SCORE, wdl;
    if (!root && excluded == NO_MOVE && syzygy_probe_wdl(b, &wdl)) {
        atomic_fetch_add_explicit(&t->tbhits, 1, memory_order_relaxed);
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
        update_inbound(t, ss, clampi(improvement * POLICY_SCALE / 32, -POLICY_MAX, POLICY_MAX), !tt_hit);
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
        int rfp = RFP_MARGIN * depth - (improving && !hanging_material(b, ss)) * RFP_IMPROVING + abs(corr) / 2;
        if (!ss->ttpv && depth < 9 && beta > -TB_WIN_BOUND && eval < TB_WIN_BOUND && eval >= beta &&
            (tt_move == NO_MOVE || tt_capture) && eval - rfp >= beta)
            return beta + (eval - beta) / 3;

        /* Null-move pruning. */
        if (cut_node && (ss - 1)->move != NO_MOVE && depth > 2 && ply >= t->nmp_min_ply &&
            static_eval + improving * NMP_IMPROVING + depth * NMP_DEPTH_MUL >= beta &&
            zugzwang_unlikely(b) &&
            !(tt_hit && hit.bound == BOUND_UPPER && hit.score != SCORE_NONE && hit.score < beta) &&
            !(tt_hit && hit.bound == BOUND_LOWER && tt_move != NO_MOVE &&
              estimated_gain(b, tt_move) > see_values[PAWN] * 2)) {
            int r = 4 + depth / 3 + clampi((static_eval - beta) / NMP_EVAL_DIV, 0, 4) + tt_capture - (t->id & 1);
            int nm_depth = depth - r;
            ss->reduction = 0;
            do_null(t, ss);
            (ss + 1)->ply = ply + 1;
            int null_score = -negamax(t, ss + 1, -beta, -beta + 1, nm_depth, false, false);
            Move nm_ref = (null_score < beta && nm_depth > 0) ? tt_probe_move(b->hash) : NO_MOVE;
            unmake_null_move(b);
            if (stopped()) return 0;
            if (nm_ref != NO_MOVE && has_bit(b->occupancy[b->side], move_to(nm_ref)))
                ss->threat_sq = move_to(nm_ref);
            if (null_score >= beta) {
                if (t->nmp_min_ply > 0 || (depth < 12 && !is_decisive(beta)))
                    return is_decisive(null_score) ? beta : null_score;
                t->nmp_min_ply = ply + 3 * nm_depth / 4;
                int verify = negamax(t, ss, beta - 1, beta, nm_depth, false, false);
                t->nmp_min_ply = 0;
                if (stopped()) return 0;
                if (verify >= beta) return verify;
            }
        }
    }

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

    /* Small TT ProbCut. */
    int tt_pc_beta = beta + TT_PROBCUT_MARGIN;
    if (!root && !pv_node && excluded == NO_MOVE && !is_decisive(beta) && tt_hit &&
        (hit.bound == BOUND_LOWER || hit.bound == BOUND_EXACT) &&
        hit.depth >= depth - 4 && hit.score != SCORE_NONE && !is_decisive(hit.score) &&
        hit.score >= tt_pc_beta)
        return tt_pc_beta;

    /* Singular extension. */
    int sext = 0;
    if (!root && tt_move != NO_MOVE && excluded == NO_MOVE && depth >= 6 + ss->ttpv &&
        hit.score != SCORE_NONE && !is_decisive(hit.score) &&
        (hit.bound == BOUND_LOWER || hit.bound == BOUND_EXACT) && hit.depth >= depth - 3 &&
        ply < t->root_depth * 2 && !is_shuffling(b, ss, tt_move)) {
        int r_beta = hit.score - depth * (52 + 48 * (ss->ttpv && !pv_node)) / 64;
        int r_depth = (depth - 1) / 2;
        bool quiet = !move_is_noisy(b, tt_move);
        ss->excluded = tt_move;
        int value = negamax(t, ss, r_beta - 1, r_beta, r_depth, cut_node, false);
        ss->excluded = NO_MOVE;
        if (stopped()) return 0;
        if (value < r_beta) {
            if (!pv_node && ss->dext <= 12 && value < r_beta - DEXT_MARGIN)
                sext = 2 + (quiet && value < r_beta - TEXT_MARGIN);
            else if (pv_node && ss->dext <= 10 && value < r_beta - DEXT_MARGIN * 3)
                sext = 2;
            else
                sext = 1;
        } else if (!pv_node && value >= beta && !is_decisive(value)) {
            return value;   /* multi-cut */
        } else if (hit.score >= beta) {
            sext = -3 + pv_node;
        } else if (cut_node) {
            sext = -2;
        }
    }

    CheckInfo ci;
    compute_check_info(b, &ci);

    int original_alpha = alpha, best_score = -INFINITY_SCORE, moves_made = 0, alpha_raises = 0;
    Move best_move = NO_MOVE;
    Move quiets[MAX_MOVES], tacticals[MAX_MOVES];
    int n_quiets = 0, n_tacticals = 0;
    int lmp_threshold = lmp_table[improving][depth < 11 ? depth : 11];
    Move killer = (ss->killer != NO_MOVE && !move_is_noisy(b, ss->killer)) ? ss->killer : NO_MOVE;
    bool all_node = !pv_node && !cut_node;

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
        bool gives_check = fast_gives_check(b, &ci, m);
        int from = move_from(m), piece = b->piece_on[from];
        int stat = quiet ? quiet_stat(t, ss, m, piece) / 32 : tactical_stat(t, ss, m, piece) / 32;

        int lmr = lmr_table[depth < 63 ? depth : 63][moves_made + 1 < 63 ? moves_made + 1 : 63];
        lmr += LMR_OFFSET;
        lmr += !pv_node * LMR_NON_PV;
        lmr -= ss->ttpv * (LMR_TTPV + (hit.depth >= depth) * 640 +
                           (hit.score != SCORE_NONE && hit.score > alpha) * 512);
        lmr += (ss->ttpv && hit.score != SCORE_NONE && hit.score <= alpha) * LMR_TTPV_FAIL_LOW;
        lmr += cut_node * (LMR_CUT + (tt_move == NO_MOVE) * 1024);
        lmr -= stat * 1024 / HIST_LMR_DIV;
        if (!quiet) lmr -= see_values[captured_type(b, m)] / 2;
        lmr -= (m == killer) * LMR_KILLER;
        lmr += !improving * LMR_NON_IMPROVING;
        lmr += tt_capture * LMR_TT_CAPTURE;
        lmr -= abs(corr) * LMR_CORR / 16384;
        lmr += alpha_raises * LMR_ALPHA_RAISE;
        lmr += ((ss + 1)->cutoffs > 2) * LMR_CUTOFFS;
        if (quiet && !is_decisive(alpha) && eval != SCORE_NONE)
            lmr += 2 * clampi(alpha - eval, -64, 96);
        if (all_node && lmr > 0) lmr += lmr * 256 / (256 * depth + 256);

        int lmr_depth = depth - (lmr + LMR_TTPV_DEPTH * ss->ttpv + LMR_DEPTH_OFFSET) / 1024;
        if (lmr_depth < 0) lmr_depth = 0;

        if (!root && !pv_node && !in_check && best_score > -TB_WIN_BOUND) {
            if (quiet) {
                if (depth < 9 && moves_made >= lmp_threshold && !gives_check) {
                    p.skip_quiets = true;
                    continue;
                }
                if (m != killer && lmr_depth < 7 && stat < HIST_PRUNE_MARGIN * (depth - 1))
                    continue;
                int fut_val = static_eval + lmr_depth * FUT_MUL + FUT_BASE + stat / 128;
                if (lmr_depth < 9 && !gives_check && fut_val <= alpha) {
                    if (best_score < fut_val && !is_decisive(fut_val)) best_score = fut_val;
                    continue;
                }
            } else if (!gives_check && lmr_depth < 7) {
                int cap_fut = static_eval + 190 + 210 * lmr_depth + estimated_gain(b, m) + stat / 16;
                if (!is_decisive(cap_fut) && cap_fut <= alpha) continue;
            }
        }
        if (!root && !in_check && best_score > -TB_WIN_BOUND && p.stage > ST_GOOD_NOISY) {
            int see_th = quiet ? SEE_QUIET_MARGIN * lmr_depth * lmr_depth : SEE_NOISY_MARGIN * depth;
            see_th -= stat * SEE_HIST_MUL / 1024;
            if (see_th > -see_values[QUEEN] * 2 && !see_ge(b, m, see_th))
                continue;
        }

        if (quiet) { if (n_quiets < MAX_MOVES) quiets[n_quiets++] = m; }
        else if (n_tacticals < MAX_MOVES) tacticals[n_tacticals++] = m;

        uint64_t nodes_before = atomic_load_explicit(&t->nodes, memory_order_relaxed);
        moves_made++;
        ss->move_count = moves_made;
        int ext = m == tt_move ? sext : 0;
        if (ext >= 2) ss->dext++;

        do_move(t, ss, m, !quiet);
        (ss + 1)->ply = ply + 1;
        int score;
        if (moves_made == 1) {
            ss->reduction = 0;
            score = -negamax(t, ss + 1, -beta, -alpha, depth + ext - 1, !pv_node && !cut_node, pv_node);
        } else {
            int r;
            if (depth >= 2 && moves_made > 1 + root) {
                r = lmr - gives_check * LMR_CHECK;
                ss->reduction = r;
                r /= 1024;
            } else {
                ss->reduction = 1024;
                r = 1;
            }
            int new_depth = depth + ext;
            int max_d = new_depth + (ply < t->root_depth * 2 ? 1 : 0);
            int reduced = clampi(new_depth - r, 1, max_d);
            score = -negamax(t, ss + 1, -alpha - 1, -alpha, reduced, true, false);
            ss->reduction = 1024;
            if (score > alpha && r > 1) {
                bool deeper = score > best_score + DEEPER_BASE + DEEPER_MUL * r;
                bool shallower = score < best_score + 12;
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
            if (pv_node && score > alpha && score < beta)
                score = -negamax(t, ss + 1, -beta, -alpha, new_depth - 1, false, true);
        }
        undo_move(t, m);
        if (ext >= 2) ss->dext--;

        if (root && t->id == 0 && excluded == NO_MOVE)
            t->root_nodes[from][move_to(m)] += atomic_load_explicit(&t->nodes, memory_order_relaxed) - nodes_before;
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
            if (alpha >= beta) { ss->cutoffs++; break; }
        }
    }

    if (moves_made == 0) {
        if (excluded != NO_MOVE) return alpha;
        int term = in_check ? mated_in(ply) : 0;
        if (!(root && t->root_skip_count > 0))
            tt_store(b->hash, ply, NO_MOVE, term, raw, BOUND_EXACT,
                     depth + 6 < MAX_PLY - 1 ? depth + 6 : MAX_PLY - 1, ss->ttpv);
        return term;
    }

    if (excluded == NO_MOVE && best_score >= beta && !is_decisive(best_score) &&
        !is_decisive(alpha) && !is_decisive(beta))
        best_score = (best_score * depth + beta) / (depth + 1);
    best_score = clampi(best_score, syzygy_min, syzygy_max);

    int bound = best_score >= beta ? BOUND_LOWER : best_score > original_alpha ? BOUND_EXACT : BOUND_UPPER;

    if (best_move != NO_MOVE) {
        if (!move_is_noisy(b, best_move)) {
            ss->killer = best_move;
            int bonus_depth = depth + (!in_check && static_eval <= best_score) +
                              (!root && (ss - 1)->move == NO_MOVE) +
                              (best_move == tt_move) + ((n_quiets + n_tacticals) >= 12);
            update_quiet_single(t, ss, best_move, bonus_depth, true);
            int mscale = 1120;
            for (int i = 0; i < n_quiets; i++) {
                if (quiets[i] == best_move) continue;
                update_quiet_scaled(t, ss, quiets[i], mscale, bonus_depth, false);
                mscale = mscale * 922 / 1024;
            }
        }
        update_tactical(t, ss, tacticals, n_tacticals, best_move, depth);
        if (!root && (ss - 1)->move != NO_MOVE && !(ss - 1)->tactical && (ss - 1)->piece >= 0 &&
            (ss - 1)->move_count <= 1 + (ss - 1)->tt_hit)
            update_cont(ss - 1, (ss - 1)->piece, (ss - 1)->to, depth, false);
    }

    if (!root && bound == BOUND_UPPER && (n_quiets > 0 || depth > 3)) {
        Stack *prev = ss - 1;
        if (prev->move != NO_MOVE && prev->piece >= 0) {
            if (!prev->tactical) {
                update_inbound(t, ss, hist_bonus(&H_MAIN, depth), prev->piece % 6 != PAWN);
                update_cont(prev, prev->piece, prev->to, depth, true);
            } else {
                int16_t *tv = &t->tactical[has_bit(prev->threats, prev->to)][prev->cap][prev->piece][prev->to];
                gravity(tv, *tv, hist_bonus(&H_TACT, depth), MAX_HISTORY);
            }
        }
    }

    /* A failed reply to a PV move remains relevant to later iterations. */
    if (!root && bound == BOUND_UPPER && moves_made > 2)
        ss->ttpv |= (ss - 1)->ttpv;

    if (excluded == NO_MOVE && !(root && t->root_skip_count > 0)) {
        if (raw != SCORE_NONE) {
            int fresh = adjust_eval(t, raw, correction(t, ss));
            if (!in_check && !is_decisive(best_score) &&
                !(best_move != NO_MOVE && move_is_noisy(b, best_move) && see_ge(b, best_move, 0)) &&
                !(bound == BOUND_LOWER && best_score <= fresh) && !(bound == BOUND_UPPER && best_score >= fresh))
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
    int average = SCORE_NONE, iter_prev_score = SCORE_NONE;
    Stack *ss = &t->stack[STACK_OFFSET];
    int mate_hits = 0;
    int n_lines = 1;
    if (t->id == 0 && multi_pv > 1) {
        n_lines = multi_pv < t->root_move_count ? multi_pv : t->root_move_count;
        if (n_lines < 1) n_lines = 1;
    }

    for (int depth = 1; depth <= max_depth; depth++) {
        int64_t iter_start_ms = elapsed_ms();
        t->root_depth = depth;
        t->seldepth = 0;
        t->root_skip_count = 0;
        t->best_move_changes = 0;
        t->optimism[0] = t->optimism[1] = 0;
        int alpha = -INFINITY_SCORE, beta = INFINITY_SCORE, delta = ASP_DELTA + (t->id % 4), fail_high = 0;
        if (depth > 1 && average != SCORE_NONE) {
            t->optimism[b->side] = 128 * average / (abs(average) + OPTIMISM_OFFSET);
            t->optimism[b->side ^ 1] = -t->optimism[b->side];
            delta += average * average / ASP_DIVISOR;
            alpha = clampi(average - delta, -INFINITY_SCORE, INFINITY_SCORE);
            beta = clampi(average + delta, -INFINITY_SCORE, INFINITY_SCORE);
        }
        int score;
        if (n_lines == 1) {
            Move iter_prev_best = t->best_pv_len ? t->best_pv[0] : NO_MOVE;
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
                        atomic_store_explicit(&tm_root_failing_low, true, memory_order_relaxed);
                        if (time_managed && tm_failed_low < 2) { tm_failed_low++; tm_rescale(-1, 1.0); }
                        if (elapsed_ms() > 2000) report(t, depth, score, BOUND_UPPER, t->best_pv, t->best_pv_len, 0);
                    }
                } else if (score >= beta) {
                    alpha = clampi(beta - delta, alpha, INFINITY_SCORE);
                    beta = clampi(score + delta, -INFINITY_SCORE, INFINITY_SCORE);
                    if (!is_decisive(score)) fail_high++;
                    if (t->pv_len[0] > 0) {
                        if (depth > 1 && iter_prev_best != NO_MOVE && t->pv[0][0] != iter_prev_best) {
                            t->best_move_changes++;
                            iter_prev_best = t->pv[0][0];
                        }
                        memcpy(t->best_pv, t->pv[0], (size_t)t->pv_len[0] * sizeof(Move));
                        t->best_pv_len = t->pv_len[0];
                    }
                    if (t->id == 0) {
                        atomic_store_explicit(&tm_root_failing_low, false, memory_order_relaxed);
                        if (elapsed_ms() > 2000) report(t, depth, score, BOUND_LOWER, t->best_pv, t->best_pv_len, 0);
                    }
                } else {
                    if (t->pv_len[0] > 0) {
                        if (depth > 1 && iter_prev_best != NO_MOVE && t->pv[0][0] != iter_prev_best)
                            t->best_move_changes++;
                        memcpy(t->best_pv, t->pv[0], (size_t)t->pv_len[0] * sizeof(Move));
                        t->best_pv_len = t->pv_len[0];
                    }
                    if (t->id == 0) atomic_store_explicit(&tm_root_failing_low, false, memory_order_relaxed);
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
                uint64_t n = atomic_load_explicit(&t->nodes, memory_order_relaxed);
                frac = n ? (double)t->root_nodes[move_from(best)][move_to(best)] / (double)n : -1;
            }
            int diff = 0;
            if (!is_decisive(score)) {
                if (tm_prev_score != SCORE_NONE && !is_decisive(tm_prev_score))
                    diff += 2 * (tm_prev_score - score);
                if (iter_prev_score != SCORE_NONE && !is_decisive(iter_prev_score))
                    diff += iter_prev_score - score;
            }
            double falling = 1.0 + 0.0045 * diff;
            if (falling < 0.65) falling = 0.65;
            if (falling > 1.65) falling = 1.65;
            int changes = 0;
            for (int i = 0; i < thread_count; i++) changes += threads[i]->best_move_changes;
            tm_instability = tm_instability * 0.5 + 0.12 * ((double)changes / thread_count);
            tm_rescale(frac, falling);
        }
        iter_prev_score = score;
        tm_prev_best = best;

        if (limits.mate > 0 && score >= MATE_BOUND && (MATE_SCORE - score + 1) / 2 <= limits.mate) break;
        if (time_managed && depth > 10 && abs(score) >= MATE_BOUND) {
            if (++mate_hits >= 3) break;
        } else mate_hits = 0;
        if (!atomic_load(&pondering) && time_managed) {
            int64_t el = elapsed_ms(), iter_ms = el - iter_start_ms;
            if (el >= opt_time || (depth >= 8 && tm_failed_low == 0 &&
                (double)iter_ms > (opt_time - (double)el) * 2.0 && (double)el >= opt_time * 0.78))
                break;
        }
    }
}

static void *thread_main(void *arg) {
    ThreadData *t = arg;
    nnue_prepare_search(&t->board);   /* network state is thread-local */
    iterative_deepening(t);
    return NULL;
}

/* Thread voting: weight each thread's move by depth and relative score. */
static ThreadData *select_best_thread(void) {
    ThreadData *best = threads[0];
    if (thread_count == 1 || limits.depth > 0) return best;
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
    atomic_store(&t->nodes, 0);
    t->tbhits = 0;
    t->seldepth = t->root_depth = t->completed = 0;
    t->score = -INFINITY_SCORE;
    t->best_pv_len = 0;
    t->nmp_min_ply = 0;
    t->best_move_changes = 0;
    memset(t->root_nodes, 0, sizeof t->root_nodes);
    memset(t->stack, 0, sizeof t->stack);
    memset(t->pv_len, 0, sizeof t->pv_len);
    /* Root distance changes between searches; retain only a weak prior. */
    for (int p = 0; p < LOW_PLY; p++)
        for (int from = 0; from < 64; from++)
            for (int to = 0; to < 64; to++) t->low_ply[p][from][to] /= 2;
    for (int i = 0; i < MAX_PLY + STACK_OFFSET + 4; i++) {
        t->stack[i].piece = -1;
        t->stack[i].threat_sq = -1;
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
    Move ttm = tt_probe_move(root->hash);
    if (ttm != NO_MOVE) {
        for (int i = 1; i < t->root_move_count; i++) {
            if (t->root_moves[i] == ttm) {
                t->root_moves[i] = t->root_moves[0];
                t->root_moves[0] = ttm;
                break;
            }
        }
    }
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

    if (time_managed && best->completed > 0 && !is_decisive(best->score))
        tm_prev_score = best->score;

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
}

void search_clear(void) {
    for (int i = 0; i < thread_count; i++) clear_thread(threads[i]);
    memset(&shared_corr, 0, sizeof shared_corr);
    tm_prev_score = SCORE_NONE;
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
        ThreadData *t = rv_aligned_alloc(64, sizeof(ThreadData));
        if (!t) {
            if (i == 0) { fprintf(stderr, "thread allocation failed\n"); exit(1); }
            fprintf(stderr, "info string only %d threads could be allocated\n", i);
            break;
        }
        memset(t, 0, sizeof *t);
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
}
