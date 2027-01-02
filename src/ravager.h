/*
 * ravager.h — shared types and constants for Ravager 3.
 */

#ifndef RAVAGER_H
#define RAVAGER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>

#define ENGINE_NAME    "Ravager"
#define ENGINE_VERSION "4"
#define ENGINE_FULL_NAME ENGINE_NAME " " ENGINE_VERSION
#define ENGINE_AUTHOR  "Abhinav Tiwari"

/* Colours */
#define WHITE 0
#define BLACK 1

/* Piece types */
#define PAWN   0
#define KNIGHT 1
#define BISHOP 2
#define ROOK   3
#define QUEEN  4
#define KING   5
#define NO_PIECE 6
#define PIECE_NB 6

/* Squares: a1 = 0 .. h8 = 63 */
#define A1 0
#define B1 1
#define C1 2
#define D1 3
#define E1 4
#define F1 5
#define G1 6
#define H1 7
#define D4 27
#define E4 28
#define D5 35
#define E5 36
#define A8 56
#define C8 58
#define D8 59
#define E8 60
#define F8 61
#define G8 62
#define H8 63
#define NO_SQUARE 64

/* Castling rights bits */
#define CASTLE_WK 1
#define CASTLE_WQ 2
#define CASTLE_BK 4
#define CASTLE_BQ 8

/* Move flags */
#define FLAG_NORMAL  0
#define FLAG_EP      1
#define FLAG_CASTLE  2
#define FLAG_PROMO   3

#define PROMO_KNIGHT 0
#define PROMO_BISHOP 1
#define PROMO_ROOK   2
#define PROMO_QUEEN  3

/* Tapered eval phases */
#define MG 0
#define EG 1
#define TOTAL_PHASE 24

/* Search limits */
#define MAX_PLY        128   /* deepest search ply */
#define MAX_MOVES      256
#define MAX_MULTIPV    64    /* MultiPV analysis lines */
#define INFINITY_SCORE 32767
#define MATE_SCORE     32000
#define MATE_BOUND     31000
#define TB_WIN_SCORE   30000
#define TB_WIN_BOUND   (TB_WIN_SCORE - 2 * MAX_PLY)
#define EVAL_LIMIT     (TB_WIN_BOUND - 1)
#define NO_MOVE        ((uint16_t)0)

/* TT bound types */
#define BOUND_EXACT 0
#define BOUND_LOWER 1
#define BOUND_UPPER 2

#define DEFAULT_TT_MB 256

typedef uint64_t Bitboard;
typedef uint16_t Move;

/* Portable aligned allocation (size is rounded up to the alignment). */
#ifdef _WIN32
#include <malloc.h>
static inline void *rv_aligned_alloc(size_t align, size_t size) {
    return _aligned_malloc((size + align - 1) / align * align, align);
}
static inline void rv_aligned_free(void *p) { _aligned_free(p); }
#else
static inline void *rv_aligned_alloc(size_t align, size_t size) {
    return aligned_alloc(align, (size + align - 1) / align * align);
}
static inline void rv_aligned_free(void *p) { free(p); }
#endif

/* ---- Move encoding: from | to<<6 | promo<<12 | flags<<14 ---- */
static inline Move encode_move(int from, int to, int flags, int promo) {
    return (Move)((from) | (to << 6) | (promo << 12) | (flags << 14));
}
static inline int move_from(Move m)  { return m & 0x3F; }
static inline int move_to(Move m)    { return (m >> 6) & 0x3F; }
static inline int move_promo(Move m) { return (m >> 12) & 0x3; }
static inline int move_flags(Move m) { return (m >> 14) & 0x3; }
static inline bool move_is_ep(Move m)    { return move_flags(m) == FLAG_EP; }
static inline bool move_is_castle(Move m){ return move_flags(m) == FLAG_CASTLE; }
static inline bool move_is_promo(Move m) { return move_flags(m) == FLAG_PROMO; }

/* ---- Tapered score pair ---- */
typedef struct { int16_t mg, eg; } Score;
#define S(mg_val, eg_val) ((Score){(mg_val), (eg_val)})

static inline Score score_add(Score a, Score b) { return S(a.mg+b.mg, a.eg+b.eg); }
static inline Score score_sub(Score a, Score b) { return S(a.mg-b.mg, a.eg-b.eg); }

/* Board state for make/unmake */
typedef struct {
    uint64_t zobrist_key;
    uint64_t pawn_key;
    uint64_t nonpawn_key[2];
    uint64_t minor_key;
    Bitboard checkers, pinned;
    uint8_t  castling_rights;
    uint8_t  ep_square;
    uint8_t  half_move_clock;
    uint8_t  captured_piece;   /* NO_PIECE = 6 */
    Move     move;
} UndoInfo;

/* The undo stack only spans the current search (plus slack); game moves
 * applied by the UCI front-end reset the ply counter after each move. */
#define UNDO_STACK_SIZE (MAX_PLY + 64)

typedef struct {
    Bitboard pieces[2][6];
    Bitboard occupancy[2];
    Bitboard occ_all;
    uint8_t  piece_on[64];     /* color*6 + type, 12 = empty */
    int      side;
    uint8_t  castling_rights;
    uint8_t  ep_square;
    uint8_t  half_move_clock;
    uint8_t  castle_rook[4]; /* kingside/queenside for each colour */
    uint8_t  castle_mask[64];
    int      full_move_number;
    uint64_t hash;
    uint64_t pawn_key;         /* pawns of both colours */
    uint64_t nonpawn_key[2];   /* non-pawn pieces (incl. king) per colour */
    uint64_t minor_key;        /* knights, bishops and kings of both colours */
    Bitboard checkers;         /* enemy pieces giving check to the side to move */
    Bitboard pinned;           /* side-to-move pieces pinned to their king */
    int      ply;              /* index into undo_stack */
    int      game_ply;         /* plies since the start of the game */
    UndoInfo undo_stack[UNDO_STACK_SIZE];
} Board;

#define EMPTY_SQUARE 12

typedef struct {
    Move moves[MAX_MOVES];
    int  scores[MAX_MOVES];
    int  count;
} MoveList;

/* Move gen */
void generate_moves(Board *b, MoveList *ml);      /* pseudo-legal; filter with move_is_legal */
void generate_evasions(Board *b, MoveList *ml);   /* fully legal; check evasions only */
void generate_captures(Board *b, MoveList *ml);   /* captures, all promotions, en passant */
void generate_quiets(Board *b, MoveList *ml);     /* the complement of generate_captures */
void generate_quiets_into(const Board *b, MoveList *ml); /* appends to ml */
bool move_is_pseudo_legal(const Board *b, Move m);
bool move_is_legal(const Board *b, Move m);       /* for pseudo-legal moves */
bool move_gives_check(const Board *b, Move m);
static inline bool move_is_noisy(const Board *b, Move m) {       /* capture or promotion */
    if (move_is_castle(m)) return false;
    return move_is_promo(m) || move_is_ep(m) || (b->occ_all & (1ULL << move_to(m)));
}

/* Board */
bool parse_fen(Board *b, const char *fen);
void make_move(Board *b, Move m);
void unmake_move(Board *b, Move m);
void make_null_move(Board *b);
void unmake_null_move(Board *b);
bool is_square_attacked(const Board *b, int sq, int attacker_side);
bool is_in_check(const Board *b, int side);
Bitboard all_attackers_to(const Board *b, int sq, Bitboard occ);
bool see_ge(const Board *b, Move m, int threshold); /* SEE >= threshold */
extern const int see_values[7];
extern uint64_t zobrist_piece[2][6][64];
extern uint64_t zobrist_side;
static inline uint64_t board_hash_after(const Board *b, Move m) {
    uint64_t h = b->hash ^ zobrist_side;
    int from = move_from(m), to = move_to(m), side = b->side;
    int p = b->piece_on[from] - side * 6;
    h ^= zobrist_piece[side][p][from] ^ zobrist_piece[side][p][to];
    int cap = b->piece_on[to];
    if (cap != EMPTY_SQUARE) h ^= zobrist_piece[side ^ 1][cap - (side ^ 1) * 6][to];
    return h;
}
void board_update_check_info(Board *b);
int  board_game_phase(const Board *b);
void board_compute_psqt(const Board *b, int32_t psqt[2][2], int *phase);
bool board_upcoming_repetition(const Board *b, const uint64_t *keys, int idx, int span);
int  evaluate(Board *b);
void board_init_all(void);   /* init every table */

extern const char *STARTPOS_FEN;
const char *move_to_str(Move m);
Move parse_move(const Board *b, const char *s);

/* UCI-exposed knobs */
extern int move_overhead_ms;
extern bool uci_chess960;
bool board_start960(Board *b, int index);
const char *move_to_uci(const Board *b, Move m);

#endif /* RAVAGER_H */
