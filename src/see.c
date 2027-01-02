/* see.c — static exchange evaluation.
 *
 * see_ge() answers "does this move win at least `threshold`?" with the
 * threshold-based swap algorithm, following the complete recapture sequence
 * including x-ray attackers revealed behind each capturer. */

#include "bitboard.h"

/* Search-scale piece values (the network's units). */
const int see_values[7] = { 233, 446, 446, 716, 1253, 0, 0 };

static int captured_value(const Board *b, Move m) {
    if (move_is_castle(m)) return 0;
    if (move_is_ep(m)) return see_values[PAWN];
    int to = move_to(m);
    int v = (b->occ_all & (1ULL << to)) ? see_values[b->piece_on[to] - (b->side ^ 1) * 6] : 0;
    if (move_is_promo(m)) {
        static const int promo_piece[] = {KNIGHT, BISHOP, ROOK, QUEEN};
        v += see_values[promo_piece[move_promo(m)]] - see_values[PAWN];
    }
    return v;
}

bool see_ge(const Board *b, Move m, int threshold) {
    if (move_is_castle(m)) return 0 >= threshold;
    int from = move_from(m), to = move_to(m);

    int next = b->piece_on[from] - b->side * 6;
    if (move_is_promo(m)) {
        static const int promo_piece[] = {KNIGHT, BISHOP, ROOK, QUEEN};
        next = promo_piece[move_promo(m)];
    }
    int balance = captured_value(b, m) - threshold;
    if (balance < 0) return false;          /* even a free capture falls short */
    balance -= see_values[next];
    if (balance >= 0) return true;          /* losing the mover still passes */

    Bitboard queens  = b->pieces[WHITE][QUEEN]  | b->pieces[BLACK][QUEEN];
    Bitboard bishops = b->pieces[WHITE][BISHOP] | b->pieces[BLACK][BISHOP] | queens;
    Bitboard rooks   = b->pieces[WHITE][ROOK]   | b->pieces[BLACK][ROOK]   | queens;
    Bitboard occ = (b->occ_all ^ (1ULL << from)) | (1ULL << to);
    if (move_is_ep(m)) occ ^= 1ULL << ((b->side == WHITE) ? to - 8 : to + 8);

    Bitboard r_mask  = rook_empty_attacks[to] & rooks;
    Bitboard b_mask  = bishop_empty_attacks[to] & bishops;
    Bitboard attackers = ((pawn_attack_table[BLACK][to] & b->pieces[WHITE][PAWN]) |
                          (pawn_attack_table[WHITE][to] & b->pieces[BLACK][PAWN]) |
                          (knight_attack_table[to] & (b->pieces[WHITE][KNIGHT] | b->pieces[BLACK][KNIGHT])) |
                          (king_attack_table[to]   & (b->pieces[WHITE][KING]   | b->pieces[BLACK][KING])) |
                          (r_mask ? (rook_attacks(to, occ) & r_mask) : 0) |
                          (b_mask ? (bishop_attacks(to, occ) & b_mask) : 0)) & occ;
    int kings[2] = {0, 0};
    Bitboard pinners[2] = {0, 0};
    bool pinners_ready[2] = {false, false};
    int side = b->side ^ 1;

    for (;;) {
        Bitboard mine = attackers & b->occupancy[side];
        if (!mine) break;
        if (!pinners_ready[side]) {
            kings[side] = lsb(b->pieces[side][KING]);
            pinners[side] = ((rook_empty_attacks[kings[side]] & rooks) |
                             (bishop_empty_attacks[kings[side]] & bishops)) &
                            b->occupancy[side ^ 1] & ~(1ULL << to);
            pinners_ready[side] = true;
        }
        /* Recompute blockers as exchanges uncover pins or remove pinners.
         * A pinned recapture is legal only along its king's pin ray. */
        Bitboard active_pins = pinners[side] & occ;
        if (active_pins) {
            do {
                int sniper = lsb_pop(&active_pins);
                Bitboard blockers = between_table[kings[side]][sniper] & occ;
                if (blockers && !(blockers & (blockers - 1)) &&
                    !(ray_table[kings[side]][sniper] & (1ULL << to)))
                    mine &= ~blockers;
            } while (active_pins);
            if (!mine) break;
        }
        Bitboard pick;
        if      ((pick = mine & b->pieces[side][PAWN]))   next = PAWN;
        else if ((pick = mine & b->pieces[side][KNIGHT])) next = KNIGHT;
        else if ((pick = mine & b->pieces[side][BISHOP])) next = BISHOP;
        else if ((pick = mine & b->pieces[side][ROOK]))   next = ROOK;
        else if ((pick = mine & b->pieces[side][QUEEN]))  next = QUEEN;
        else { pick = mine & b->pieces[side][KING]; next = KING; }
        occ ^= pick & -pick;
        if (b_mask && (next == PAWN || next == BISHOP || next == QUEEN))
            attackers |= bishop_attacks(to, occ) & b_mask;
        if (r_mask && (next == ROOK || next == QUEEN))
            attackers |= rook_attacks(to, occ) & r_mask;
        attackers &= occ;
        side ^= 1;
        balance = -balance - 1 - see_values[next];
        if (balance >= 0) {
            /* A king may only recapture when nothing defends the square. */
            if (next == KING && (attackers & b->occupancy[side])) side ^= 1;
            break;
        }
    }
    return side != b->side;
}
