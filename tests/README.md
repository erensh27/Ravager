Run `make test` from the repository root. These deterministic checks do not play games or run strength tests.

- Search: evasion coverage, late captures, promotions, repetition boundaries, mate precedence, quiescence bounds, decisive-score normalization, pinned exchanges, thread voting, continuation-history context isolation, `searchmoves` root filtering and MultiPV analysis runs.
- Board: exhaustive sliding-attack occupancy comparisons, reference perft counts, evasion-generator agreement and make/unmake restoration, including all 960 starting arrangements.
- NNUE: incremental versus fresh accumulators, scalar versus available SIMD heads (including 256-bit VNNI), accumulator wrapping and in-place row updates, pawn-pair feature selection, every sparse-index mask, lazy/null paths, castling, en passant, promotions, repeated roots and cache invalidation after reload. Reload testing changes only a temporary in-memory network copy.
- Tablebase adapter: en-passant arguments for both colours and absent en passant, without tablebase files.
- Selectivity: order-scaled quiet penalties, critical-chain state across moves and null moves, queen-context correction isolation, history-aware capture selection and legal PV replies. Capture selection and PV checks also run with the embedded network.
- Shared table: guarded depth decay preserves payloads, rejects stale depth/bound snapshots, and survives eight concurrent readers/writers targeting the same bucket.

Run `python3 tests/uci.py ./ravager` for immediate stop, ponder, thread-count changes, restricted MultiPV and evaluation-switching checks. The Windows binary can be passed instead. These are position searches, not matches.

The tests include internal implementation files to exercise search and inference invariants without adding a test API to the engine. Assertions remain enabled in the test translation units.

For a Linux sanitizer build in a separate checkout, use:

```sh
make -B -j4 test CC=gcc ARCH_FLAGS=-march=x86-64-v3 \
  CFLAGS='-O1 -g -std=c11 -fsanitize=address,undefined -fno-omit-frame-pointer' \
  LDFLAGS=-fsanitize=address,undefined
```

Correctness checks and node-throughput measurements do not establish an Elo gain. Search changes still require playing-strength validation.
