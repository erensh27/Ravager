# Ravager 3 — C11 UCI chess engine with an embedded network.
#
#   make                 native build for this machine (./ravager)
#   make PGO=1           profile-guided build (runs bench to collect profile)
#   make LTO=1           link-time optimization build
#   make release         portable Linux build, x86-64-v3 (AVX2/BMI2/FMA)
#   make windows         portable Windows build (MinGW-w64 cross compiler)
#   make EVALFILE=...    embed a different network (run make clean first)

CC       ?= gcc
CFLAGS   ?= -O3 -std=c11
override CFLAGS += -Wall -Wextra -Wno-unused-parameter -Wno-missing-braces -pthread -DNDEBUG -fno-stack-protector
CPPFLAGS += -Isrc -Innue
LDLIBS   += -lm

UNAME_S := $(shell uname -s 2>/dev/null)
ifeq ($(UNAME_S),Linux)
override CFLAGS  += -fno-pie
override LDFLAGS += -no-pie
endif

ARCH_FLAGS     ?= -march=native
PORTABLE_FLAGS := -march=x86-64-v3 -mtune=generic
override CFLAGS += $(ARCH_FLAGS)

PGO ?= 0
LTO ?= 0
PGO_BENCH_DEPTH ?= 12
PGO_DIR := $(CURDIR)/.pgo
IS_CLANG := $(shell $(CC) --version 2>/dev/null | grep -qi clang && echo 1 || echo 0)

ifeq ($(LTO),1)
ifeq ($(IS_CLANG),1)
override CFLAGS  += -flto
override LDFLAGS += -flto
else
override CFLAGS  += -flto -flto-partition=one
override LDFLAGS += -flto -flto-partition=one
endif
endif

EVALFILE ?= nets/Ravager_NET.nnue
override CPPFLAGS += -DEVALFILE='"$(EVALFILE)"'

SRC := src/bench.c src/bitboard.c src/board.c src/evaluate.c src/movegen.c src/params.c \
       src/search.c src/see.c src/tb_syzygy.c src/tt.c src/uci.c src/tb/tbprobe.c \
       nnue/inference.c nnue/nnue.c
OBJ := $(SRC:.c=.o)
DEP := $(OBJ:.o=.d)

TARGET  := ravager
RELEASE := ravager-linux-x64-avx2
WINDOWS := ravager-windows-x64-avx2.exe

all: $(TARGET)

ifeq ($(PGO),1)
PGO_BASE_CFLAGS := $(filter-out -Wall -Wextra -Wno-unused-parameter -Wno-missing-braces -pthread -DNDEBUG -fno-stack-protector -fno-pie $(ARCH_FLAGS),$(CFLAGS))
$(TARGET):
	@rm -rf "$(PGO_DIR)" $(OBJ) $(DEP) $(TARGET)
	@mkdir -p "$(PGO_DIR)"
ifeq ($(IS_CLANG),1)
	$(MAKE) PGO=0 LTO=0 ARCH_FLAGS="$(ARCH_FLAGS)" CC="$(CC)" EVALFILE="$(EVALFILE)" \
		CFLAGS="$(PGO_BASE_CFLAGS) -fprofile-generate=$(PGO_DIR)" \
		LDFLAGS="$(LDFLAGS) -fprofile-generate=$(PGO_DIR)" $(TARGET)
	./$(TARGET) bench $(PGO_BENCH_DEPTH)
	llvm-profdata merge -output="$(PGO_DIR)/default.profdata" "$(PGO_DIR)"/*.profraw
	@rm -f $(OBJ) $(DEP) $(TARGET)
	$(MAKE) PGO=0 LTO=0 ARCH_FLAGS="$(ARCH_FLAGS)" CC="$(CC)" EVALFILE="$(EVALFILE)" \
		CFLAGS="$(PGO_BASE_CFLAGS) -fprofile-use=$(PGO_DIR)/default.profdata -Wno-profile-instr-unprofiled" \
		LDFLAGS="$(LDFLAGS) -fprofile-use=$(PGO_DIR)/default.profdata" $(TARGET)
else
	$(MAKE) PGO=0 LTO=0 ARCH_FLAGS="$(ARCH_FLAGS)" CC="$(CC)" EVALFILE="$(EVALFILE)" \
		CFLAGS="$(PGO_BASE_CFLAGS) -fprofile-generate=$(PGO_DIR)" \
		LDFLAGS="$(LDFLAGS) -fprofile-generate=$(PGO_DIR)" $(TARGET)
	./$(TARGET) bench $(PGO_BENCH_DEPTH)
	@rm -f $(OBJ) $(DEP) $(TARGET)
	$(MAKE) PGO=0 LTO=0 ARCH_FLAGS="$(ARCH_FLAGS)" CC="$(CC)" EVALFILE="$(EVALFILE)" \
		CFLAGS="$(PGO_BASE_CFLAGS) -fprofile-use=$(PGO_DIR) -fno-peel-loops -fno-tracer" \
		LDFLAGS="$(LDFLAGS) -fprofile-use=$(PGO_DIR)" $(TARGET)
endif
else
$(TARGET): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS) $(LDLIBS)
endif

%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c -o $@ $<

nnue/nnue.o: $(EVALFILE)

release:
	$(MAKE) clean
	$(MAKE) PGO=$(PGO) LTO=$(LTO) ARCH_FLAGS="$(PORTABLE_FLAGS)" $(TARGET)
	cp $(TARGET) $(RELEASE)
	strip $(RELEASE)

windows: $(SRC) $(wildcard src/*.h src/tb/*.h nnue/*.h) $(EVALFILE)
	x86_64-w64-mingw32-gcc $(CPPFLAGS) -O3 -std=c11 -pthread -DNDEBUG -fno-stack-protector $(PORTABLE_FLAGS) \
		-o $(WINDOWS) $(SRC) $(LDLIBS) -static -s

bench: $(TARGET)
	./$(TARGET) bench

ifeq ($(OS),Windows_NT)
TEST_EXT := .exe
endif
TEST_BINS := tests/search-test$(TEST_EXT) tests/nnue-test$(TEST_EXT) tests/tablebase-test$(TEST_EXT) tests/tt-test$(TEST_EXT)

tests/tt-test$(TEST_EXT): tests/tt.c src/tt.c src/tt.h src/ravager.h src/bitboard.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -o $@ tests/tt.c $(LDFLAGS) $(LDLIBS)

tests/search-test$(TEST_EXT): tests/search.c src/search.c $(filter-out src/uci.o src/search.o,$(OBJ))
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -o $@ tests/search.c $(filter-out src/uci.o src/search.o,$(OBJ)) $(LDFLAGS) $(LDLIBS)

tests/nnue-test$(TEST_EXT): tests/nnue.c nnue/inference.c $(filter-out src/uci.o nnue/inference.o,$(OBJ))
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -o $@ tests/nnue.c $(filter-out src/uci.o nnue/inference.o,$(OBJ)) $(LDFLAGS) $(LDLIBS)

tests/tablebase-test$(TEST_EXT): tests/tablebase.c src/tb_syzygy.c src/board.o src/bitboard.o src/movegen.o src/params.o
	$(CC) $(CPPFLAGS) $(CFLAGS) -UNDEBUG -o $@ tests/tablebase.c src/board.o src/bitboard.o src/movegen.o src/params.o $(LDFLAGS) $(LDLIBS)

test: $(TEST_BINS)
	./tests/search-test$(TEST_EXT)
	./tests/nnue-test$(TEST_EXT)
	./tests/tablebase-test$(TEST_EXT)
	./tests/tt-test$(TEST_EXT)

clean:
	rm -rf $(OBJ) $(DEP) $(TARGET) $(RELEASE) $(WINDOWS) $(TEST_BINS) $(PGO_DIR)

-include $(DEP)
.PHONY: all release windows bench test clean
