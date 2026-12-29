# No fused multiply-add unless asked for by name (-ffp-contract=off): the exact path must do gnubg's sums.
CC ?= gcc
CFLAGS ?= -O3 -mavx2 -mfma -ffp-contract=off -fPIC -Wall -Wextra -pthread
B ?= build
OBJS = $(B)/core.o $(B)/net.o $(B)/eval.o $(B)/rollout.o $(B)/gen.o $(B)/gpu.o $(B)/search.o $(B)/cube.o $(B)/dice.o $(B)/SFMT.o $(B)/isaac.o $(B)/bearoffgammon.o $(B)/bearoff.o

all: $(B)/libyg.so
$(B)/gpu.o $(B)/cube.o: src/gpu_search.inc src/gpu_roll.inc src/cubemath.h

$(B)/%.o: src/%.c src/yg.h src/core.h | $(B)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@
# core.c is gnubg's scalar code and must be compiled as the reference gnubg compiles eval.c and bearoff.c, or
# its floats differ in the last bits: same compiler (gcc-14), -O3, -ffast-math, plain x86-64 (no AVX).
CORE_CC ?= gcc-14
CORE_CFLAGS ?= -O3 -ffast-math -fgnu89-inline -D_GNU_SOURCE -fPIC -Wall -Wextra -pthread
$(B)/core.o: src/core.c src/yg.h src/core.h | $(B)
	$(CORE_CC) $(CORE_CFLAGS) -Isrc -Isrc/gnubg/shim -c $< -o $@
$(B)/bearoffgammon.o: src/gnubg/bearoffgammon.c | $(B)
	$(CORE_CC) $(CORE_CFLAGS) -w -Isrc/gnubg/shim -Isrc/gnubg -c $< -o $@
$(B)/bearoff.o: src/gnubg/bearoff.c | $(B)
	$(CORE_CC) $(CORE_CFLAGS) -w -Isrc/gnubg/shim -Isrc/gnubg -c $< -o $@
$(B)/SFMT.o $(B)/isaac.o: $(B)/%.o: src/gnubg/%.c | $(B)
	$(CC) $(CFLAGS) -w -DSFMT_MEXP=19937 -Isrc/gnubg -c $< -o $@
$(B)/dice.o: CFLAGS += -w -DSFMT_MEXP=19937
$(B)/libyg.so: $(OBJS)
	$(CC) -shared -pthread -o $@ $(OBJS) -lm -ldl
$(B):
	mkdir -p $(B)
clean:
	rm -rf $(B)
