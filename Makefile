CC      = clang
CFLAGS  = -O2 -Wall -Wextra
FRAME   = -framework Foundation -framework Metal

matmul: src/main.m src/matmul.metal
	$(CC) $(CFLAGS) $(FRAME) src/main.m -o matmul

test: matmul
	python3 verification/test_p10.py

bench: matmul
	python3 experiments/bench.py

clean:
	rm -f matmul

.PHONY: test bench clean
