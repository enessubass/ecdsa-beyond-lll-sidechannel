CC      ?= clang
PYTHON  ?= python3
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CFLAGS  := -std=c11 -O3 -pthread -Wall -Wextra -Werror -fPIC
LDFLAGS := -shared -lm

ifeq ($(UNAME_S),Darwin)
    TARGET := libecdsa_unified.dylib
    ifeq ($(UNAME_M),arm64)
        CFLAGS += -mcpu=apple-m1
    endif
else
    TARGET := libecdsa_unified.so
endif

.PHONY: all verify benchmark clean

all: $(TARGET)

$(TARGET): ecdsa_unified_solver.c
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

verify: $(TARGET)
	PYTHONDONTWRITEBYTECODE=1 "$(PYTHON)" verify_artifact.py

benchmark: $(TARGET)
	PYTHONDONTWRITEBYTECODE=1 "$(PYTHON)" hnp_hybrid_benchmark.py

clean:
	rm -f libecdsa_unified.dylib libecdsa_unified.so
	rm -rf __pycache__
