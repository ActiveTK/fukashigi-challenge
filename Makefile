NVCC ?= nvcc
CXX ?= g++
NCCL_HOME ?= /usr
CUDALIBS ?= -L$(dir $(shell command -v $(NVCC)))../lib64 -L$(dir $(shell command -v $(NVCC)))../lib -L$(dir $(shell command -v $(NVCC)))../lib/stubs
COMMIT := $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet HEAD 2>/dev/null || echo -dirty)
ARCH ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100

F = frontier
CPU_SRC = $(F)/cpu.cpp $(F)/core.hpp $(F)/host.hpp $(F)/fold.hpp $(F)/fuse.hpp $(F)/fiber.hpp $(F)/row6.hpp $(F)/deep.hpp $(F)/deeptab.hpp $(F)/mirror.hpp $(F)/mirror_cpu.hpp
GPU_SRC = $(F)/gpu.cu $(F)/diag.cuh $(F)/core.hpp $(F)/host.hpp $(F)/tp.cuh $(F)/tp_run.cuh $(F)/hostnode.hpp $(F)/hostnode.cuh $(F)/hoststore.hpp $(F)/foldgpu.hpp $(F)/foldgpu.cuh $(F)/fold.hpp $(F)/fuse.hpp $(F)/deep.hpp $(F)/deep.cuh $(F)/deeptab.hpp $(F)/deeptab.cuh $(F)/fiber.hpp $(F)/row6.hpp $(F)/mirror.hpp $(F)/mirror_cpu.hpp $(F)/mirror_gpu.cuh $(F)/ktime.cuh $(F)/pack.cuh $(F)/row6.cuh

all: build/fukashigi-cpu

gpu: build/fukashigi-gpu

annulus: build/annulus build/strip

build/fukashigi-cpu: $(CPU_SRC)
	mkdir -p build
	$(CXX) -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Wno-unknown-pragmas -DFK_COMMIT=\"$(COMMIT)\" -o $@ $(F)/cpu.cpp

build/fukashigi-gpu: $(GPU_SRC)
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -DFK_COMMIT=\"$(COMMIT)\" $(ARCH) -I$(NCCL_HOME)/include -Xcompiler -fopenmp -o $@ $(F)/gpu.cu $(CUDALIBS) -lcuda -lgomp -lpthread -ldl

build/annulus: annulus/src/annulus.cpp
	mkdir -p build
	$(CXX) -std=c++20 -O3 -DNDEBUG -fopenmp -o $@ annulus/src/annulus.cpp -ldl -pthread

build/strip: annulus/src/strip.cpp
	mkdir -p build
	$(CXX) -std=c++20 -O3 -DNDEBUG -fopenmp -o $@ annulus/src/strip.cpp -ldl -pthread

test-cpu: build/fukashigi-cpu
	$(F)/tests/check.sh build/fukashigi-cpu 1 14 -l 8 -b 16
	$(F)/tests/check.sh build/fukashigi-cpu 1 13 -l 8 -b 32

test-gpu: build/fukashigi-gpu
	$(F)/tests/check.sh build/fukashigi-gpu 1 19 -l 8 -b 16
	$(F)/tests/check.sh build/fukashigi-gpu 1 18 -l 8 -b 32

clean:
	rm -rf build

.PHONY: all gpu annulus test-cpu test-gpu clean
