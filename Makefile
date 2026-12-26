CXX ?= g++
MPICXX ?= mpicxx
NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
CUDAFLAGS ?= -O3 -std=c++17 -lineinfo
B := bin

.PHONY: all cpu omp cuda clean test
all: cpu cuda
cpu: omp $(addprefix $(B)/,mpi hybrid pingpong)
omp: $(addprefix $(B)/,seq omp_diag omp_tile)
cuda: $(addprefix $(B)/,cuda_naive cuda_tile cuda_opt)
$(B):
	mkdir -p $@
$(B)/seq $(B)/omp_diag $(B)/omp_tile: cpu.cpp common.hpp tiles.hpp | $(B)
	$(CXX) $(CXXFLAGS) -fopenmp -DVERSION=$(if $(filter seq,$(@F)),0,$(if $(filter omp_diag,$(@F)),1,2)) $< -o $@
$(B)/mpi $(B)/hybrid: mpi.cpp common.hpp tiles.hpp | $(B)
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX -fopenmp -DHYBRID=$(if $(filter hybrid,$(@F)),1,0) $< -o $@
$(B)/pingpong: pingpong.cpp | $(B)
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX $< -o $@
$(B)/cuda_naive $(B)/cuda_tile $(B)/cuda_opt: gpu.cu common.hpp | $(B)
	$(NVCC) $(CUDAFLAGS) -DGPU_VERSION=$(if $(filter cuda_naive,$(@F)),0,$(if $(filter cuda_tile,$(@F)),1,2)) $< -o $@
test: cpu
	python3 verify.py
clean:
	rm -rf $(B)
