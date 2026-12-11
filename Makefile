# Build the stitcher with nvcc (Google Colab GPU runtime).
# Authors: NDB
#
# make                          build ./stitch
# make clean                    remove it
# make submission               zip Group08_Final.zip: notebook + src/ + tools/ + tests/ + README.md + Makefile
# make test                     unit tests of V0 stages 4-6 with g++ (no GPU needed)
#
# -O2 applies to host code too. No -march=native / -fopenmp, so V0 stays a fair
# single-thread baseline. -lineinfo lets Nsight Compute show source lines.
#
# The notebook runs the same command itself (cell "Setup"):
#   nvcc -O2 -std=c++17 -Isrc -lineinfo -o stitch $(find src -name '*.cu' -o -name '*.cpp')
# Keep the two in sync.

NVCC      ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17 -Isrc -lineinfo

rwildcard = $(strip \
				$(foreach d,$(wildcard $(1:=/*)),\
					$(filter $(subst *,%,$2),$d) \
					$(call rwildcard,$d,$2)\
					)\
			)

SRCS := $(call rwildcard,src,*.cu) $(call rwildcard,src,*.cpp)
HDRS := $(call rwildcard,src,*.h) $(call rwildcard,src,*.cuh)

GROUP    ?= 08
NOTEBOOK ?= Group$(GROUP)_Final.ipynb

stitch: $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRCS)

clean:
	rm -f stitch
	rm -rf build

# Unit tests (tests/*.cpp): plain C++, built with the host compiler, so they also run
# on a laptop without CUDA.
CXX       ?= g++
TESTFLAGS ?= -O2 -std=c++17 -Isrc -Isrc/v0 -Isrc/helper

test:
	mkdir -p build
	$(CXX) $(TESTFLAGS) -o build/test_match tests/test_match.cpp -x c++ src/v0/v0_match.cu
	$(CXX) $(TESTFLAGS) -o build/test_homography tests/test_homography.cpp \
		-x c++ src/v0/v0_homography.cu src/helper/ransac_samples.cu src/v0/v0_warp.cu
	./build/test_match
	./build/test_homography

# Final package (EMERGENCY_PLAN.md section 8): the notebook saved with all outputs, src/,
# tools/, tests/ (so make test works from the zip), README.md and the Makefile.
# The PDF export and the slides are submitted separately.
submission:
	@test -f "$(NOTEBOOK)" || { echo "$(NOTEBOOK) not found"; exit 1; }
	rm -rf .submission Group$(GROUP)_Final.zip
	mkdir .submission
	cp -r "$(NOTEBOOK)" src tools tests README.md Makefile .submission/
	rm -rf .submission/tools/__pycache__
	cd .submission && zip -qr ../Group$(GROUP)_Final.zip .
	rm -rf .submission
	@echo "Wrote Group$(GROUP)_Final.zip"

.PHONY: clean submission test
