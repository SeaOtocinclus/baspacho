/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Allocations, peak memory and time of many small partial solves (as when extracting covariance
// blocks one parameter at a time), with a temporary solve context per call (the plain API) or one
// reusable context per thread.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <new>
#include <thread>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

// counting global allocator (operator new only: std::vector buffers, not Eigen's malloc)
static std::atomic<int64_t> gNumAllocs{0};
static std::atomic<int64_t> gAllocBytes{0};
static std::atomic<int64_t> gLiveBytes{0};
static std::atomic<int64_t> gPeakBytes{0};
static constexpr size_t kHeader = 16;

void* operator new(size_t size) {
  char* p = (char*)std::malloc(size + kHeader);
  if (!p) {
    throw std::bad_alloc();
  }
  *(size_t*)p = size;
  gNumAllocs++;
  gAllocBytes += size;
  int64_t live = gLiveBytes += size;
  int64_t peak = gPeakBytes.load();
  while (live > peak && !gPeakBytes.compare_exchange_weak(peak, live)) {
  }
  return p + kHeader;
}

void operator delete(void* ptr) noexcept {
  if (ptr) {
    char* p = (char*)ptr - kHeader;
    gLiveBytes -= *(size_t*)p;
    std::free(p);
  }
}

void operator delete(void* ptr, size_t) noexcept { operator delete(ptr); }

struct Counters {
  int64_t numAllocs, allocBytes, peakBytes;
  double seconds;
};

template <typename F>
static Counters measure(F&& f) {
  int64_t allocs0 = gNumAllocs, bytes0 = gAllocBytes;
  gPeakBytes = gLiveBytes.load();
  int64_t live0 = gLiveBytes;
  auto start = chrono::steady_clock::now();
  f();
  double seconds = chrono::duration<double>(chrono::steady_clock::now() - start).count();
  return {gNumAllocs - allocs0, gAllocBytes - bytes0, gPeakBytes - live0, seconds};
}

int main(int argc, char** argv) {
  int64_t gridSize = argc > 1 ? atoll(argv[1]) : 150;
  int64_t numRequests = argc > 2 ? atoll(argv[2]) : 2000;
  int numThreads = argc > 3 ? atoi(argv[3]) : 8;

  // poses (size 6) on a grid, each connected to its 8 neighbors
  auto gen = SparseMatGenerator::genGrid(gridSize, gridSize, 1.0, 1, 37);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize(ss.ptrs.size() - 1, 6);
  Settings settings;
  settings.numThreads = 1;
  SolverPtr solver = createSolver(settings, paramSize, ss);
  vector<double> factor = randomData<double>(solver->skel().dataSize(), -1.0, 1.0, 39);
  solver->skel().damp(factor, 0.0, double(solver->order()) * 1.5);
  solver->factor(factor.data());

  // requests spread over the lumps of the supernodal part: solve from the lump with an identity
  // right-hand side, as for the covariance of the lump's first parameter
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  const int64_t order = solver->order();
  const int64_t firstLump =
      solver->sparseEliminationRanges().empty() ? 0 : solver->sparseEliminationRanges().back();
  const int64_t numDenseLumps = skel.numLumps() - firstLump;
  vector<int64_t> starts;
  for (int64_t i = 0; i < std::min(numRequests, numDenseLumps); i++) {
    starts.push_back(
        skel.lumpToSpan[firstLump + i * numDenseLumps / std::min(numRequests, numDenseLumps)]);
  }
  cout << "order " << order << ", factor data " << skel.dataSize() * sizeof(double) / 1e6 << " MB, "
       << starts.size() << " partial solves (nRHS 6), " << numThreads << " threads" << endl;

  // right-hand sides are allocated before measuring, so that only the solver's allocations count
  vector<vector<double>> vecs(numThreads, vector<double>(order * 6));
  auto solveRequest = [&](int64_t span, SolveCtx<double>* ctx, vector<double>& vec) {
    const int nRHS = 6;
    const int64_t offset = solver->spanVectorOffset(span);
    const int64_t rows = order - offset;
    std::fill(vec.begin(), vec.begin() + rows * nRHS, 0.0);
    for (int64_t c = 0; c < nRHS; c++) {
      vec[c * rows + c] = 1.0;
    }
    if (ctx) {
      solver->solveLFrom(*ctx, factor.data(), span, vec.data() - offset, rows, nRHS);
      solver->solveLtFrom(*ctx, factor.data(), span, vec.data() - offset, rows, nRHS);
    } else {
      solver->solveLFrom(factor.data(), span, vec.data() - offset, rows, nRHS);
      solver->solveLtFrom(factor.data(), span, vec.data() - offset, rows, nRHS);
    }
  };

  for (bool reuse : {false, true}) {
    Counters c = measure([&] {
      vector<thread> threads;
      for (int t = 0; t < numThreads; t++) {
        threads.emplace_back([&, t] {
          SolveCtxPtr<double> ctx;
          if (reuse) {
            ctx = solver->createSolveCtx<double>(6, factor.data());
          }
          for (size_t i = t; i < starts.size(); i += numThreads) {
            solveRequest(starts[i], ctx.get(), vecs[t]);
          }
        });
      }
      for (auto& th : threads) {
        th.join();
      }
    });
    cout << (reuse ? "reused context:    " : "context per call:  ") << c.numAllocs
         << " allocations, " << c.allocBytes / 1e6 << " MB allocated, peak +" << c.peakBytes / 1e6
         << " MB, " << c.seconds << " s" << endl;
  }
  return 0;
}
