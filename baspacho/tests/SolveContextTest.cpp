/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <functional>
#include <thread>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

// a grid with a sparse elimination set in front, factored
struct Problem {
  SolverPtr solver;
  vector<double> factor;
};

static Problem makeProblem(const std::function<OpsPtr()>& genOps, int64_t seed) {
  auto gen = SparseMatGenerator::genGrid(10, 10, 0.8, 2, seed);
  gen.addSchurSet(80, 0.05);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, seed);
  SolverPtr solver = createSolver({}, paramSize, ss, {0, 80});
  vector<int64_t> elimRanges = solver->sparseEliminationRanges();
  vector<int64_t> permutation = solver->paramToSpan();
  Problem p;
  p.solver.reset(new Solver(CoalescedBlockMatrixSkel(solver->skel()), std::move(elimRanges),
                            std::move(permutation), genOps()));
  p.factor = randomData<double>(p.solver->skel().dataSize(), -1.0, 1.0, seed + 1);
  p.solver->skel().damp(p.factor, 0.0, double(p.solver->order()) * 1.5);
  p.solver->factor(p.factor.data());
  return p;
}

// lump-aligned spans a partial solve can start from: the end of the sparse elimination set, a few
// lumps of the dense part (including the last one), and 0
static vector<int64_t> startSpans(const Solver& solver) {
  const CoalescedBlockMatrixSkel& skel = solver.skel();
  int64_t firstLump = solver.sparseEliminationRanges().back();
  int64_t numLumps = skel.numLumps();
  vector<int64_t> spans;
  for (int64_t l : {numLumps - 1, (firstLump + 2 * numLumps) / 3, firstLump + 1, firstLump}) {
    // the dense part may hold only a few lumps (the symbolic analysis merges them)
    int64_t span = skel.lumpToSpan[std::min(l, numLumps - 1)];
    if (std::find(spans.begin(), spans.end(), span) == spans.end()) {
      spans.push_back(span);
    }
  }
  if (std::find(spans.begin(), spans.end(), 0) == spans.end()) {
    spans.push_back(0);
  }
  return spans;
}

static const vector<pair<string, std::function<OpsPtr()>>> kBackends = {
    {"fast", [] { return fastOps(4); }},
    {"fast_1thread", [] { return fastOps(1); }},
    {"ref", [] { return simpleOps(); }},
};

// One context reused for a sequence of partial solves of growing and shrinking ranges (so that its
// buffer grows, then is reused larger) gives the same bits as a fresh context per call. Vectors
// are allocated only from the start of the solved range. Both runs use the same buffer: kernels
// may round differently for data at a different alignment.
TEST(SolveContext, ReusedContextMatchesFreshContext) {
  for (const auto& [name, genOps] : kBackends) {
    Problem p = makeProblem(genOps, 3);
    const Solver& solver = *p.solver;
    const int64_t order = solver.order();
    for (int nRHS : {1, 3}) {
      SolveCtxPtr<double> ctx = solver.createSolveCtx<double>(nRHS, p.factor.data());
      // runs `f` with temporary contexts (null) then with `ctx`, from `input` in one buffer
      auto bothWays = [&](const vector<double>& input, auto&& f) {
        vector<double> buffer = input;
        f(buffer, (SolveCtx<double>*)nullptr);
        vector<double> expected = buffer;
        std::copy(input.begin(), input.end(), buffer.begin());
        f(buffer, ctx.get());
        return std::make_pair(expected, buffer);
      };
      for (int64_t span : startSpans(solver)) {
        const int64_t offset = solver.spanVectorOffset(span);
        const int64_t rows = order - offset;
        const vector<double> rhs = randomData<double>(rows * nRHS, -1.0, 1.0, span);

        auto [expected, actual] = bothWays(rhs, [&](vector<double>& v, SolveCtx<double>* c) {
          if (c) {
            solver.solveLFrom(*c, p.factor.data(), span, v.data() - offset, rows, nRHS);
            solver.solveLtFrom(*c, p.factor.data(), span, v.data() - offset, rows, nRHS);
          } else {
            solver.solveLFrom(p.factor.data(), span, v.data() - offset, rows, nRHS);
            solver.solveLtFrom(p.factor.data(), span, v.data() - offset, rows, nRHS);
          }
        });
        EXPECT_EQ(actual, expected) << name << ", from span " << span << ", nRHS " << nRHS;

        auto [mvExpected, mvActual] =
            bothWays(vector<double>(rows * nRHS, 0.0), [&](vector<double>& v, SolveCtx<double>* c) {
              if (c) {
                solver.addMvFrom(*c, p.factor.data(), span, rhs.data() - offset, rows,
                                 v.data() - offset, rows, nRHS, 0.5);
              } else {
                solver.addMvFrom(p.factor.data(), span, rhs.data() - offset, rows,
                                 v.data() - offset, rows, nRHS, 0.5);
              }
            });
        EXPECT_EQ(mvActual, mvExpected) << name << ", addMv from span " << span;

        // full-length vectors for the solves up to the span, and the full solve
        const vector<double> full = randomData<double>(order * nRHS, -1.0, 1.0, span + 7);
        auto [fullExpected, fullActual] =
            bothWays(full, [&](vector<double>& v, SolveCtx<double>* c) {
              if (c) {
                solver.solveLUpTo(*c, p.factor.data(), span, v.data(), order, nRHS);
                solver.solveLtUpTo(*c, p.factor.data(), span, v.data(), order, nRHS);
                solver.solve(*c, p.factor.data(), v.data(), order, nRHS);
              } else {
                solver.solveLUpTo(p.factor.data(), span, v.data(), order, nRHS);
                solver.solveLtUpTo(p.factor.data(), span, v.data(), order, nRHS);
                solver.solve(p.factor.data(), v.data(), order, nRHS);
              }
            });
        EXPECT_EQ(fullActual, fullExpected) << name << ", up to span " << span;
      }
    }
  }
}

// one context per thread, used concurrently, gives the results of a serial run
TEST(SolveContext, OneContextPerThread) {
  Problem p = makeProblem([] { return fastOps(1); }, 5);
  const Solver& solver = *p.solver;
  const int64_t order = solver.order();
  const int nRHS = 2;
  const vector<int64_t> spans = startSpans(solver);
  const int numThreads = 8;

  auto run = [&](SolveCtx<double>& ctx, int t) {
    int64_t span = spans[t % spans.size()];
    vector<double> vec = randomData<double>(order * nRHS, -1.0, 1.0, t);
    for (int rep = 0; rep < 5; rep++) {
      solver.solveLFrom(ctx, p.factor.data(), span, vec.data(), order, nRHS);
      solver.solveLtFrom(ctx, p.factor.data(), span, vec.data(), order, nRHS);
    }
    return vec;
  };

  vector<vector<double>> serial(numThreads), threaded(numThreads);
  SolveCtxPtr<double> serialCtx = solver.createSolveCtx<double>(nRHS, p.factor.data());
  for (int t = 0; t < numThreads; t++) {
    serial[t] = run(*serialCtx, t);
  }
  vector<std::thread> threads;
  for (int t = 0; t < numThreads; t++) {
    threads.emplace_back([&, t] {
      SolveCtxPtr<double> ctx = solver.createSolveCtx<double>(nRHS, p.factor.data());
      threaded[t] = run(*ctx, t);
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(threaded, serial);
}
