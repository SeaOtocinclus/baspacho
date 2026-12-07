/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"
#include "baspacho/tests/FactorCheckedTestUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

using MatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;

// a grid with a sparse elimination set in front, its dense inverse, and its factor
struct Problem {
  SolverPtr solver;
  vector<double> factor;
  MatrixXd inverse;
};

static Problem makeProblem(const std::function<OpsPtr()>& genOps, int64_t seed) {
  auto gen = SparseMatGenerator::genGrid(8, 8, 0.8, 2, seed);
  gen.addSchurSet(60, 0.05);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, seed);
  SolverPtr solver = createSolver({}, paramSize, ss, {0, 60});
  vector<int64_t> elimRanges = solver->sparseEliminationRanges();
  vector<int64_t> permutation = solver->paramToSpan();
  Problem p;
  p.solver.reset(new Solver(CoalescedBlockMatrixSkel(solver->skel()), std::move(elimRanges),
                            std::move(permutation), genOps()));
  const CoalescedBlockMatrixSkel& skel = p.solver->skel();
  p.factor = randomData<double>(skel.dataSize(), -1.0, 1.0, seed + 1);
  skel.damp(p.factor, 0.0, double(p.solver->order()) * 1.5);
  MatrixXd dense = skel.densify(p.factor);
  p.inverse = dense.selfadjointView<Eigen::Lower>().llt().solve(
      MatrixXd::Identity(dense.rows(), dense.cols()));
  p.solver->factor(p.factor.data());
  return p;
}

// requests: start spans at lump boundaries (sorted, with repeats), and the column of the identity
// placed in each (a row of the start lump)
struct Requests {
  vector<int64_t> startSpans;
  vector<int64_t> identityRows;
};

static Requests makeRequests(const Solver& solver, int64_t firstLump, int64_t num, int64_t seed) {
  const CoalescedBlockMatrixSkel& skel = solver.skel();
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int64_t> lumpDis(firstLump, skel.numLumps() - 1);
  vector<int64_t> lumps(num);
  for (auto& l : lumps) {
    l = lumpDis(gen);
  }
  lumps.push_back(skel.numLumps() - 1);
  lumps.push_back(firstLump);
  lumps.push_back(firstLump);
  sort(lumps.begin(), lumps.end());
  Requests r;
  for (int64_t l : lumps) {
    r.startSpans.push_back(skel.lumpToSpan[l]);
    int64_t lumpSize = skel.lumpStart[l + 1] - skel.lumpStart[l];
    r.identityRows.push_back(skel.lumpStart[l] + gen() % lumpSize);
  }
  return r;
}

static const vector<pair<string, std::function<OpsPtr()>>> kBackends = {
    {"fast", [] { return fastOps(4); }},
    {"fast_1thread", [] { return fastOps(1); }},
    {"ref", [] { return simpleOps(); }},
};

// L then Lt from each column's span gives that column of the inverse, from that span on; rows
// before each column's start (NaN sentinels) are neither read nor written
TEST(PartialSolveMany, MatchesDenseInverse) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& [name, genOps] : kBackends) {
    Problem p = makeProblem(genOps, 3);
    const Solver& solver = *p.solver;
    const int64_t order = solver.order();
    // from lump 0: starts in the sparse elimination set too
    Requests r = makeRequests(solver, 0, 25, 5);
    const int nRHS = r.startSpans.size();
    MatrixXd mat = MatrixXd::Zero(order, nRHS);
    for (int j = 0; j < nRHS; j++) {
      mat.col(j).head(solver.spanVectorOffset(r.startSpans[j])).setConstant(nan);
      mat(r.identityRows[j], j) = 1.0;
    }
    SolveCtxPtr<double> ctx = solver.createSolveCtx<double>(nRHS, p.factor.data());
    solver.solveLFromMany(*ctx, p.factor.data(), r.startSpans.data(), mat.data(), order, nRHS);
    solver.solveLtFromMany(*ctx, p.factor.data(), r.startSpans.data(), mat.data(), order, nRHS);

    for (int j = 0; j < nRHS; j++) {
      int64_t offset = solver.spanVectorOffset(r.startSpans[j]);
      EXPECT_TRUE(mat.col(j).head(offset).array().isNaN().all()) << name << ", column " << j;
      Eigen::VectorXd expected = p.inverse.col(r.identityRows[j]).tail(order - offset);
      Eigen::VectorXd actual = mat.col(j).tail(order - offset);
      EXPECT_LT((actual - expected).lpNorm<Eigen::Infinity>(),
                1e-10 * expected.lpNorm<Eigen::Infinity>())
          << name << ", column " << j << " from span " << r.startSpans[j];
    }
  }
}

// same results as one `solveLFrom` + `solveLtFrom` per group of columns sharing a start (starts
// after the sparse elimination set, where those are supported)
TEST(PartialSolveMany, MatchesPartialSolvesPerStart) {
  for (const auto& [name, genOps] : kBackends) {
    Problem p = makeProblem(genOps, 7);
    const Solver& solver = *p.solver;
    const int64_t order = solver.order();
    Requests r = makeRequests(solver, solver.sparseEliminationRanges().back(), 30, 11);
    const int nRHS = r.startSpans.size();
    MatrixXd rhs = MatrixXd::Zero(order, nRHS);
    for (int j = 0; j < nRHS; j++) {
      int64_t offset = solver.spanVectorOffset(r.startSpans[j]);
      rhs.col(j).tail(order - offset) = Eigen::VectorXd::Random(order - offset);
    }

    MatrixXd batched = rhs;
    SolveCtxPtr<double> ctx = solver.createSolveCtx<double>(nRHS, p.factor.data());
    solver.solveLFromMany(*ctx, p.factor.data(), r.startSpans.data(), batched.data(), order, nRHS);
    solver.solveLtFromMany(*ctx, p.factor.data(), r.startSpans.data(), batched.data(), order, nRHS);

    MatrixXd perStart = rhs;
    for (int j = 0; j < nRHS;) {
      int jEnd = j;
      while (jEnd < nRHS && r.startSpans[jEnd] == r.startSpans[j]) {
        jEnd++;
      }
      solver.solveLFrom(p.factor.data(), r.startSpans[j], perStart.col(j).data(), order, jEnd - j);
      solver.solveLtFrom(p.factor.data(), r.startSpans[j], perStart.col(j).data(), order, jEnd - j);
      j = jEnd;
    }
    EXPECT_LT((batched - perStart).lpNorm<Eigen::Infinity>(),
              1e-12 * perStart.lpNorm<Eigen::Infinity>())
        << name;
  }
}

// bit-identical for any number of threads of the backend, and for a reused context
TEST(PartialSolveMany, SameForAnyNumThreads) {
  vector<MatrixXd> results;
  for (int numThreads : {1, 3, 8}) {
    Problem p = makeProblem([=] { return fastOps(numThreads); }, 13);
    const Solver& solver = *p.solver;
    const int64_t order = solver.order();
    Requests r = makeRequests(solver, 0, 40, 17);
    const int nRHS = r.startSpans.size();
    SolveCtxPtr<double> ctx = solver.createSolveCtx<double>(nRHS, p.factor.data());
    for (int rep = 0; rep < 2; rep++) {
      MatrixXd mat = MatrixXd::Zero(order, nRHS);
      for (int j = 0; j < nRHS; j++) {
        mat(r.identityRows[j], j) = 1.0;
      }
      solver.solveLFromMany(*ctx, p.factor.data(), r.startSpans.data(), mat.data(), order, nRHS);
      solver.solveLtFromMany(*ctx, p.factor.data(), r.startSpans.data(), mat.data(), order, nRHS);
      results.push_back(mat);
    }
  }
  for (size_t i = 1; i < results.size(); i++) {
    EXPECT_EQ(results[i], results[0]) << "run " << i;
  }
}

// After `factorChecked`, the parameters set aside are solved as zero, as in `solve`: every column
// is the solution, from its start, of the system where they are held fixed. The reference is the
// dense factor, with an identity block in place of the (zero) diagonal block of each of them.
TEST(PartialSolveMany, SetAsideParamsSolvedAsZero) {
  using namespace factor_checked_test;
  for (const auto& [name, genOps] : kBackends) {
    SolverPtr solverPtr = makeSolver(genOps, 3);
    const Solver& solver = *solverPtr;
    const CoalescedBlockMatrixSkel& skel = solver.skel();
    const int64_t order = solver.order();
    const int64_t elimEnd = sparseElimEndSpan(solver);
    ASSERT_EQ(elimEnd, 60);
    ASSERT_GT(skel.numSpans(), elimEnd);
    const vector<int64_t> setAside = {5, 20, elimEnd - 1};
    vector<double> factor = randomSpdData<double>(skel, 5);
    spoilDiagBlock(skel, factor, setAside[0], ZeroBlock);
    spoilDiagBlock(skel, factor, setAside[1], NegativeBlock);
    spoilDiagBlock(skel, factor, setAside[2], NaNBlock);
    FactorReport report = solver.factorChecked(factor.data());
    ASSERT_EQ(report.setAsideParams, paramsOfSpans(solver, setAside)) << name;
    ASSERT_LT(report.failedLump, 0) << name;

    MatrixXd denseL = skel.densify(factor).triangularView<Eigen::Lower>();
    for (int64_t span : setAside) {
      int64_t start = skel.spanStart[span], size = skel.spanStart[span + 1] - start;
      ASSERT_TRUE(denseL.middleCols(start, size).isZero(0.0)) << name;
      denseL.block(start, start, size, size).setIdentity();
    }

    // starts before, at, between and after the parameters set aside, and in the dense part
    const vector<int64_t> startSpans = {0, 0, 5, 10, 20, 21, 40, elimEnd - 1, elimEnd, elimEnd};
    const int nRHS = startSpans.size();
    MatrixXd rhs = MatrixXd::Zero(order, nRHS);
    MatrixXd expected = MatrixXd::Zero(order, nRHS);
    for (int j = 0; j < nRHS; j++) {
      int64_t offset = solver.spanVectorOffset(startSpans[j]);
      rhs.col(j).tail(order - offset).setRandom();
      Eigen::VectorXd x = rhs.col(j).tail(order - offset);
      for (int64_t span : setAside) {
        if (span >= startSpans[j]) {
          x.segment(skel.spanStart[span] - offset, skel.spanStart[span + 1] - skel.spanStart[span])
              .setZero();
        }
      }
      auto trailingL = denseL.bottomRightCorner(order - offset, order - offset);
      trailingL.triangularView<Eigen::Lower>().solveInPlace(x);
      trailingL.triangularView<Eigen::Lower>().adjoint().solveInPlace(x);
      expected.col(j).tail(order - offset) = x;
    }

    MatrixXd batched = rhs;
    SolveCtxPtr<double> ctx = solver.createSolveCtx<double>(nRHS, factor.data());
    solver.solveLFromMany(*ctx, factor.data(), startSpans.data(), batched.data(), order, nRHS);
    solver.solveLtFromMany(*ctx, factor.data(), startSpans.data(), batched.data(), order, nRHS);
    ASSERT_TRUE(batched.allFinite()) << name;
    for (int j = 0; j < nRHS; j++) {
      EXPECT_LT((batched.col(j) - expected.col(j)).norm(), 1e-10 * expected.col(j).norm())
          << name << ", column " << j << " from span " << startSpans[j];
      for (int64_t span : setAside) {
        if (span >= startSpans[j]) {
          int64_t start = skel.spanStart[span], size = skel.spanStart[span + 1] - start;
          EXPECT_TRUE(batched.col(j).segment(start, size).isZero(0.0))
              << name << ", column " << j << ", span " << span;
        }
      }
    }

    // the columns from the first span: as `solve`
    MatrixXd solved = rhs.leftCols(2);
    solver.solve(factor.data(), solved.data(), order, 2);
    EXPECT_LT((batched.leftCols(2) - solved).norm(), 1e-10 * solved.norm()) << name;
  }
}

// A context which does not restrict its right-hand sides, as the ones of the GPU backends: only
// what the fallback of the batched solves asks to it is implemented.
struct UnrestrictedSolveCtx : SolveCtx<double> {
  [[noreturn]] static void unused() { throw std::runtime_error("not expected to be called"); }
  virtual void sparseElimSolveL(const SymElimCtx&, const double*, int64_t, int64_t, double*,
                                int64_t) override {
    unused();
  }
  virtual void sparseElimSolveLt(const SymElimCtx&, const double*, int64_t, int64_t, double*,
                                 int64_t) override {
    unused();
  }
  virtual void symm(const double*, int64_t, int64_t, const double*, int64_t, int64_t, double*,
                    int64_t, double) override {
    unused();
  }
  virtual void solveL(const double*, int64_t, int64_t, double*, int64_t, int64_t) override {
    unused();
  }
  virtual void gemv(const double*, int64_t, int64_t, int64_t, const double*, int64_t, int64_t,
                    double) override {
    unused();
  }
  virtual void assembleVec(int64_t, int64_t, double*, int64_t) override { unused(); }
  virtual void solveLt(const double*, int64_t, int64_t, double*, int64_t, int64_t) override {
    unused();
  }
  virtual void gemvT(const double*, int64_t, int64_t, int64_t, double*, int64_t, int64_t,
                     double) override {
    unused();
  }
  virtual void assembleVecT(const double*, int64_t, int64_t, int64_t) override { unused(); }
};

// with a context which cannot restrict its right-hand sides (GPU backends) the columns are solved
// by groups with the same start: same results, for the starts `solveLFrom` supports
TEST(PartialSolveMany, SameWithoutRestriction) {
  for (const auto& [name, genOps] : kBackends) {
    Problem p = makeProblem(genOps, 19);
    const Solver& solver = *p.solver;
    const int64_t order = solver.order();
    Requests r = makeRequests(solver, solver.sparseEliminationRanges().back(), 20, 23);
    // also from the first span (the start of the sparse elimination range)
    r.startSpans.insert(r.startSpans.begin(), 2, 0);
    const int nRHS = r.startSpans.size();
    MatrixXd rhs = MatrixXd::Zero(order, nRHS);
    for (int j = 0; j < nRHS; j++) {
      int64_t offset = solver.spanVectorOffset(r.startSpans[j]);
      rhs.col(j).tail(order - offset).setRandom();
    }

    MatrixXd batched = rhs;
    SolveCtxPtr<double> ctx = solver.createSolveCtx<double>(nRHS, p.factor.data());
    solver.solveLFromMany(*ctx, p.factor.data(), r.startSpans.data(), batched.data(), order, nRHS);
    solver.solveLtFromMany(*ctx, p.factor.data(), r.startSpans.data(), batched.data(), order, nRHS);

    MatrixXd grouped = rhs;
    UnrestrictedSolveCtx plainCtx;
    plainCtx.numRHS = nRHS;
    solver.solveLFromMany(plainCtx, p.factor.data(), r.startSpans.data(), grouped.data(), order,
                          nRHS);
    solver.solveLtFromMany(plainCtx, p.factor.data(), r.startSpans.data(), grouped.data(), order,
                           nRHS);
    ASSERT_TRUE(batched.allFinite()) << name;
    EXPECT_LT((grouped - batched).lpNorm<Eigen::Infinity>(),
              1e-12 * batched.lpNorm<Eigen::Infinity>())
        << name;
  }
}
