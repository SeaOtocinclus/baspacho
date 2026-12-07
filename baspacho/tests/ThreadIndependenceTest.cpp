/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <map>
#include <set>
#include <string>
#include "baspacho/baspacho/Solver.h"
#include "baspacho/testing/TestingMatGen.h"
#include "baspacho/testing/TestingUtils.h"

using namespace BaSpaCho;
using namespace ::BaSpaCho::testing_utils;
using namespace std;

// Settings::threadIndependentResults: a solver created with it gives the same bits for any number
// of threads, in the analysis, in the factorization and in every solve and product

namespace {

struct Results {
  vector<int64_t> lumpToSpan, paramToSpan;
  map<string, vector<double>> values;  // by operation
  bool fragmentedOps;                  // one span per lump: the one-RHS ops are the fragmented ones
};

// analysis, factorizations, solves and products with the given settings
Results evaluate(const Settings& settings, const vector<int64_t>& paramSize,
                 const SparseStructure& ss, const vector<int64_t>& elimRanges) {
  SolverPtr solver = createSolver(settings, paramSize, ss, elimRanges);
  const CoalescedBlockMatrixSkel& skel = solver->skel();
  Results r;
  r.lumpToSpan = skel.lumpToSpan;
  r.paramToSpan = solver->paramToSpan();
  r.fragmentedOps = skel.numSpans() == skel.numLumps();

  int64_t order = skel.order();
  vector<double> orig = randomData<double>(skel.dataSize(), -1.0, 1.0, 9);
  skel.damp(orig, 0.0, 30.0 * order / skel.numSpans());
  // partial operations: from the end of the sparse elimination, or from a third of the lumps
  int64_t from = skel.lumpToSpan[solver->sparseEliminationRanges().empty()
                                     ? skel.numLumps() / 3
                                     : solver->sparseEliminationRanges().back()];
  // (without the fill of the whole factor, only the partial factorization is possible)
  bool fullFactor = settings.addFillPolicy == AddFillComplete;
  vector<double> factor = orig, partial = orig;
  if (fullFactor) {
    solver->factor(factor.data());
    r.values["factor"] = factor;
  }
  solver->factorUpTo(partial.data(), from);
  r.values["factorUpTo"] = partial;

  for (int nRHS : {1, 3}) {
    const vector<double> rhs = randomData<double>(order * nRHS, -1.0, 1.0, 49 + nRHS);
    auto run = [&](const string& name, const std::function<void(double*)>& op) {
      vector<double> v = rhs;
      op(v.data());
      r.values[name + "_" + to_string(nRHS) + "rhs"] = v;
    };
    if (fullFactor) {
      run("solve", [&](double* v) { solver->solve(factor.data(), v, order, nRHS); });
      run("solveL", [&](double* v) { solver->solveL(factor.data(), v, order, nRHS); });
      run("solveLt", [&](double* v) { solver->solveLt(factor.data(), v, order, nRHS); });
      run("solveLFrom",
          [&](double* v) { solver->solveLFrom(factor.data(), from, v, order, nRHS); });
      run("solveLtFrom",
          [&](double* v) { solver->solveLtFrom(factor.data(), from, v, order, nRHS); });
    }
    run("solveLUpTo", [&](double* v) { solver->solveLUpTo(partial.data(), from, v, order, nRHS); });
    run("solveLtUpTo",
        [&](double* v) { solver->solveLtUpTo(partial.data(), from, v, order, nRHS); });
    run("addMvFrom", [&](double* v) {
      solver->addMvFrom(partial.data(), from, rhs.data(), order, v, order, nRHS, 1.5);
    });
  }
  return r;
}

// the operations whose results differ (in any bit) between `a` and `b`
string differences(const Results& a, const Results& b) {
  string diffs;
  if (a.lumpToSpan != b.lumpToSpan) {
    diffs += " lumps";
  }
  if (a.paramToSpan != b.paramToSpan) {
    diffs += " permutation";
  }
  for (const auto& [name, value] : a.values) {
    if (value != b.values.at(name)) {  // (the values are finite: equal means the same bits)
      diffs += " " + name;
    }
  }
  return diffs;
}

void checkSameForAnyNumThreads(const vector<int64_t>& paramSize, const SparseStructure& ss,
                               const vector<int64_t>& elimRanges, bool expectFragmentedOps,
                               AddFillPolicy addFillPolicy = AddFillComplete) {
  Settings settings;
  settings.backend = BackendFast;
  settings.addFillPolicy = addFillPolicy;
  settings.threadIndependentResults = true;
  settings.numThreads = 1;
  const Results reference = evaluate(settings, paramSize, ss, elimRanges);
  ASSERT_EQ(reference.fragmentedOps, expectFragmentedOps);
  for (const auto& [name, value] : reference.values) {
    ASSERT_TRUE(Eigen::Map<const Eigen::VectorXd>(value.data(), value.size()).allFinite()) << name;
  }
  // (the default computation model is another one above 4 threads)
  for (int numThreads : {2, 4, 5, 16}) {
    settings.numThreads = numThreads;
    EXPECT_EQ(differences(evaluate(settings, paramSize, ss, elimRanges), reference), "")
        << "numThreads = " << numThreads;
  }
}

// points and cameras of a bundle adjustment
void bundleAdjustmentLike(int64_t numPoints, int64_t numCams, vector<int64_t>& paramSize,
                          SparseStructure& ss) {
  int64_t n = numPoints + numCams;
  vector<set<int64_t>> columns(n);
  for (int64_t i = 0; i < n; i++) {
    columns[i].insert(i);
  }
  for (int64_t p = 0; p < numPoints; p++) {
    for (int64_t k = 0; k < 3; k++) {
      columns[p].insert(numPoints + (p * (2 * k + 1) + k) % numCams);
    }
  }
  for (int64_t c = 0; c < numCams; c++) {
    for (int64_t d = c + 1; d < numCams; d += 1 + c % 3) {
      columns[numPoints + c].insert(numPoints + d);
    }
  }
  ss = columnsToCscStruct(columns).transpose();
  paramSize.assign(n, 3);
  fill(paramSize.begin() + numPoints, paramSize.end(), 6);
}

}  // namespace

// points eliminated by sparse elimination (with threads, when there are), cameras in merged lumps
TEST(ThreadIndependence, BundleAdjustmentLike) {
  int64_t numPoints = 20000, numCams = 60;
  vector<int64_t> paramSize;
  SparseStructure ss;
  bundleAdjustmentLike(numPoints, numCams, paramSize, ss);
  checkSameForAnyNumThreads(paramSize, ss, {0, numPoints}, /* expectFragmentedOps = */ false);
}

// no sparse elimination, many merged lumps
TEST(ThreadIndependence, Grid) {
  auto gen = SparseMatGenerator::genGrid(70, 70, 1.0, 1, 7);
  SparseStructure ss = columnsToCscStruct(gen.columns).transpose();
  vector<int64_t> paramSize = randomVec(ss.ptrs.size() - 1, 2, 5, 3);
  checkSameForAnyNumThreads(paramSize, ss, {}, /* expectFragmentedOps = */ false);
}

// the setting of an iterative solver on the cameras, preconditioned by the elimination of the
// points: only the fill of that elimination is added, and the cameras stay one per lump. Then the
// product with one right-hand side is the fragmented one, which has a serial version summing in
// another order (used with one thread without the setting)
TEST(ThreadIndependence, PartialFactorOneParameterPerLump) {
  int64_t numPoints = 3000, numCams = 300;
  vector<int64_t> paramSize;
  SparseStructure ss;
  bundleAdjustmentLike(numPoints, numCams, paramSize, ss);
  checkSameForAnyNumThreads(paramSize, ss, {0, numPoints}, /* expectFragmentedOps = */ true,
                            AddFillForGivenElims);
}
