/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "baspacho/baspacho/SparseStructure.h"

namespace BaSpaCho {

// a block-sparse symmetric problem: the sizes of the parameters and the blocks of the matrix
struct BlockProblem {
  std::string name;
  std::vector<int64_t> paramSize;
  SparseStructure ss;   // lower-half CSR of blocks, diagonal included
  int64_t numElim = 0;  // if >0, the first numElim params form an independent set (eg. BA points)
};

// builds the lower csr from (unordered, possibly duplicated, any-triangle) pairs
SparseStructure lowerCsrFromPairs(int64_t n, std::vector<std::pair<int64_t, int64_t>>& pairs);

// Synthetic problem from a spec "type:arg:arg...[:key=value...]", see generatorHelp()
BlockProblem generateProblem(const std::string& spec);

// description of the generators and of their options
std::string generatorHelp();

// `count` random specs of problems resembling real ones (meshes, trajectories with loop closures,
// bundle adjustment, problems with global parameters...), with random shapes, amounts of random
// connections and block sizes. `scale` multiplies the number of parameters
std::vector<std::string> randomSuite(int64_t count, uint64_t seed, double scale = 1.0);

// text file: "%%BaSpaChoBlockProblem", "n numElim numPairs", the n sizes, the pairs "i j" (i > j)
void saveProblem(const BlockProblem& prob, const std::string& path);
BlockProblem loadProblem(const std::string& path);

}  // end namespace BaSpaCho
