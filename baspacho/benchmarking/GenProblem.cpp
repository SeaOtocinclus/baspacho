/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Generates synthetic block-sparse problems (see generatorHelp in ProblemGen.cpp): one from a
// spec, or the specs of a random suite of problems resembling real ones. The problems are written
// as text files (InitBench -blk), the specs can also be given directly to InitBench -gen.
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "baspacho/benchmarking/ProblemGen.h"

using namespace BaSpaCho;
using namespace std;

static void help() {
  cout << "GenProblem -gen spec [-out file.blk]       one problem (its statistics, and the file)\n"
       << "GenProblem -suite n [-seed s] [-scale x] [-outdir dir]\n"
       << "                                           the specs of n random problems, one per\n"
       << "                                           line (and their files in dir); -scale\n"
       << "                                           multiplies the number of parameters\n\n"
       << generatorHelp();
}

static void describe(const BlockProblem& p) {
  int64_t n = p.paramSize.size(), order = 0, minSize = p.paramSize[0], maxSize = 0;
  for (int64_t s : p.paramSize) {
    order += s;
    minSize = min(minSize, s);
    maxSize = max(maxSize, s);
  }
  int64_t offDiag = (int64_t)p.ss.inds.size() - n, maxDeg = 0;
  vector<int64_t> deg(n, 0);
  for (int64_t i = 0; i < n; i++) {
    for (int64_t k = p.ss.ptrs[i]; k < p.ss.ptrs[i + 1]; k++) {
      if (p.ss.inds[k] != i) deg[i]++, deg[p.ss.inds[k]]++;
    }
  }
  for (int64_t d : deg) maxDeg = max(maxDeg, d);
  fprintf(stderr,
          "# %s: %lld vertices (sizes %lld-%lld, %lld in the elimination set), order %lld, "
          "%lld connections (average degree %.2f, max %lld)\n",
          p.name.c_str(), (long long)n, (long long)minSize, (long long)maxSize,
          (long long)p.numElim, (long long)order, (long long)offDiag, 2.0 * offDiag / n,
          (long long)maxDeg);
}

int main(int argc, char* argv[]) {
  try {
    string spec, out, outDir;
    int64_t suite = 0;
    uint64_t seed = 1;
    double scale = 1.0;
    for (int i = 1; i < argc; i++) {
      string a = argv[i];
      auto next = [&]() -> string {
        if (i + 1 >= argc) throw runtime_error("missing value for " + a);
        return argv[++i];
      };
      if (a == "-gen")
        spec = next();
      else if (a == "-out")
        out = next();
      else if (a == "-suite")
        suite = stoll(next());
      else if (a == "-seed")
        seed = stoull(next());
      else if (a == "-scale")
        scale = stod(next());
      else if (a == "-outdir")
        outDir = next();
      else {
        help();
        return a == "-h" ? 0 : 1;
      }
    }
    if (!spec.empty()) {
      BlockProblem p = generateProblem(spec);
      describe(p);
      if (!out.empty()) saveProblem(p, out);
    } else if (suite > 0) {
      int64_t index = 0;
      for (const string& s : randomSuite(suite, seed, scale)) {
        printf("%s\n", s.c_str());
        fflush(stdout);
        if (!outDir.empty()) {
          BlockProblem p = generateProblem(s);
          describe(p);
          char name[64];
          snprintf(name, sizeof(name), "/gen%03lld.blk", (long long)index);
          saveProblem(p, outDir + name);
        }
        index++;
      }
    } else {
      help();
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
