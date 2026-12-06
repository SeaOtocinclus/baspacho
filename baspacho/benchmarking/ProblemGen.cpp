/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "baspacho/benchmarking/ProblemGen.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

namespace BaSpaCho {

using namespace std;

SparseStructure lowerCsrFromPairs(int64_t n, vector<pair<int64_t, int64_t>>& pairs) {
  for (auto& p : pairs) {
    if (p.first < p.second) swap(p.first, p.second);
  }
  for (int64_t i = 0; i < n; i++) pairs.emplace_back(i, i);
  sort(pairs.begin(), pairs.end());
  pairs.erase(unique(pairs.begin(), pairs.end()), pairs.end());
  SparseStructure ss;
  ss.ptrs.assign(n + 1, 0);
  ss.inds.reserve(pairs.size());
  for (auto& p : pairs) {
    ss.ptrs[p.first + 1]++;
    ss.inds.push_back(p.second);
  }
  for (int64_t i = 0; i < n; i++) ss.ptrs[i + 1] += ss.ptrs[i];
  return ss;
}

string generatorHelp() {
  return R"(Synthetic problems, spec "type:arg:arg...[:key=value...]":
  grid2d:n:bs                 n x n grid, 9-point stencil (2D mesh)
  grid3d:n:bs                 n^3 grid, 27-point stencil (3D mesh)
  torus:n:m[:bs]              n x m grid, periodic in both directions, 9-point stencil
  ring:N:k[:bs]               N vertices on a circle, each connected to the next k (a closed
                              trajectory with a window of k)
  disk:R:S[:bs]               R concentric circles of S vertices, triangulated (polar mesh)
  knn2d:N:k:bs, knn3d:N:k:bs  N random points in the unit square/cube, each connected to its
                              k nearest neighbors (unstructured mesh)
  ba:cams:pts:obs:win:cs      bundle adjustment with locality: cameras on a trajectory (odometry
                              between consecutive ones), each point seen by `obs` cameras within
                              `win` of a random camera; points (size 3) first, cameras (size cs)
  slam:poses:loops:bs         pose graph: 2D random walk on a lattice, odometry chain, up to
                              `loops` loop closures per pose with earlier poses in the same cell
  powerlaw:N:m:bs             Barabasi-Albert preferential attachment, m edges per node
  banded:N:bw:extra:bs        band of half-width bw plus `extra` random long-range edges
  er:N:deg:bs                 Erdos-Renyi, average degree deg
Options (after the arguments, any order; for `ba` they apply to the cameras):
  bs=a-b       size of each vertex uniform in [a, b] (bs=n: all n), instead of the `bs` argument
  near=x       x extra connections per vertex (on average) to a nearby vertex: the end of a
               random walk of 2..rad steps on the graph (eg. loop closures, irregular stencils)
  rad=r        (default 3)
  far=x        x extra connections per vertex (on average) to any vertex
  drop=x       fraction of the connections removed (before adding near/far ones)
  hubs=h       h more vertices, each connected to a fraction `hubfrac` of the others (global
               parameters, eg. calibrations)
  hubfrac=x    (default 0.2)
  seed=s       seed of the random choices (default 12345)
)";
}

namespace {

struct Spec {
  vector<string> args;          // positional, args[0] is the type
  map<string, string> options;  // key=value
  string text;

  int64_t arg(size_t i) const {
    if (i >= args.size()) throw runtime_error("missing argument " + to_string(i) + " in " + text);
    int64_t v = stoll(args[i]);
    if (v <= 0) throw runtime_error("arguments must be positive in " + text);
    return v;
  }
  int64_t argOr(size_t i, int64_t def) const { return i < args.size() ? arg(i) : def; }
  double opt(const string& key, double def) const {
    auto it = options.find(key);
    if (it == options.end()) return def;
    double v = stod(it->second);
    if (!(v >= 0)) throw runtime_error("option " + key + " must be >= 0 in " + text);
    return v;
  }
};

Spec parseSpec(const string& text) {
  static const char* known[] = {"bs", "near", "rad", "far", "drop", "hubs", "hubfrac", "seed"};
  Spec spec;
  spec.text = text;
  stringstream ss(text);
  string t;
  while (getline(ss, t, ':')) {
    size_t eq = t.find('=');
    if (eq == string::npos) {
      if (!spec.options.empty()) throw runtime_error("argument after the options in " + text);
      spec.args.push_back(t);
    } else {
      string key = t.substr(0, eq);
      if (find(begin(known), end(known), key) == end(known)) {
        throw runtime_error("unknown option " + key + " in " + text);
      }
      spec.options[key] = t.substr(eq + 1);
    }
  }
  if (spec.args.empty()) throw runtime_error("empty generator spec");
  return spec;
}

// number of events with the given average: floor(x), plus one with probability frac(x)
template <typename Gen>
int64_t randomCount(double x, Gen& gen) {
  double f = floor(x);
  return (int64_t)f + (uniform_real_distribution<double>(0, 1)(gen) < x - f ? 1 : 0);
}

}  // namespace

BlockProblem generateProblem(const string& text) {
  Spec spec = parseSpec(text);
  auto arg = [&](size_t i) { return spec.arg(i); };
  const string& type = spec.args[0];
  mt19937_64 gen((uint64_t)spec.opt("seed", 12345));
  vector<pair<int64_t, int64_t>> pairs;
  BlockProblem prob;
  prob.name = text;
  int64_t n = 0, bs = 1;  // vertices, and default size of the vertices not in prob.paramSize

  if (type == "grid2d" || type == "torus") {
    bool wrap = type == "torus";
    int64_t nx = arg(1), ny = wrap ? arg(2) : nx;
    bs = wrap ? spec.argOr(3, 1) : arg(2);
    if (wrap && (nx < 3 || ny < 3)) throw runtime_error("torus sizes must be >= 3");
    for (int64_t x = 0; x < nx; x++)
      for (int64_t y = 0; y < ny; y++)
        for (int64_t dx = 0; dx <= 1; dx++)
          for (int64_t dy = -1; dy <= 1; dy++) {
            if (dx == 0 && dy <= 0) continue;
            int64_t X = x + dx, Y = y + dy;
            if (wrap) {
              X %= nx;
              Y = (Y + ny) % ny;
            }
            if (X < nx && Y >= 0 && Y < ny) pairs.emplace_back(X * ny + Y, x * ny + y);
          }
    n = nx * ny;
  } else if (type == "grid3d") {
    int64_t m = arg(1);
    bs = arg(2);
    auto id = [m](int64_t x, int64_t y, int64_t z) { return (x * m + y) * m + z; };
    for (int64_t x = 0; x < m; x++)
      for (int64_t y = 0; y < m; y++)
        for (int64_t z = 0; z < m; z++)
          for (int64_t dx = 0; dx <= 1; dx++)
            for (int64_t dy = -1; dy <= 1; dy++)
              for (int64_t dz = -1; dz <= 1; dz++) {
                int64_t X = x + dx, Y = y + dy, Z = z + dz;
                if ((dx == 0 && (dy < 0 || (dy == 0 && dz <= 0))) || X >= m || Y < 0 || Y >= m ||
                    Z < 0 || Z >= m)
                  continue;
                pairs.emplace_back(id(X, Y, Z), id(x, y, z));
              }
    n = m * m * m;
  } else if (type == "ring") {
    n = arg(1);
    int64_t k = arg(2);
    bs = spec.argOr(3, 1);
    for (int64_t i = 0; i < n; i++)
      for (int64_t d = 1; d <= k && d < n; d++) pairs.emplace_back(i, (i + d) % n);
  } else if (type == "disk") {
    int64_t R = arg(1), S = arg(2);
    bs = spec.argOr(3, 1);
    if (S < 3) throw runtime_error("disk: at least 3 vertices per circle");
    for (int64_t r = 0; r < R; r++)
      for (int64_t s = 0; s < S; s++) {
        pairs.emplace_back(r * S + s, r * S + (s + 1) % S);
        if (r + 1 < R) {
          pairs.emplace_back(r * S + s, (r + 1) * S + s);
          pairs.emplace_back(r * S + s, (r + 1) * S + (s + 1) % S);
        }
      }
    n = R * S;
  } else if (type == "knn2d" || type == "knn3d") {
    int dim = type == "knn2d" ? 2 : 3;
    int64_t N = arg(1), k = arg(2);
    bs = arg(3);
    uniform_real_distribution<double> u(0, 1);
    vector<array<double, 3>> pts(N);
    for (auto& p : pts) p = {u(gen), u(gen), dim == 3 ? u(gen) : 0.0};
    // bucket grid with ~2 points per cell
    int64_t cells = max<int64_t>(1, (int64_t)pow(N / 2.0, 1.0 / dim));
    auto cellOf = [&](double v) { return min<int64_t>(cells - 1, (int64_t)(v * cells)); };
    auto key = [&](int64_t cx, int64_t cy, int64_t cz) { return (cz * cells + cy) * cells + cx; };
    int64_t numCells = dim == 3 ? cells * cells * cells : cells * cells;
    vector<vector<int64_t>> bucket(numCells);
    for (int64_t i = 0; i < N; i++)
      bucket[key(cellOf(pts[i][0]), cellOf(pts[i][1]), dim == 3 ? cellOf(pts[i][2]) : 0)].push_back(
          i);
    for (int64_t i = 0; i < N; i++) {
      int64_t cx = cellOf(pts[i][0]), cy = cellOf(pts[i][1]), cz = dim == 3 ? cellOf(pts[i][2]) : 0;
      vector<pair<double, int64_t>> cand;
      for (int64_t r = 1; (int64_t)cand.size() < k + 1 && r <= cells; r++) {
        cand.clear();
        for (int64_t z = (dim == 3 ? cz - r : 0); z <= (dim == 3 ? cz + r : 0); z++)
          for (int64_t y = cy - r; y <= cy + r; y++)
            for (int64_t x = cx - r; x <= cx + r; x++) {
              if (x < 0 || y < 0 || z < 0 || x >= cells || y >= cells || z >= cells) continue;
              for (int64_t j : bucket[key(x, y, z)]) {
                double d = 0;
                for (int c = 0; c < 3; c++) d += (pts[i][c] - pts[j][c]) * (pts[i][c] - pts[j][c]);
                cand.emplace_back(d, j);
              }
            }
      }
      int64_t m = min<int64_t>(k + 1, cand.size());
      partial_sort(cand.begin(), cand.begin() + m, cand.end());
      for (int64_t q = 0; q < m; q++)
        if (cand[q].second != i) pairs.emplace_back(i, cand[q].second);
    }
    n = N;
  } else if (type == "ba") {
    int64_t cams = arg(1), npts = arg(2), obs = arg(3), win = arg(4);
    bs = arg(5);
    uniform_int_distribution<int64_t> camDist(0, cams - 1), offDist(-win, win);
    for (int64_t p = 0; p < npts; p++) {
      int64_t c0 = camDist(gen);
      for (int64_t o = 0; o < obs; o++) {
        int64_t c = min(cams - 1, max<int64_t>(0, c0 + offDist(gen)));
        pairs.emplace_back(npts + c, p);
      }
    }
    for (int64_t c = 0; c + 1 < cams; c++) pairs.emplace_back(npts + c + 1, npts + c);
    prob.paramSize.assign(npts, 3);
    prob.numElim = npts;
    n = npts + cams;
  } else if (type == "slam") {
    int64_t poses = arg(1), loops = arg(2);
    bs = arg(3);
    uniform_int_distribution<int> dir(0, 3);
    map<pair<int64_t, int64_t>, vector<int64_t>> visits;
    int64_t x = 0, y = 0;
    for (int64_t i = 0; i < poses; i++) {
      if (i > 0) pairs.emplace_back(i, i - 1);
      auto& v = visits[{x, y}];
      int64_t added = 0;
      for (auto it = v.rbegin(); it != v.rend() && added < loops; ++it)
        if (*it < i - 2) pairs.emplace_back(i, *it), added++;
      v.push_back(i);
      int d = dir(gen);
      x += d == 0 ? 1 : d == 1 ? -1 : 0;
      y += d == 2 ? 1 : d == 3 ? -1 : 0;
    }
    n = poses;
  } else if (type == "powerlaw") {
    int64_t N = arg(1), m = arg(2);
    bs = arg(3);
    vector<int64_t> targets;  // nodes repeated by degree
    for (int64_t i = 0; i < N; i++) {
      for (int64_t e = 0; e < m && i > 0; e++) {
        int64_t j = targets.empty()
                        ? 0
                        : targets[uniform_int_distribution<int64_t>(0, targets.size() - 1)(gen)];
        if (j == i) continue;
        pairs.emplace_back(i, j);
        targets.push_back(j);
        targets.push_back(i);
      }
      if (i == 0) targets.push_back(0);
    }
    n = N;
  } else if (type == "banded") {
    int64_t N = arg(1), bw = arg(2), extra = arg(3);
    bs = arg(4);
    for (int64_t i = 0; i < N; i++)
      for (int64_t j = max<int64_t>(0, i - bw); j < i; j++) pairs.emplace_back(i, j);
    uniform_int_distribution<int64_t> nd(0, N - 1);
    for (int64_t e = 0; e < extra; e++) {
      int64_t i = nd(gen), j = nd(gen);
      if (i != j) pairs.emplace_back(i, j);
    }
    n = N;
  } else if (type == "er") {
    int64_t N = arg(1), deg = arg(2);
    bs = arg(3);
    uniform_int_distribution<int64_t> nd(0, N - 1);
    for (int64_t e = 0; e < N * deg / 2; e++) {
      int64_t i = nd(gen), j = nd(gen);
      if (i != j) pairs.emplace_back(i, j);
    }
    n = N;
  } else {
    throw runtime_error("unknown generator " + type + "\n" + generatorHelp());
  }

  // options: they apply to the vertices which are not in the elimination set (eg. BA cameras)
  int64_t first = prob.numElim;
  auto active = [&](const pair<int64_t, int64_t>& p) { return p.first >= first && p.second >= first; };
  uniform_real_distribution<double> unif(0, 1);
  double drop = spec.opt("drop", 0);
  if (drop > 0) {
    pairs.erase(remove_if(pairs.begin(), pairs.end(),
                          [&](const auto& p) { return active(p) && unif(gen) < drop; }),
                pairs.end());
  }
  double nearAvg = spec.opt("near", 0), farAvg = spec.opt("far", 0);
  int64_t rad = max<int64_t>(2, (int64_t)spec.opt("rad", 3));
  if (nearAvg > 0 || farAvg > 0) {
    vector<vector<int64_t>> adj(n - first);
    if (nearAvg > 0) {
      for (auto& p : pairs) {
        if (active(p) && p.first != p.second) {
          adj[p.first - first].push_back(p.second - first);
          adj[p.second - first].push_back(p.first - first);
        }
      }
    }
    uniform_int_distribution<int64_t> anyVertex(first, n - 1);
    for (int64_t i = first; i < n; i++) {
      for (int64_t e = randomCount(nearAvg, gen); e > 0; e--) {
        int64_t steps = uniform_int_distribution<int64_t>(2, rad)(gen), j = i - first;
        for (int64_t s = 0; s < steps && !adj[j].empty(); s++) {
          j = adj[j][uniform_int_distribution<size_t>(0, adj[j].size() - 1)(gen)];
        }
        if (j + first != i) pairs.emplace_back(i, j + first);
      }
      for (int64_t e = randomCount(farAvg, gen); e > 0; e--) {
        int64_t j = anyVertex(gen);
        if (j != i) pairs.emplace_back(i, j);
      }
    }
  }
  int64_t hubs = (int64_t)spec.opt("hubs", 0);
  double hubFrac = spec.opt("hubfrac", 0.2);
  for (int64_t h = 0; h < hubs; h++) {
    for (int64_t i = first; i < n; i++) {
      if (unif(gen) < hubFrac) pairs.emplace_back(n + h, i);
    }
  }
  n += hubs;

  // sizes
  int64_t bsLo = bs, bsHi = bs;
  auto bsIt = spec.options.find("bs");
  if (bsIt != spec.options.end()) {
    const string& v = bsIt->second;
    size_t dash = v.find('-');
    bsLo = stoll(v.substr(0, dash));
    bsHi = dash == string::npos ? bsLo : stoll(v.substr(dash + 1));
    if (bsLo < 1 || bsHi < bsLo) throw runtime_error("bad bs option in " + text);
  }
  uniform_int_distribution<int64_t> sizeDist(bsLo, bsHi);
  while ((int64_t)prob.paramSize.size() < n) {
    prob.paramSize.push_back(bsLo == bsHi ? bsLo : sizeDist(gen));
  }
  prob.ss = lowerCsrFromPairs(n, pairs);
  return prob;
}

vector<string> randomSuite(int64_t count, uint64_t seed, double scale) {
  mt19937_64 gen(seed);
  auto ri = [&](int64_t lo, int64_t hi) { return uniform_int_distribution<int64_t>(lo, hi)(gen); };
  auto rf = [&](double lo, double hi) { return uniform_real_distribution<double>(lo, hi)(gen); };
  // sizes: log-uniform in [lo, hi] scaled, `dim` the dimension the count grows with
  auto rsize = [&](double lo, double hi, double dim) {
    double s = pow(scale, 1.0 / dim);
    return max<int64_t>(3, (int64_t)llround(exp(rf(log(lo), log(hi))) * s));
  };
  auto num = [](double x) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.3g", x);
    return string(buf);
  };
  auto blockSizes = [&]() -> string {
    int64_t c = ri(0, 9);
    if (c < 6) return "bs=1-12";  // any size
    if (c < 8) {                  // a narrower range of sizes
      int64_t lo = ri(1, 9);
      return "bs=" + to_string(lo) + "-" + to_string(ri(lo + 1, 12));
    }
    static const int64_t fixed[] = {1, 2, 3, 6};
    return "bs=" + to_string(fixed[ri(0, 3)]);
  };
  vector<string> specs;
  for (int64_t i = 0; i < count; i++) {
    string s;
    switch (i % 13) {
      case 0:  // structured 2D mesh, some irregular connections
        s = "grid2d:" + to_string(rsize(80, 350, 2)) + ":1";
        if (ri(0, 1)) s += ":near=" + num(rf(0.02, 0.3)) + ":rad=" + to_string(ri(2, 4));
        break;
      case 1:  // unstructured 2D mesh
        s = "knn2d:" + to_string(rsize(1e4, 1.2e5, 1)) + ":" + to_string(ri(4, 8)) + ":1";
        break;
      case 2:  // structured 3D mesh
        s = "grid3d:" + to_string(rsize(9, 20, 3)) + ":1";
        if (ri(0, 2) == 0) s += ":drop=" + num(rf(0.1, 0.5));
        break;
      case 3:  // unstructured 3D mesh
        s = "knn3d:" + to_string(rsize(3e3, 1.5e4, 1)) + ":" + to_string(ri(5, 10)) + ":1";
        break;
      case 4:  // closed trajectory with loop closures to nearby poses, few to any pose
        s = "ring:" + to_string(rsize(2e4, 2e5, 1)) + ":" + to_string(ri(1, 4)) +
            ":near=" + num(rf(0.05, 0.5)) + ":rad=" + to_string(ri(3, 30));
        if (ri(0, 1)) s += ":far=" + num(rf(1e-4, 2e-3));
        break;
      case 5: {  // open trajectory with a sliding window, some long-range constraints
        int64_t N = rsize(2e4, 2e5, 1);
        s = "banded:" + to_string(N) + ":" + to_string(ri(2, 10)) + ":" +
            to_string(ri(1, max<int64_t>(2, N / 500))) + ":1";
      } break;
      case 6:  // polar mesh
        s = "disk:" + to_string(rsize(30, 150, 2)) + ":" + to_string(rsize(100, 500, 2));
        if (ri(0, 1)) s += ":near=" + num(rf(0.02, 0.2));
        break;
      case 7: {  // small world: a ring with connections to any vertex
        int64_t N = rsize(3e3, 2e4, 1);
        s = "ring:" + to_string(N) + ":" + to_string(ri(1, 3)) +
            ":far=" + num(rf(50.0, 600.0) / N);
      } break;
      case 8: {  // bundle adjustment with locality
        int64_t cams = rsize(200, 2000, 1);
        s = "ba:" + to_string(cams) + ":" + to_string(cams * ri(20, 100)) + ":" +
            to_string(ri(3, 8)) + ":" + to_string(ri(5, 40)) + ":" + to_string(ri(6, 12));
        if (ri(0, 1)) s += ":near=" + num(rf(0.1, 1.0)) + ":rad=" + to_string(ri(3, 20));
        specs.push_back(s + ":seed=" + to_string(ri(1, 1000000)));
        continue;  // (the cameras have the same size)
      }
      case 9:  // a mesh or a trajectory with global parameters
        s = ri(0, 1) ? "grid2d:" + to_string(rsize(60, 250, 2)) + ":1"
                     : "ring:" + to_string(rsize(1e4, 1e5, 1)) + ":" + to_string(ri(1, 3)) +
                           ":near=" + num(rf(0.05, 0.3)) + ":rad=" + to_string(ri(3, 15));
        s += ":hubs=" + to_string(ri(1, 4)) + ":hubfrac=" + num(rf(0.05, 0.6));
        break;
      case 10:  // pose graph on a lattice
        s = "slam:" + to_string(rsize(2e4, 2e5, 1)) + ":" + to_string(ri(1, 4)) + ":1";
        break;
      case 11:  // periodic mesh
        s = "torus:" + to_string(rsize(60, 250, 2)) + ":" + to_string(rsize(60, 250, 2));
        break;
      default:  // scale-free graph
        s = "powerlaw:" + to_string(rsize(4e3, 2e4, 1)) + ":" + to_string(ri(2, 3)) + ":1";
        break;
    }
    specs.push_back(s + ":" + blockSizes() + ":seed=" + to_string(ri(1, 1000000)));
  }
  return specs;
}

void saveProblem(const BlockProblem& prob, const string& path) {
  FILE* f = fopen(path.c_str(), "w");
  if (!f) throw runtime_error("cannot write " + path);
  int64_t n = prob.paramSize.size();
  fprintf(f, "%%%%BaSpaChoBlockProblem\n%lld %lld %lld\n", (long long)n, (long long)prob.numElim,
          (long long)(prob.ss.inds.size() - n));
  for (int64_t i = 0; i < n; i++) {
    fprintf(f, "%lld%c", (long long)prob.paramSize[i], i % 32 == 31 || i + 1 == n ? '\n' : ' ');
  }
  for (int64_t i = 0; i < n; i++) {
    for (int64_t k = prob.ss.ptrs[i]; k < prob.ss.ptrs[i + 1]; k++) {
      if (prob.ss.inds[k] != i) {
        fprintf(f, "%lld %lld\n", (long long)i, (long long)prob.ss.inds[k]);
      }
    }
  }
  fclose(f);
}

BlockProblem loadProblem(const string& path) {
  ifstream in(path);
  if (!in) throw runtime_error("cannot open " + path);
  string header;
  getline(in, header);
  if (header.rfind("%%BaSpaChoBlockProblem", 0) != 0) {
    throw runtime_error(path + ": not a BaSpaCho block problem");
  }
  int64_t n, numElim, numPairs;
  in >> n >> numElim >> numPairs;
  if (!in || n <= 0 || numElim < 0 || numElim > n || numPairs < 0) {
    throw runtime_error(path + ": bad header");
  }
  BlockProblem prob;
  prob.name = path;
  prob.numElim = numElim;
  prob.paramSize.resize(n);
  for (auto& s : prob.paramSize) {
    in >> s;
    if (!in || s <= 0) throw runtime_error(path + ": bad sizes");
  }
  vector<pair<int64_t, int64_t>> pairs(numPairs);
  for (auto& p : pairs) {
    in >> p.first >> p.second;
    if (!in || p.first < 0 || p.first >= n || p.second < 0 || p.second >= n) {
      throw runtime_error(path + ": bad pair");
    }
  }
  prob.ss = lowerCsrFromPairs(n, pairs);
  return prob;
}

}  // end namespace BaSpaCho
