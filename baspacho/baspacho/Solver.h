/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <memory>
#include <unordered_set>
#include "baspacho/baspacho/CoalescedBlockMatrix.h"
#include "baspacho/baspacho/FactorTimeEstimate.h"
#include "baspacho/baspacho/MatOps.h"
#include "baspacho/baspacho/SparseStructure.h"

namespace BaSpaCho {

/**
 * Options of `Solver::selectedInverse`.
 */
struct SelectedInverseOptions {
  // Accumulate the products with the inverse in double-word arithmetic (double-double for double
  // data, float-float for float), storing the inverse as hi + lo parts while computing it. Plain
  // arithmetic reads the rounded entries of the inverse, and an entry that is the small remainder
  // of large correlated ones (tight parameters coupled to loosely determined ones) loses digits;
  // compensated accumulation recovers them, at about 4x the time and one more scalar per entry.
  bool compensated = false;

  // If not empty, only the lumps needed for the blocks of these parameters (user indices) are
  // computed: their lumps and all their ancestors in the elimination tree.
  std::vector<int64_t> targetParams;

  // threads used, results are bit-identical for any value
  int numThreads = 16;

  // Lumps at least this wide form L_JJ^-1 and their diagonal block of the inverse in place, in the
  // output, instead of in w x w temporaries (four of them in compensated mode): 9.8 GB each for a
  // lump 35,000 wide. Narrower lumps keep the temporaries, whose kernels have fewer synchronization
  // points. The choice depends only on the lump, so results stay bit-identical for any number of
  // threads; the two kernels round differently.
  int64_t inPlaceMinWidth = 2048;
};

/**
 * Statistics of `Solver::selectedInverse`.
 */
struct SelectedInverseStats {
  int64_t numLumps = 0;              // lumps (supernodes) in the factor
  int64_t numLumpsInverted = 0;      // lumps computed (the ancestor closure of the targets)
  int64_t numLevels = 0;             // dependency levels the computed lumps were scheduled in
  int64_t numLargeLumps = 0;         // lumps whose tiles were spread over the threads
  int64_t maxRowsBelowDiagonal = 0;  // largest block of rows below a computed lump's diagonal
};

/**
 * @brief Class solver represents a symbolic decomposition with the operations required to
 * operate on (externally allocated) numeric matrix/vector data.
 *
 * You will never have to create a Solver class yourself, use the createSolver function below,
 * which performs the symbolic analysis in order to create a proper factor, computing a param
 * reordering, and adding required fill to the reordered sparse structure.
 *
 * Note that this is a low-level interface, and does not provide reordering of numeric data,
 * and all solve functions assume internal ordering. This might not be required when solving
 * eg. see optimizer example.
 *
 * The provided parameters are called `spans` in the factor, so for convenience and clarity
 * we say that the reordering maps the user parameter index to the internal span index:
 *   spanIndex = reord[spanIndex].
 */
class Solver {
 public:
  // constructor, from RAW factor skeleton (do not call directly, use createSolver)
  Solver(CoalescedBlockMatrixSkel&& factorSkel, std::vector<int64_t>&& sparseElimRanges,
         std::vector<int64_t>&& permutation, OpsPtr&& ops, int64_t canFactorUpTo = -1);

  // time of the factorization estimated by a computation model (no data allocated)
  FactorTimeEstimate estimatedFactorTime(const ComputationModel& model) const;

  // return a (permuted) accessor to access factor's block (re-ordering is auto-applied)
  PermutedCoalescedAccessor accessor() const {
    PermutedCoalescedAccessor retv;
    retv.init(factorSkel.accessor(), permutation.data());
    return retv;
  }

  // return an accessor to be used by an on-device kernel (if supported by backend)
  PermutedCoalescedAccessor deviceAccessor() const { return symCtx->deviceAccessor(); }

  // enable stat collection (default: disabled)
  void enableStats(bool enabled = true);

  // print some statistics about timings
  void printStats() const;

  // reset statistics
  void resetStats();

  // factor the data stored in the factor
  template <typename T>
  void factor(T* data, bool verbose = false) const;

  // solve in place with LLt (vector must be permuted)
  template <typename T>
  void solve(const T* matData, T* vecData, int64_t stride, int nRHS) const;

  // solve in place with L (vector must be permuted)
  template <typename T>
  void solveL(const T* matData, T* vecData, int64_t stride, int nRHS) const;

  // solve in place with Lt (vector must be permuted)
  template <typename T>
  void solveLt(const T* matData, T* vecData, int64_t stride, int nRHS) const;

  // apply partial factor, up to a given span
  template <typename T>
  void factorUpTo(T* data, int64_t spanIndex, bool verbose = false) const;

  /**
   * Reusable context for solve operations with `nRHS` right-hand sides (`data` is only used to
   * find the batch size of batched types). It holds the temporary buffers of the solve, allocated
   * on first use, sized to the range of the factor actually solved (the largest block of rows
   * below a diagonal block in that range), and kept for later calls. Every solve function below
   * has an overload taking a context as first argument; the overloads without one create a
   * temporary context. A context must not be used by two threads at the same time.
   */
  template <typename T>
  SolveCtxPtr<T> createSolveCtx(int nRHS, const T* data) const {
    return symCtx->createSolveCtx<T>(nRHS, data);
  }

  template <typename T>
  void solve(SolveCtx<T>& slvCtx, const T* matData, T* vecData, int64_t stride, int nRHS) const;

  template <typename T>
  void solveL(SolveCtx<T>& slvCtx, const T* matData, T* vecData, int64_t stride, int nRHS) const;

  template <typename T>
  void solveLt(SolveCtx<T>& slvCtx, const T* matData, T* vecData, int64_t stride, int nRHS) const;

  template <typename T>
  void solveLUpTo(SolveCtx<T>& slvCtx, const T* data, int64_t spanIndex, T* vecData, int64_t stride,
                  int nRHS) const;

  template <typename T>
  void solveLtUpTo(SolveCtx<T>& slvCtx, const T* data, int64_t spanIndex, T* vecData,
                   int64_t stride, int nRHS) const;

  template <typename T>
  void solveLFrom(SolveCtx<T>& slvCtx, const T* data, int64_t spanIndex, T* vecData, int64_t stride,
                  int nRHS) const;

  template <typename T>
  void solveLtFrom(SolveCtx<T>& slvCtx, const T* data, int64_t spanIndex, T* vecData,
                   int64_t stride, int nRHS) const;

  /**
   * Batched partial solves: column `j` of the `nRHS` columns of `vecData` (column-major, leading
   * dimension `stride`) is solved as by `solveLFrom(startSpans[j])` (resp. `solveLtFrom`) for that
   * column alone, in one pass over the factor for all columns. Start spans must be at the start of
   * a lump (they may be in a sparse elimination range) and non-decreasing. Rows of column `j`
   * before `spanVectorOffset(startSpans[j])` are neither read nor written. Solving L, then Lt, from
   * the span of an identity column gives the rows of the matching column of the inverse from that
   * span. The context must have been created with `nRHS` right-hand sides.
   */
  template <typename T>
  void solveLFromMany(SolveCtx<T>& slvCtx, const T* matData, const int64_t* startSpans, T* vecData,
                      int64_t stride, int nRHS) const;

  template <typename T>
  void solveLtFromMany(SolveCtx<T>& slvCtx, const T* matData, const int64_t* startSpans, T* vecData,
                       int64_t stride, int nRHS) const;

  template <typename T>
  void addMvFrom(SolveCtx<T>& slvCtx, const T* matData, int64_t spanIndex, const T* inVecData,
                 int64_t inStride, T* outVecData, int64_t outStride, int nRHS,
                 BaseType<T> alpha = 1.0) const;

  // apply partial solve (lower triangular), up to a given span
  template <typename T>
  void solveLUpTo(const T* data, int64_t spanIndex, T* vecData, int64_t stride, int nRHS) const;

  // apply partial solve (lower triangular), up to a given span
  template <typename T>
  void solveLtUpTo(const T* data, int64_t spanIndex, T* vecData, int64_t stride, int nRHS) const;

  // outVec += M * inVec, applying M's bottom right corner from `spanIndex`
  template <typename T>
  void addMvFrom(const T* matData, int64_t spanIndex, const T* inVecData, int64_t inStride,
                 T* outVecData, int64_t outStride, int nRHS, BaseType<T> alpha = 1.0) const;

  // apply pseudo-factor ( /= diagBlockLt where diagBlockLt has Lt factors of diagonal blocks)
  template <typename T>
  void pseudoFactorFrom(T* data, int64_t spanIndex, bool verbose = false) const;

  // factor from given spanIndex, only uses factor data from spanMatrixOffset(spanInedex)
  template <typename T>
  void factorFrom(T* data, int64_t spanIndex, bool verbose = false) const;

  // factor from given spanIndex, only uses factor data from spanMatrixOffset(spanInedex), and
  // vector data from spanVectorOffset(spanIndex)
  template <typename T>
  void solveLFrom(const T* data, int64_t spanIndex, T* vecData, int64_t stride, int nRHS) const;

  // factor from given spanIndex, only uses factor data from spanMatrixOffset(spanInedex), and
  // vector data from spanVectorOffset(spanIndex)
  template <typename T>
  void solveLtFrom(const T* data, int64_t spanIndex, T* vecData, int64_t stride, int nRHS) const;

  /**
   * Selected inverse (Takahashi / Erisman-Tinney): computes the entries of inv(A) on the sparsity
   * pattern of the factor L, A = L * L^T, from the factor left by `factor` in `factorData`. The
   * result is stored in `sigmaData` in the layout of the factor, so `accessor()` reads its blocks
   * (`isInFactorPattern` tells which blocks are available). `sigmaData` may be `factorData`
   * (in place), or point to a separate buffer indexed like the factor data: only entries from
   * `spanMatrixOffset(lumpToSpan[spanToLump[s]])` are read and written, where `s` is the smallest
   * target span (all entries without targets), so the buffer may be allocated from there.
   *
   * Lumps are processed by levels of the elimination tree (a lump only reads the lumps of its
   * rows below the diagonal), and every entry is computed by one task with a fixed summation
   * order, so the result is bit-identical for any number of threads. Requires a factor with full
   * fill (`canFactorUpToSpan() == skel().numSpans()`) and CPU data.
   */
  template <typename T>
  SelectedInverseStats selectedInverse(const T* factorData, T* sigmaData,
                                       const SelectedInverseOptions& options = {}) const;

  // whether the blocks (paramA, paramB) and (paramB, paramA) are in the pattern of the factor
  bool isInFactorPattern(int64_t paramA, int64_t paramB) const;

  // order of the factor
  int64_t order() const { return factorSkel.order(); }

  // storge data size
  int64_t dataSize() const { return factorSkel.dataSize(); }

  // returns the upper span index limit for proper factorization (if the factor doesn't have fill
  // for full factorization this might not include all parameters)
  int64_t canFactorUpToSpan() const { return canFactorUpTo; }

  // offset of span vector data
  int64_t spanVectorOffset(int64_t spanIndex) const {
    return factorSkel.spanVectorOffset(spanIndex);
  }

  // offset of span matrix data
  int64_t spanMatrixOffset(int64_t spanIndex) const {
    return factorSkel.spanMatrixOffset(spanIndex);
  }

  // return sparse structure of the factor
  const CoalescedBlockMatrixSkel& skel() const { return factorSkel; }

  // return the (span/lump) ranges set to undergo sparse elimination
  const std::vector<int64_t>& sparseEliminationRanges() const { return sparseElimRanges; }

  // return the reordering applied to parameters (i's position is perm[i] in the factor)
  const std::vector<int64_t>& paramToSpan() const { return permutation; }

  // TESTING: return
  SymbolicCtx& internalSymbolicContext() { return *symCtx; }

  SymElimCtx& internalGetElimCtx(size_t i) {
    BASPACHO_CHECK_LT(i, elimCtxs.size());
    return *elimCtxs[i];
  }

 private:
  void initElimination();

  int64_t boardElimTempSize(int64_t lump, int64_t boardIndexInSN) const;

  template <typename T>
  void factorLump(NumericCtx<T>& numCtx, T* data, int64_t lump) const;

  template <typename T>
  void eliminateBoard(NumericCtx<T>& numCtx, T* data, int64_t ptr) const;

  template <typename T>
  void internalFactorRange(T* data, int64_t startSpanIndex, int64_t endSpanIndex,
                           bool verbose = false) const;

  // checks batched start spans, and returns the per-column start lumps
  std::vector<int64_t> startLumpsOfMany(const int64_t* startSpans, int nRHS) const;

  // largest number of rows below the diagonal block of the lumps in [lumpBegin, lumpEnd)
  int64_t maxRowsBelowDiag(int64_t lumpBegin, int64_t lumpEnd) const;

  template <typename T>
  void internalSolveLRange(SolveCtx<T>& slvCtx, const T* data, int64_t startSpanIndex,
                           int64_t endSpanIndex, T* vecData, int64_t stride, int nRHS) const;

  template <typename T>
  void internalSolveLtRange(SolveCtx<T>& slvCtx, const T* data, int64_t startSpanIndex,
                            int64_t endSpanIndex, T* vecData, int64_t stride, int nRHS) const;

  CoalescedBlockMatrixSkel factorSkel;
  std::vector<int64_t> sparseElimRanges;
  std::vector<int64_t> permutation;  // *on indices*: v'[p[i]] = v[i];
  int64_t canFactorUpTo;

  OpsPtr ops;
  SymbolicCtxPtr symCtx;
  std::vector<SymElimCtxPtr> elimCtxs;
  std::vector<int64_t> startElimRowPtr;
  int64_t maxElimTempSize;
  std::vector<int64_t> rowsBelowDiag;         // per lump
  std::vector<int64_t> maxRowsBelowDiagUpTo;  // max over lumps < l
  std::vector<int64_t> maxRowsBelowDiagFrom;  // max over lumps >= l
};

using SolverPtr = std::unique_ptr<Solver>;

/**
 * The backend type selectes the engine that will be used for numerical operations. Note that
 * device (Cuda/Metal) engines will expect memory allocated on the device, and will crash when
 * provided data on the CPU. Ref/Blas engines in the other hand will only work with CPU data.
 **/
enum BackendType {
  BackendRef,    // reference implementation, not recommended
  BackendFast,   // CPU with BLAS (recommended for CPU)
  BackendCuda,   // NVIDIA GPU with cuBLAS (float and double)
  BackendMetal,  // Apple Metal GPU backend (macOS, float only)
  BackendAuto,   // Automatically select best available backend
};

/**
 * @brief Detect the best available backend for the current system.
 *
 * Priority order:
 * 1. CUDA (if compiled with BASPACHO_USE_CUBLAS and GPU available)
 * 2. Metal (if compiled with BASPACHO_USE_METAL and a Metal device is available)
 * 3. Fast (CPU with BLAS, always available)
 *
 * @return BackendType The detected best backend (never returns BackendAuto or BackendRef)
 */
BackendType detectBestBackend();

/**
 * Policy on fill adding to sparse matrix structure. Note that this controls the factor's sparse
 * structure, and therefore if the solver will support total/partial factor
 **/
enum AddFillPolicy {
  AddFillComplete,       // add fill for complete factoring, reorder
  AddFillForAutoElims,   // add fill for give+auto elim-ranges, reorder
  AddFillForGivenElims,  // fill for elimination of elim ranges, no reorder
  AddFillNone,           // no fill added, no reorder
};

// forward def, represent the computation model to tune for
struct ComputationModel;

// symbolic analysis, see Settings::analysis
enum AnalysisMode {
  AnalysisAuto,     // Fast on the CPU backends, Exact on the GPU backends
  AnalysisFast,     // column counts, small supernodes, merges optimized with the computation model
  AnalysisExact,    // (previous analysis) full structure of the factor, greedy merges
  AnalysisRelaxed,  // column counts and relaxed amalgamation only (no computation model)
};

// the computation model used when Settings::computationModel is not set: the one fitted on the
// backend, and for BackendFast with one thread (numThreads <= 4) or 16 threads (see
// ComputationModel.cpp, doc/analysis.md)
const ComputationModel& defaultComputationModel(BackendType backend, int numThreads);

/**
 * Settings for `createSolver` function below (symbolic analysis of a sparse block matrix).
 */
struct Settings {
  bool findSparseEliminationRanges = true;
  int numThreads = 16;
  BackendType backend = BackendFast;
  AddFillPolicy addFillPolicy = AddFillComplete;
  // estimates of the time of the dense operations, driving the analysis; when not set,
  // defaultComputationModel(backend, numThreads)
  const ComputationModel* computationModel = nullptr;
  // Symbolic analysis: how the parameters are merged into supernodes (lumps), see
  // doc/analysis.md.
  // * Fast: the elimination tree and the column counts of the factor (O(nnz(A))) give the
  //   fundamental supernodes (capped in size) and the relaxed supernodes; from each, merges are
  //   made by steepest descent on the factorization time estimated by `computationModel` (with
  //   the exact cost of the operations issued by `factor`), and the better result is kept. The
  //   model must have non-negative coefficients (ComputationModel::isNonNegative).
  // * Exact: the previous analysis, which computes the structure of the factor and merges
  //   greedily on an estimate of the merge's effect on the two nodes.
  // * Relaxed: as Fast without the model, merging by the fraction of explicit zeros only.
  // * Auto: Fast on the CPU backends; Exact on the GPU backends (on CUDA Fast gives the same
  //   factorization times with a slower analysis, on Metal it is not validated on hardware) and
  //   when `computationModel` has negative coefficients (as the defaults of previous versions).
  // Measured on a Ryzen 7 3700X (72 problems, geometric means relative to Exact with the default
  // model of the previous versions), the factorization takes 0.90x the time with one thread and
  // 0.83x with 16 (Fast), 0.93x and 0.92x (Exact), 0.92x and 1.00x (Relaxed); the analysis 0.98x
  // and 1.11x (Fast), 0.55x (Relaxed). The gains depend on the model matching the machine and
  // the number of threads: see doc/analysis.md for how to fit one.
  AnalysisMode analysis = AnalysisAuto;
  // Elimination order of the parameters after the sparse elimination ranges, used instead of the
  // fill-reducing (AMD) order when non-empty: entry k is the parameter eliminated k-th, counted
  // from the end of the ranges (a permutation of 0..n-1, n the number of those parameters). For
  // problems whose structure is known a priori, as a band from a trajectory ordered in time. The
  // elimination tree may still reorder within the order's freedom (a postorder, which adds no
  // fill), and `elimLastIds` still go last. Not allowed with AddFillNone and
  // AddFillForGivenElims, which do not reorder.
  std::vector<int64_t> bottomPermutation;
};

/**
 * @brief Create a Solver object, performing symbolic analysis, reordering and creating solver
 * with a factor where proper fill has been added to allow full or partial factorization.
 *
 * @param settings settings as explained above
 * @param paramSizes vector with size of the n-th parameter block
 * @param ss a csr structure (ptrs/inds) representing the *blocks*, lower half: row i lists the
 * column blocks j <= i (diagonal blocks included). Required when using sparse elimination ranges
 * or a fill policy different from AddFillComplete.
 * @param sparseElimRanges [a_0 = 0, a_1, ..., a_n] where [a_i,a_{i+1}) will be treated as a
 * sparse elimination range (each a set of parameters which are pairwise independent)
 * @param elimLastIds ids to be kept at the very end in reordering, allowing partial factor
 * that will eliminate all other parameters. Must all be after sparse elimination ranges. If
 * non-empty then the settings.addFillPolicy MUST be AddFillComplete (there is no point in
 * having this set if it's not possible to eliminate up to there).
 * @return SolverPtr
 */
SolverPtr createSolver(const Settings& settings, const std::vector<int64_t>& paramSizes,
                       const SparseStructure& ss, const std::vector<int64_t>& sparseElimRanges = {},
                       const std::unordered_set<int64_t>& elimLastIds = {});

}  // end namespace BaSpaCho
