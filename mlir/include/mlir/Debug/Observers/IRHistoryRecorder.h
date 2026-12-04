//===- IRHistoryRecorder.h - IR History Event Log Observer ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines an ExecutionContext::Observer that records MLIR compilation actions
// and incremental IR state transitions to a streaming JSON Lines event log
// consumable by visualizers, analytics scripts, and debugging tools.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DEBUG_OBSERVERS_IRHISTORYRECORDER_H
#define MLIR_DEBUG_OBSERVERS_IRHISTORYRECORDER_H

#include "mlir/Debug/ExecutionContext.h"
#include "mlir/Debug/IRHistoryConfig.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/OperationSupport.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace llvm {
class raw_ostream;
} // namespace llvm

namespace mlir {
namespace tracing {

/// A single line-level edit hunk transforming a prior line array into a newer
/// one: replace `delCount` lines starting at 0-based index `start` with
/// `insertedLines`.
struct IRHistoryDiffHunk {
  size_t start = 0;
  size_t delCount = 0;
  std::vector<std::string> insertedLines;
};

/// Compute minimal line-level edit hunks transforming `before` into `after`.
std::vector<IRHistoryDiffHunk>
computeIRHistoryLineDiff(llvm::ArrayRef<std::string> before,
                         llvm::ArrayRef<std::string> after);

/// Apply `hunks` to `lines` in place. Exposed for verification and testing.
void applyIRHistoryLineDiff(std::vector<std::string> &lines,
                            llvm::ArrayRef<IRHistoryDiffHunk> hunks);

/// ExecutionContext observer that records MLIR actions and incremental IR
/// states (keyframes + line diffs + AsmState focus locations + source
/// provenance) into a JSON Lines event log.
class IRHistoryRecorder : public ExecutionContext::Observer {
public:
  IRHistoryRecorder(llvm::raw_ostream &os, IRHistoryConfig config = {});
  ~IRHistoryRecorder() override;

  /// Update optional header metadata before the first event is emitted.
  void setPlannedPipeline(llvm::StringRef pipeline);
  void setInputName(llvm::StringRef inputName);
  void setToolName(llvm::StringRef toolName);

  /// Reset cached snapshot/fingerprint pointers between independent modules
  /// (e.g., `--split-input-file` chunks sharing one recorder).
  void resetScopeState();

  /// Flush the footer record and finalize the stream. Idempotent; also invoked
  /// automatically by the destructor.
  void finalize(bool succeeded = true);

  void beforeExecute(const ActionActiveStack *action, Breakpoint *breakpoint,
                     bool willExecute) override;
  void afterExecute(const ActionActiveStack *action) override;

private:
  struct SourceLocationInfo {
    std::string file;
    unsigned line = 0;
    unsigned col = 0;
    std::string name;

    bool empty() const { return file.empty() && name.empty(); }
  };

  struct AnchorPathEntry {
    std::string opName;
    std::string symbol;
  };

  struct ActiveFrame {
    uint64_t actionId = 0;
    uint64_t parentId = 0;
    uint64_t tagIndex = 0;
    int depth = 0;
    std::chrono::steady_clock::time_point startTime;
    Operation *rootOp = nullptr;
    Operation *passAnchorOp = nullptr;
    Operation *isolatedAnchor = nullptr;
    std::string tag;
    std::string kind;
    std::string displayName;
    std::string detail;
    std::string symbol;
    std::string opName;
    SourceLocationInfo sourceLoc;
    SmallVector<AnchorPathEntry, 4> anchorPath;
    SmallVector<std::string, 6> stackNames;
    unsigned beforeLine = 0;
    uint64_t skippedAttempts = 0;
    uint64_t childPatternCount = 0;
    std::string firstChildPattern;
    bool isPass = false;
    bool isAdaptor = false;
    bool shouldCapture = false;
    bool deferredInsideConversion = false;
  };

  void ensureHeaderWrittenLocked();
  void ensureInitialSnapshotLocked(Operation *snapshotOp,
                                   llvm::StringRef scopeSymbol);
  void emitPassBeginLocked(const ActiveFrame &frame, uint64_t tid,
                           int64_t tsUs);
  bool captureSnapshotLocked(Operation *snapshotOp, std::string &outText,
                             std::vector<std::string> &outLines,
                             AsmState::LocationMap &outLocMap);
  Operation *chooseSnapshotOpLocked(const ActiveFrame &frame,
                                    std::string &outScopeSymbol);
  bool shouldCaptureKind(llvm::StringRef kind) const;

  llvm::raw_ostream &os;
  IRHistoryConfig config;
  std::chrono::steady_clock::time_point startTime;

  std::mutex mutex;
  bool headerWritten = false;
  bool initialWritten = false;
  bool finalized = false;
  bool warnedMultithreading = false;

  uint64_t nextActionId = 1;
  uint64_t nextEventId = 0;
  uint64_t mutatingFrames = 0;
  uint64_t keyframes = 0;
  uint64_t totalAttempts = 0;
  unsigned framesSinceKeyframe = 0;

  llvm::StringMap<uint64_t> tagDispatchCounts;

  Operation *lastSnapshotOp = nullptr;
  std::string lastScopeSymbol;
  llvm::DenseMap<Operation *, OperationFingerPrint> scopeFingerprints;
  std::vector<std::string> lastLines;
  size_t lastOpCount = 0;
  AsmState::LocationMap lastLocationMap;
  AsmState::PersistentNameMap persistentNames;

  llvm::DenseMap<uint64_t, SmallVector<ActiveFrame, 8>> activeStacks;
};

} // namespace tracing
} // namespace mlir

#endif // MLIR_DEBUG_OBSERVERS_IRHISTORYRECORDER_H
