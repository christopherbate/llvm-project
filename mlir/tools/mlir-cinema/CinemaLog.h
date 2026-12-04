//===- CinemaLog.h - Event Log Loader & Frame Reconstructor -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_CINEMALOG_H
#define MLIR_TOOLS_MLIR_CINEMA_CINEMALOG_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlir::cinema {

struct DiffHunk {
  size_t start = 0;
  size_t delCount = 0;
  std::vector<std::string> insertedLines;
};

struct FocusInfo {
  size_t beforeLine = 1;
  size_t afterLine = 1;
  size_t changedStart = 1;
  size_t changedEnd = 1;
};

struct SourceLoc {
  std::string file;
  int64_t line = 0;
  int64_t col = 0;
  std::string name;

  bool empty() const { return file.empty() && name.empty(); }
  std::string formatShort() const;
};

enum class EventType {
  Initial,
  PassBegin,
  Frame,
};

struct CinemaEvent {
  EventType type = EventType::Frame;
  uint64_t eventId = 0;
  uint64_t actionId = 0;
  uint64_t parentId = 0;
  uint64_t tagIndex = 0;
  bool hasTagIndex = false;
  int depth = 0;
  int64_t tsUs = 0;
  int64_t durationUs = 0;

  std::string tag;
  std::string kind;        // "pass", "pattern", "fold", "dce", "iteration", ...
  std::string name;        // Raw action name
  std::string prettyName;  // Cleaned display name
  std::string detail;
  std::vector<std::string> stack;
  std::string symbol;
  std::string opName;
  std::string scope;
  SourceLoc sourceLoc;

  bool mutated = false;
  uint64_t skippedAttempts = 0;
  FocusInfo focus;

  size_t numLines = 0;
  int64_t lineDelta = 0;
  size_t numOps = 0;
  int64_t opDelta = 0;

  bool isKeyframe = false;
  std::string keyframeIR;
  std::vector<DiffHunk> hunks;

  // Derived index of the pipeline stage this event belongs to (-1 if none).
  int pipelineStageIndex = -1;
  // Index of the most recent state-bearing event at or before this event.
  size_t stateIndex = 0;
};

struct PipelineStage {
  std::string label;        // e.g. "convert-linalg-to-loops"
  std::string passName;     // e.g. "ConvertLinalgToLoopsPass"
  std::string symbol;       // e.g. "@fused_matmul_bias_relu"
  size_t beginEventIdx = 0; // Index in raw events
  size_t endEventIdx = 0;
  bool observed = false;
  uint64_t rewrites = 0;
  int64_t durationUs = 0;
};

enum class ReplayFilter {
  All,       // Show passes, iterations, patterns, folds, DCE
  Iteration, // Show passes, iterations, conversions
  Pass,      // Show pass-level transitions only
};

struct CinemaHeader {
  int version = 1;
  std::string tool = "mlir-opt";
  std::string input;
  std::string pipeline;
  std::string granularity = "pattern";
  unsigned keyframeInterval = 48;
  int64_t startEpochMs = 0;
};

struct CinemaFooter {
  bool present = false;
  bool succeeded = true;
  uint64_t totalEvents = 0;
  uint64_t mutatingFrames = 0;
  uint64_t keyframes = 0;
  uint64_t totalAttempts = 0;
  int64_t durationUs = 0;
};

/// Clean C++ namespace / anonymous-namespace clutter from pattern/pass names.
std::string prettifyActionName(llvm::StringRef raw);

/// Compute minimal line diff hunks (used when synthesizing pass-only diffs).
std::vector<DiffHunk> computeLineDiff(llvm::ArrayRef<std::string> before,
                                      llvm::ArrayRef<std::string> after);

class CinemaLog {
public:
  static llvm::Expected<CinemaLog> loadFromFile(llvm::StringRef path);

  const CinemaHeader &getHeader() const { return header; }
  const CinemaFooter &getFooter() const { return footer; }
  const std::vector<CinemaEvent> &getEvents() const { return events; }
  const std::vector<PipelineStage> &getPipelineStages() const {
    return pipelineStages;
  }

  /// Return the IR lines at raw event index `eventIdx` (reconstructed via the
  /// nearest preceding keyframe and cached).
  const std::vector<std::string> &getLinesAt(size_t eventIdx) const;

  /// Build an ordered list of raw event indices visible under `filter`.
  std::vector<size_t> buildPlaybackTrack(ReplayFilter filter) const;

  /// Return op-count history sampled across events for the telemetry sparkline.
  const std::vector<size_t> &getOpHistory() const { return opHistory; }

private:
  void finalizeMetadata();

  CinemaHeader header;
  CinemaFooter footer;
  std::vector<CinemaEvent> events;
  std::vector<PipelineStage> pipelineStages;
  std::vector<size_t> opHistory;

  // Frame reconstruction cache (raw state event index -> lines).
  mutable std::unordered_map<size_t, std::vector<std::string>> cache;
  mutable std::deque<size_t> cacheOrder;
  static constexpr size_t kMaxCacheEntries = 96;
};

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_CINEMALOG_H
