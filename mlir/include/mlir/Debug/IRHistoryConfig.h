//===- IRHistoryConfig.h - Configuration for IR History Logging -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DEBUG_IRHISTORYCONFIG_H
#define MLIR_DEBUG_IRHISTORYCONFIG_H

#include <cstdint>
#include <optional>
#include <string>

namespace mlir {
namespace tracing {

class IRHistoryRecorder;

/// Controls the finest Action granularity captured in the IR history log.
enum class IRHistoryGranularity {
  /// Record only pass-level boundaries and net IR changes per pass.
  Pass,
  /// Record passes, rewrite iterations, and dialect conversions.
  Iteration,
  /// Record passes, iterations, conversions, and individual mutating patterns,
  /// folds, and dead-op erasures.
  Pattern,
};

/// Configuration for `IRHistoryRecorder`.
struct IRHistoryConfig {
  /// Destination file path ("-" for stdout). Empty disables recording unless
  /// `externalRecorder` is provided.
  std::string outputPath;

  /// Optional caller-owned recorder to share across multiple MLIRContexts
  /// (e.g., `--split-input-file` chunks). When non-null, `outputPath` is not
  /// reopened.
  IRHistoryRecorder *externalRecorder = nullptr;

  /// Finest action granularity to capture.
  IRHistoryGranularity granularity = IRHistoryGranularity::Pattern;

  /// Emit a full IR keyframe at least once every `keyframeInterval` mutating
  /// frames to bound random-access seek time during replay.
  unsigned keyframeInterval = 48;

  /// Elide dense element attributes larger than this threshold when printing
  /// IR frames. `std::nullopt` disables elision.
  std::optional<int64_t> elideElementsIfLarger = 16;

  /// Emit pass lifecycle records even when a pass did not modify the IR so
  /// timeline views accurately show the full pipeline progression.
  bool includeUnchangedPasses = true;

  /// Preserve SSA value and block names across snapshots so erasing or
  /// inserting earlier operations does not cause cascading renumbering diffs.
  bool stableSSANames = true;

  /// Optional metadata written into the log header.
  std::string toolName = "mlir-opt";
  std::string inputName;
  std::string plannedPipeline;
};

} // namespace tracing
} // namespace mlir

#endif // MLIR_DEBUG_IRHISTORYCONFIG_H
