//===- Director.h - Cinematic Pacing & Transition Choreography --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_DIRECTOR_H
#define MLIR_TOOLS_MLIR_CINEMA_DIRECTOR_H

#include "Camera.h"
#include "CinemaLog.h"
#include <cstddef>
#include <string>
#include <vector>

namespace mlir::cinema {

enum class BeatPhase {
  Establish, // Initial IR or steady state
  PassCard,  // Brief cinematic chapter intro on pass_begin
  Focus,     // Beat 1: lock camera on target lines, illuminate glow
  Morph,     // Beat 2: unified in-place delete fade + insert wipe
  Settle,    // Beat 3: glow smoothly cools into full syntax highlighting
};

enum class LineRole : uint8_t {
  Normal,
  Focused,
  Deleted,
  Inserted,
};

struct DisplayLine {
  std::string text;
  size_t lineNumber = 0; // 1-based line number (0 for ghost deleted lines)
  LineRole role = LineRole::Normal;
  float glow = 0.0f;       // 0..1 highlight intensity
  float revealFrac = 1.0f; // 0..1 horizontal wipe progress for inserted lines
};

struct TransitionSnapshot {
  BeatPhase phase = BeatPhase::Establish;
  float beatProgress = 0.0f; // 0..1 within current track event
  float globalTime = 0.0f;   // Elapsed wall time for subtle pulse effects
  size_t trackIdx = 0;
  size_t trackSize = 0;
  size_t rawEventIdx = 0;

  std::vector<DisplayLine> lines;
  size_t focusStart = 0; // 0-based index in `lines`
  size_t focusEnd = 0;

  // Counters up to current track position
  uint64_t totalRewritesSoFar = 0;
  uint64_t patternsSoFar = 0;
  uint64_t foldsSoFar = 0;
  uint64_t dceSoFar = 0;
};

/// Orchestrates playback timing, adaptive burst pacing, 3-beat mutation
/// choreography, and spring camera targeting.
class Director {
public:
  Director(const CinemaLog &log, ReplayFilter filter, float speed = 1.0f,
           bool autoplay = true, bool loop = false);

  void setFilter(ReplayFilter filter);
  ReplayFilter getFilter() const { return filter; }

  void setSpeed(float s);
  float getSpeed() const { return speed; }

  void togglePlay();
  void setPlaying(bool p);
  bool isPlaying() const { return playing; }
  bool isFinished() const { return finished; }

  void stepForward();
  void stepBackward();
  void jumpNextPass();
  void jumpPrevPass();
  void jumpToTrackIndex(size_t idx, bool snapCamera = false);
  void restart();

  /// Manually scroll the camera (overrides auto-framing until the next step or
  /// playback resume).
  void scrollCamera(float dy, float dx, size_t totalLines, size_t viewHeight);

  SpringCamera &getCamera() { return camera; }
  const SpringCamera &getCamera() const { return camera; }

  /// Advance playback and camera physics by `dt` seconds.
  void tick(float dt, size_t viewHeight);

  /// Deterministically position the current track step at `progress` in [0, 1)
  /// without advancing to the next track index, and settle the camera onto the
  /// active focus range (used by `--render-frame`).
  void seekBeat(float progress, size_t viewHeight);

  /// Build the current interpolated frame for the renderer.
  TransitionSnapshot buildSnapshot(size_t viewHeight) const;

  const std::vector<size_t> &getTrack() const { return track; }
  size_t getTrackIndex() const { return trackIdx; }

private:
  void rebuildTrack(size_t preserveRawEvent);
  void prepareCurrentStep();
  void setInspectionBeat();
  float computeBeatDuration() const;

  const CinemaLog &log;
  ReplayFilter filter;
  std::vector<size_t> track;

  size_t trackIdx = 0;
  float beatElapsed = 0.0f;
  float beatDuration = 0.8f;
  float globalTime = 0.0f;
  float speed = 1.0f;
  bool playing = true;
  bool loop = false;
  bool finished = false;
  bool inspectionView = false;
  bool manualScrollOverride = false;
  bool forceFrameNextTick = false;

  // Cached before/after state & hunks for the active track step.
  std::vector<std::string> stepBeforeLines;
  std::vector<std::string> stepAfterLines;
  std::vector<DiffHunk> stepHunks;
  bool stepHasMutation = false;

  SpringCamera camera;
};

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_DIRECTOR_H
