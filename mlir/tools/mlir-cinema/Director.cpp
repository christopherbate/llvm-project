//===- Director.cpp - Cinematic Pacing & Transition Choreography ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Director.h"
#include <algorithm>
#include <cmath>

using namespace mlir::cinema;

static float easeOutCubic(float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  float u = 1.0f - t;
  return 1.0f - u * u * u;
}

Director::Director(const CinemaLog &log, ReplayFilter filter, float speed,
                   bool autoplay, bool loop)
    : log(log), filter(filter), speed(std::clamp(speed, 0.1f, 32.0f)),
      playing(autoplay), loop(loop) {
  rebuildTrack(0);
}

void Director::setFilter(ReplayFilter newFilter) {
  if (filter == newFilter)
    return;
  size_t curRaw = track.empty() ? 0 : track[trackIdx];
  filter = newFilter;
  rebuildTrack(curRaw);
}

void Director::setSpeed(float s) { speed = std::clamp(s, 0.1f, 32.0f); }

void Director::togglePlay() { setPlaying(!playing); }

void Director::setPlaying(bool p) {
  playing = p;
  if (playing) {
    inspectionView = false;
    manualScrollOverride = false;
  }
}

void Director::setInspectionBeat() {
  inspectionView = true;
  manualScrollOverride = false;
  forceFrameNextTick = true;
  if (track.empty()) {
    beatElapsed = 0.0f;
    return;
  }
  const CinemaEvent &ev = log.getEvents()[track[trackIdx]];
  if (ev.type == EventType::PassBegin)
    beatElapsed = 0.50f * beatDuration;
  else if (stepHasMutation)
    beatElapsed = 0.52f * beatDuration;
  else
    beatElapsed = 0.0f;
}

void Director::scrollCamera(float dy, float dx, size_t totalLines,
                            size_t viewHeight) {
  manualScrollOverride = true;
  camera.nudgeTarget(dy, dx, totalLines, viewHeight);
}

void Director::rebuildTrack(size_t preserveRawEvent) {
  track = log.buildPlaybackTrack(filter);
  if (track.empty()) {
    trackIdx = 0;
    return;
  }
  auto it = std::lower_bound(track.begin(), track.end(), preserveRawEvent);
  if (it == track.end())
    trackIdx = track.size() - 1;
  else
    trackIdx = static_cast<size_t>(it - track.begin());
  beatElapsed = 0.0f;
  finished = false;
  prepareCurrentStep();
  if (!playing)
    setInspectionBeat();
}

float Director::computeBeatDuration() const {
  if (trackIdx >= track.size())
    return 0.5f;
  const auto &events = log.getEvents();
  const CinemaEvent &ev = events[track[trackIdx]];

  if (ev.type == EventType::Initial)
    return 0.90f;

  if (ev.type == EventType::PassBegin) {
    bool hasRewrites =
        ev.pipelineStageIndex >= 0 &&
        log.getPipelineStages()[ev.pipelineStageIndex].rewrites > 0;
    return hasRewrites ? 0.55f : 0.22f;
  }

  if (!stepHasMutation)
    return 0.20f;

  // Measure edit magnitude from active hunks.
  size_t magnitude = 0;
  for (const DiffHunk &h : stepHunks)
    magnitude += h.delCount + h.insertedLines.size();

  // Detect consecutive burst of small fine-grained rewrites around `trackIdx`
  // so long sequences of tiny folds accelerate smoothly into montage cadence.
  size_t burstLen = 1;
  if (ev.kind == "pattern" || ev.kind == "fold" || ev.kind == "dce") {
    for (size_t j = trackIdx; j > 0 && burstLen < 12; --j) {
      const CinemaEvent &prev = events[track[j - 1]];
      if (prev.type == EventType::Frame && prev.mutated &&
          (prev.kind == "pattern" || prev.kind == "fold" || prev.kind == "dce"))
        ++burstLen;
      else
        break;
    }
    for (size_t j = trackIdx + 1; j < track.size() && burstLen < 16; ++j) {
      const CinemaEvent &next = events[track[j]];
      if (next.type == EventType::Frame && next.mutated &&
          (next.kind == "pattern" || next.kind == "fold" || next.kind == "dce"))
        ++burstLen;
      else
        break;
    }
  }

  float base = 0.85f;
  if (magnitude >= 24 || ev.kind == "conversion")
    base = 1.45f;
  else if (magnitude >= 10 || ev.kind == "pass")
    base = 1.15f;
  else if (magnitude >= 4)
    base = 0.85f;
  else
    base = 0.62f;

  // Montage speed-up for small bursts.
  if (magnitude <= 4 && burstLen >= 4) {
    float factor = std::max(0.45f, 1.0f - 0.055f * static_cast<float>(burstLen));
    base *= factor;
  }
  return std::clamp(base, 0.24f, 1.80f);
}

void Director::prepareCurrentStep() {
  stepBeforeLines.clear();
  stepAfterLines.clear();
  stepHunks.clear();
  stepHasMutation = false;

  if (track.empty())
    return;

  size_t rawIdx = track[trackIdx];
  const CinemaEvent &ev = log.getEvents()[rawIdx];

  size_t prevRawIdx = (trackIdx > 0) ? track[trackIdx - 1] : 0;
  const CinemaEvent &prevEv = log.getEvents()[prevRawIdx];
  stepBeforeLines = log.getLinesAt(prevRawIdx);
  stepAfterLines = log.getLinesAt(rawIdx);

  // Avoid synthesizing a cross-function morph when multi-threaded scoped logs
  // switch from one isolated operation scope to another.
  bool crossScopeSwitch =
      (!ev.scope.empty() || !prevEv.scope.empty()) && ev.scope != prevEv.scope;

  if (ev.type == EventType::Frame && !crossScopeSwitch) {
    if (filter == ReplayFilter::All && ev.mutated && !ev.hunks.empty() &&
        prevEv.stateIndex + 1 == ev.stateIndex) {
      stepHunks = ev.hunks;
      stepHasMutation = true;
    } else if (stepBeforeLines != stepAfterLines) {
      stepHunks = computeLineDiff(stepBeforeLines, stepAfterLines);
      stepHasMutation = !stepHunks.empty();
    }
  }

  beatDuration = computeBeatDuration();
}

void Director::jumpToTrackIndex(size_t idx, bool snapCamera) {
  if (track.empty())
    return;
  trackIdx = std::min(idx, track.size() - 1);
  beatElapsed = 0.0f;
  finished = false;
  manualScrollOverride = false;
  forceFrameNextTick = true;
  prepareCurrentStep();
  if (!playing)
    setInspectionBeat();
  else
    inspectionView = false;
  if (snapCamera) {
    const CinemaEvent &ev = log.getEvents()[track[trackIdx]];
    size_t focusLine = ev.focus.changedStart > 0 ? ev.focus.changedStart - 1 : 0;
    camera.snapTo(focusLine > 6 ? static_cast<float>(focusLine - 6) : 0.0f);
  }
}

void Director::stepForward() {
  if (track.empty())
    return;
  if (trackIdx + 1 < track.size()) {
    ++trackIdx;
    finished = false;
    prepareCurrentStep();
    setInspectionBeat();
  } else {
    setInspectionBeat();
    finished = true;
  }
}

void Director::stepBackward() {
  if (track.empty())
    return;
  if (trackIdx > 0) {
    --trackIdx;
    finished = false;
    prepareCurrentStep();
    setInspectionBeat();
  } else {
    beatElapsed = 0.0f;
    finished = false;
    inspectionView = false;
    manualScrollOverride = false;
    forceFrameNextTick = true;
  }
}

void Director::jumpNextPass() {
  if (track.empty())
    return;
  const auto &events = log.getEvents();
  for (size_t i = trackIdx + 1; i < track.size(); ++i) {
    if (events[track[i]].type == EventType::PassBegin) {
      jumpToTrackIndex(i);
      return;
    }
  }
  jumpToTrackIndex(track.size() - 1);
}

void Director::jumpPrevPass() {
  if (track.empty() || trackIdx == 0)
    return;
  const auto &events = log.getEvents();
  for (size_t i = trackIdx - 1;; --i) {
    if (events[track[i]].type == EventType::PassBegin ||
        events[track[i]].type == EventType::Initial) {
      jumpToTrackIndex(i);
      return;
    }
    if (i == 0)
      break;
  }
}

void Director::restart() { jumpToTrackIndex(0, /*snapCamera=*/true); }

void Director::tick(float dt, size_t viewHeight) {
  globalTime += dt;

  if (playing && !finished && !track.empty()) {
    beatElapsed += dt * speed;
    // Consume full beats in a loop so high speed multipliers or low FPS never
    // saturate at 1 step per frame or drift export durations.
    int guard = 0;
    while (beatElapsed >= beatDuration && guard++ < 64) {
      if (trackIdx + 1 < track.size()) {
        beatElapsed -= beatDuration;
        ++trackIdx;
        prepareCurrentStep();
      } else if (loop) {
        beatElapsed -= beatDuration;
        restart();
      } else {
        beatElapsed = beatDuration;
        finished = true;
        break;
      }
    }
  }

  // Aim camera smoothly toward the active region of the current snapshot
  // unless the user manually scrolled while paused.
  if (!manualScrollOverride) {
    TransitionSnapshot snap = buildSnapshot(viewHeight);
    if (!snap.lines.empty()) {
      bool forceCenter =
          forceFrameNextTick || (snap.phase == BeatPhase::PassCard ||
                                 snap.phase == BeatPhase::Establish);
      camera.aimAt(snap.focusStart, snap.focusEnd, snap.lines.size(), viewHeight,
                   forceCenter);
      forceFrameNextTick = false;
    }
  }
  camera.update(dt);
}

void Director::seekBeat(float progress, size_t viewHeight) {
  if (track.empty())
    return;
  inspectionView = false;
  manualScrollOverride = false;
  progress = std::clamp(progress, 0.0f, 0.999f);
  beatElapsed = progress * beatDuration;
  globalTime = beatElapsed;
  TransitionSnapshot snap = buildSnapshot(viewHeight);
  if (!snap.lines.empty()) {
    camera.aimAt(snap.focusStart, snap.focusEnd, snap.lines.size(), viewHeight,
                 /*forceCenter=*/true);
    camera.snapTo(camera.getTargetY(), 0.0f);
  }
}

TransitionSnapshot Director::buildSnapshot(size_t viewHeight) const {
  TransitionSnapshot snap;
  snap.globalTime = globalTime;
  snap.trackIdx = trackIdx;
  snap.trackSize = track.size();
  if (track.empty())
    return snap;

  const auto &events = log.getEvents();
  size_t rawIdx = track[trackIdx];
  const CinemaEvent &ev = events[rawIdx];
  snap.rawEventIdx = rawIdx;
  snap.beatProgress =
      (beatDuration > 0.0f) ? std::clamp(beatElapsed / beatDuration, 0.0f, 1.0f)
                            : 1.0f;

  // Tally cumulative stats up to current raw event.
  for (size_t i = 0; i <= rawIdx; ++i) {
    const CinemaEvent &e = events[i];
    if (e.type == EventType::Frame && e.mutated) {
      ++snap.totalRewritesSoFar;
      if (e.kind == "pattern")
        ++snap.patternsSoFar;
      else if (e.kind == "fold")
        ++snap.foldsSoFar;
      else if (e.kind == "dce")
        ++snap.dceSoFar;
    }
  }

  // Case 1: Initial IR establishing shot.
  if (ev.type == EventType::Initial) {
    snap.phase = BeatPhase::Establish;
    snap.lines.reserve(stepAfterLines.size());
    for (size_t i = 0; i < stepAfterLines.size(); ++i)
      snap.lines.push_back({stepAfterLines[i], i + 1, LineRole::Normal, 0.0f, 1.0f});
    snap.focusStart = 0;
    snap.focusEnd = std::min<size_t>(stepAfterLines.size(), viewHeight);
    return snap;
  }

  // Case 2: Pass chapter intro (PassBegin) or no-op frame.
  if (ev.type == EventType::PassBegin || !stepHasMutation) {
    snap.phase =
        (ev.type == EventType::PassBegin) ? BeatPhase::PassCard : BeatPhase::Settle;
    snap.lines.reserve(stepAfterLines.size());
    size_t fl = (ev.focus.beforeLine > 0) ? ev.focus.beforeLine - 1 : 0;
    fl = std::min(fl, stepAfterLines.empty() ? 0 : stepAfterLines.size() - 1);
    float pulse =
        (ev.type == EventType::PassBegin)
            ? std::sin(snap.beatProgress * 3.1415926f) * 0.7f
            : 0.0f;
    for (size_t i = 0; i < stepAfterLines.size(); ++i) {
      bool isTarget = (i == fl && ev.type == EventType::PassBegin);
      snap.lines.push_back({stepAfterLines[i], i + 1,
                            isTarget ? LineRole::Focused : LineRole::Normal,
                            isTarget ? pulse : 0.0f, 1.0f});
    }
    snap.focusStart = fl;
    snap.focusEnd = fl;
    return snap;
  }

  // Case 3: Choreographed 3-beat mutation!
  constexpr float kFocusEnd = 0.22f;
  constexpr float kMorphEnd = 0.72f;
  float p = snap.beatProgress;

  if (p < kFocusEnd) {
    // Beat 1 — Focus & Lock-on: show `beforeLines` with target hunks glowing.
    snap.phase = BeatPhase::Focus;
    float localT = p / kFocusEnd;
    float glow = easeOutCubic(localT);

    snap.lines.reserve(stepBeforeLines.size());
    std::vector<bool> focused(stepBeforeLines.size(), false);
    size_t minF = stepBeforeLines.size();
    size_t maxF = 0;
    for (const DiffHunk &h : stepHunks) {
      size_t start = std::min(h.start, stepBeforeLines.size());
      size_t end = std::min(
          start + std::max<size_t>(1, h.delCount), stepBeforeLines.size());
      if (start == stepBeforeLines.size() && start > 0)
        start = stepBeforeLines.size() - 1;
      for (size_t i = start; i < end; ++i) {
        focused[i] = true;
        minF = std::min(minF, i);
        maxF = std::max(maxF, i);
      }
    }
    for (size_t i = 0; i < stepBeforeLines.size(); ++i) {
      snap.lines.push_back({stepBeforeLines[i], i + 1,
                            focused[i] ? LineRole::Focused : LineRole::Normal,
                            focused[i] ? glow : 0.0f, 1.0f});
    }
    snap.focusStart = (minF < stepBeforeLines.size()) ? minF : 0;
    snap.focusEnd = maxF;
    return snap;
  }

  if (p < kMorphEnd) {
    // Beat 2 — Morph: unified in-place view where deleted lines fade out with
    // coral glow + strikethrough while inserted lines wipe in with emerald glow.
    // In manual step inspection mode, show full vivid highlights and completely
    // revealed text so every change is immediately legible.
    snap.phase = BeatPhase::Morph;
    float localT = (p - kFocusEnd) / (kMorphEnd - kFocusEnd);
    float delGlow = inspectionView ? 0.90f : (1.0f - 0.55f * localT);
    float insReveal =
        inspectionView ? 1.0f : easeOutCubic(std::clamp(localT * 1.35f, 0.0f, 1.0f));
    float insGlow = inspectionView ? 0.95f : (1.0f - 0.25f * localT);

    size_t oldIdx = 0;
    size_t newLineNum = 1;
    size_t minF = SIZE_MAX;
    size_t maxF = 0;

    for (const DiffHunk &h : stepHunks) {
      size_t hStart = std::min(h.start, stepBeforeLines.size());
      while (oldIdx < hStart) {
        snap.lines.push_back(
            {stepBeforeLines[oldIdx], newLineNum++, LineRole::Normal, 0.0f, 1.0f});
        ++oldIdx;
      }

      // For small/medium edits (and manual step inspection), show deleted lines
      // inline above inserted lines. During live playback of huge structural
      // replacements, cross-dissolve old out then cascade-reveal new in place.
      size_t delEnd = std::min(hStart + h.delCount, stepBeforeLines.size());
      bool isHugeReplace =
          !inspectionView && (h.delCount > 10 && h.insertedLines.size() > 10);

      if (isHugeReplace) {
        if (localT < 0.35f) {
          float dissolveGlow = 1.0f - (localT / 0.35f) * 0.45f;
          for (size_t d = hStart; d < delEnd; ++d) {
            minF = std::min(minF, snap.lines.size());
            maxF = std::max(maxF, snap.lines.size());
            snap.lines.push_back(
                {stepBeforeLines[d], 0, LineRole::Deleted, dissolveGlow, 1.0f});
          }
        } else {
          float cascadeT = (localT - 0.35f) / 0.65f;
          size_t nIns = h.insertedLines.size();
          for (size_t k = 0; k < nIns; ++k) {
            float linePhase =
                cascadeT * 1.4f - 0.4f * (static_cast<float>(k) /
                                          std::max<size_t>(1, nIns));
            float lineReveal = easeOutCubic(std::clamp(linePhase, 0.0f, 1.0f));
            minF = std::min(minF, snap.lines.size());
            maxF = std::max(maxF, snap.lines.size());
            snap.lines.push_back(
                {h.insertedLines[k], newLineNum++, LineRole::Inserted,
                 insGlow, lineReveal});
          }
        }
        oldIdx = delEnd;
      } else {
        bool showDeleted =
            inspectionView || (localT < 0.82f) || h.insertedLines.empty();
        if (showDeleted) {
          for (size_t d = hStart; d < delEnd; ++d) {
            minF = std::min(minF, snap.lines.size());
            maxF = std::max(maxF, snap.lines.size());
            snap.lines.push_back(
                {stepBeforeLines[d], 0, LineRole::Deleted, delGlow, 1.0f});
          }
        }
        oldIdx = delEnd;

        // Inserted lines wiping in left-to-right (or fully revealed when stepped)!
        for (const std::string &insLine : h.insertedLines) {
          minF = std::min(minF, snap.lines.size());
          maxF = std::max(maxF, snap.lines.size());
          snap.lines.push_back(
              {insLine, newLineNum++, LineRole::Inserted, insGlow, insReveal});
        }
      }
    }

    while (oldIdx < stepBeforeLines.size()) {
      snap.lines.push_back(
          {stepBeforeLines[oldIdx], newLineNum++, LineRole::Normal, 0.0f, 1.0f});
      ++oldIdx;
    }

    snap.focusStart = (minF == SIZE_MAX) ? 0 : minF;
    snap.focusEnd = maxF;
    return snap;
  }

  // Beat 3 — Settle: show `afterLines` with newly inserted lines cooling back
  // to crisp full MLIR syntax highlighting.
  snap.phase = BeatPhase::Settle;
  float localT = (p - kMorphEnd) / (1.0f - kMorphEnd);
  float coolGlow = 1.0f - easeOutCubic(localT);

  std::vector<bool> insertedMask(stepAfterLines.size(), false);
  int64_t shift = 0;
  size_t minF = stepAfterLines.size();
  size_t maxF = 0;
  for (const DiffHunk &h : stepHunks) {
    int64_t aStart = static_cast<int64_t>(h.start) + shift;
    size_t start = static_cast<size_t>(std::max<int64_t>(0, aStart));
    size_t end = std::min(start + h.insertedLines.size(), stepAfterLines.size());
    for (size_t i = start; i < end; ++i) {
      insertedMask[i] = true;
      minF = std::min(minF, i);
      maxF = std::max(maxF, i);
    }
    if (h.insertedLines.empty() && start < stepAfterLines.size()) {
      minF = std::min(minF, start);
      maxF = std::max(maxF, start);
    }
    shift += static_cast<int64_t>(h.insertedLines.size()) -
             static_cast<int64_t>(h.delCount);
  }

  snap.lines.reserve(stepAfterLines.size());
  for (size_t i = 0; i < stepAfterLines.size(); ++i) {
    snap.lines.push_back({stepAfterLines[i], i + 1,
                          insertedMask[i] ? LineRole::Inserted : LineRole::Normal,
                          insertedMask[i] ? coolGlow * 0.75f : 0.0f, 1.0f});
  }
  snap.focusStart = (minF < stepAfterLines.size()) ? minF : 0;
  snap.focusEnd = maxF;
  return snap;
}
