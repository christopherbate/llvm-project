//===- CastExporter.cpp - Asciicast v2 Deterministic Exporter -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CastExporter.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir::cinema;

llvm::Error mlir::cinema::exportAsciicastV2(llvm::StringRef outputPath,
                                            const CinemaLog &log,
                                            ReplayFilter filter,
                                            const Theme &theme,
                                            const RenderOptions &renderOpts,
                                            int cols, int rows, int fps,
                                            float speed) {
  std::error_code ec;
  llvm::raw_fd_ostream out(outputPath, ec, llvm::sys::fs::OF_Text);
  if (ec)
    return llvm::createStringError(ec, "failed to open '%s' for writing",
                                   outputPath.str().c_str());

  fps = std::clamp(fps, 5, 60);
  cols = std::max(40, cols);
  rows = std::max(14, rows);

  // Header line (asciicast v2 specification). Use the log's recorded start
  // epoch so exports are deterministic for a given input log.
  int64_t epochSec = log.getHeader().startEpochMs / 1000;
  {
    std::string line;
    llvm::raw_string_ostream lineOS(line);
    llvm::json::OStream j(lineOS);
    j.object([&] {
      j.attribute("version", 2);
      j.attribute("width", cols);
      j.attribute("height", rows);
      if (epochSec > 0)
        j.attribute("timestamp", epochSec);
      std::string title = "MLIR Cinema";
      if (!log.getHeader().input.empty())
        title += " — " + log.getHeader().input;
      j.attribute("title", title);
      j.attributeObject("env", [&] {
        j.attribute("TERM", "xterm-256color");
        j.attribute("COLORTERM", "truecolor");
      });
    });
    out << line << '\n';
  }

  RenderOptions castOpts = renderOpts;
  castOpts.showKeyhints = false;
  castOpts.syncOutput = false; // Keep cast output universally playable.

  CinemaRenderer renderer(cols, rows);
  LayoutMetrics layout = renderer.computeLayout(castOpts);
  Director director(log, filter, speed, /*autoplay=*/true, /*loop=*/false);

  const float dt = 1.0f / static_cast<float>(fps);
  double simTime = 0.0;
  constexpr double kEndHoldSec = 1.5;
  double endHold = 0.0;

  auto emitEvent = [&](double t, llvm::StringRef kind,
                       llvm::StringRef payload) {
    if (payload.empty())
      return;
    std::string line;
    llvm::raw_string_ostream lineOS(line);
    llvm::json::OStream j(lineOS);
    j.array([&] {
      j.value(t);
      j.value(kind);
      j.value(payload);
    });
    out << line << '\n';
  };

  // Initial clear + hide cursor.
  emitEvent(0.0, "o", "\x1b[?25l\x1b[2J\x1b[H");

  // Track last emitted pass marker so each pass boundary gets one asciicast v2
  // chapter marker (`"m"`).
  size_t lastMarkerTrackIdx = SIZE_MAX;

  // Cap maximum duration to guard against degenerate logs.
  constexpr size_t kMaxFrames = 36000; // 20 minutes @ 30fps
  for (size_t frame = 0; frame < kMaxFrames; ++frame) {
    TransitionSnapshot snap =
        director.buildSnapshot(static_cast<size_t>(layout.codeHeight));
    if (snap.trackIdx != lastMarkerTrackIdx) {
      lastMarkerTrackIdx = snap.trackIdx;
      const CinemaEvent &ev = log.getEvents()[snap.rawEventIdx];
      if (ev.type == EventType::PassBegin) {
        std::string label = ev.detail.empty() ? ev.prettyName : ev.detail;
        emitEvent(simTime, "m", label);
      }
    }
    std::string diff =
        renderer.renderFrame(log, director, snap, theme, castOpts, frame == 0);
    emitEvent(simTime, "o", diff);

    if (director.isFinished()) {
      endHold += dt;
      if (endHold >= kEndHoldSec)
        break;
    }
    director.tick(dt, static_cast<size_t>(layout.codeHeight));
    simTime += dt;
  }

  emitEvent(simTime + 0.05, "o", "\x1b[0m\x1b[?25h");
  out.flush();
  return llvm::Error::success();
}
