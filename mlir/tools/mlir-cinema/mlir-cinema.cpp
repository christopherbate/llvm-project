//===- mlir-cinema.cpp - Cinematic Terminal Replay for MLIR Compilation ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CastExporter.h"
#include "CinemaLog.h"
#include "Director.h"
#include "Renderer.h"
#include "Terminal.h"
#include "Theme.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"
#include <chrono>
#include <thread>

using namespace llvm;
using namespace mlir::cinema;

static cl::opt<std::string> inputFilename(cl::Positional,
                                          cl::desc("<input IR history log>"),
                                          cl::Required);

static cl::opt<float> playbackSpeed("speed",
                                    cl::desc("Initial playback speed multiplier"),
                                    cl::init(1.0f));

static cl::opt<int> targetFPS("fps", cl::desc("Target render framerate (5-60)"),
                              cl::init(30));

static cl::opt<std::string> themeName(
    "theme",
    cl::desc("Color theme (tokyo-night, catppuccin-mocha, dracula, nord, "
             "gruvbox, solarized-light)"),
    cl::init("tokyo-night"));

static cl::opt<ReplayFilter> granularityFilter(
    "granularity", cl::desc("Replay action granularity filter"),
    cl::values(clEnumValN(ReplayFilter::All, "all",
                          "Show passes, iterations, patterns, folds, and DCE"),
               clEnumValN(ReplayFilter::Iteration, "iteration",
                          "Show passes, iterations, and dialect conversions"),
               clEnumValN(ReplayFilter::Pass, "pass",
                          "Show pass-level transitions only")),
    cl::init(ReplayFilter::All));

static cl::opt<bool> startPaused("paused",
                                 cl::desc("Start playback paused at frame 0"),
                                 cl::init(false));

static cl::opt<bool> loopPlayback("loop",
                                  cl::desc("Loop playback continuously"),
                                  cl::init(false));

static cl::opt<bool>
    exitOnEnd("exit-on-end",
              cl::desc("Exit automatically when playback completes"),
              cl::init(false));

static cl::opt<bool> noSidebar("no-sidebar",
                               cl::desc("Hide the pipeline timeline sidebar"),
                               cl::init(false));

static cl::opt<bool> noMinimap("no-minimap",
                               cl::desc("Hide the half-block code minimap"),
                               cl::init(false));

static cl::opt<std::string> exportCastPath(
    "export-cast",
    cl::desc("Export deterministic asciicast v2 (.cast) recording to file"),
    cl::init(""));

static cl::opt<int>
    overrideCols("cols", cl::desc("Override viewport width in columns"),
                 cl::init(0));

static cl::opt<int>
    overrideRows("rows", cl::desc("Override viewport height in rows"),
                 cl::init(0));

static cl::opt<int> renderFrameIndex(
    "render-frame",
    cl::desc("Render a single track frame index non-interactively and exit"),
    cl::init(-1));

static cl::opt<float> renderBeatPhase(
    "render-beat",
    cl::desc("Beat progress [0..1] when using --render-frame (default 0.45 = morph)"),
    cl::init(0.45f));

static cl::opt<bool> renderPlainText(
    "plain", cl::desc("Emit plain text without ANSI escapes for --render-frame"),
    cl::init(false));

static cl::opt<bool> printSummary(
    "summary",
    cl::desc("Print event log statistics and pipeline summary without TUI"),
    cl::init(false));

static ReplayFilter nextFilter(ReplayFilter f) {
  switch (f) {
  case ReplayFilter::All:
    return ReplayFilter::Iteration;
  case ReplayFilter::Iteration:
    return ReplayFilter::Pass;
  case ReplayFilter::Pass:
    return ReplayFilter::All;
  }
  return ReplayFilter::All;
}

static void dumpSummary(const CinemaLog &log, ReplayFilter filter) {
  const CinemaHeader &hdr = log.getHeader();
  const CinemaFooter &ftr = log.getFooter();
  auto track = log.buildPlaybackTrack(filter);
  const auto &stages = log.getPipelineStages();

  outs() << "MLIR IR History Summary\n";
  outs() << "  Tool:        " << hdr.tool << "\n";
  outs() << "  Input:       " << (hdr.input.empty() ? "<stdin>" : hdr.input)
         << "\n";
  outs() << "  Granularity: " << hdr.granularity << "\n";
  outs() << "  Raw events:  " << log.getEvents().size() << "\n";
  outs() << "  Track steps: " << track.size() << "\n";
  if (ftr.present) {
    outs() << "  Mutating:    " << ftr.mutatingFrames << "\n";
    outs() << "  Keyframes:   " << ftr.keyframes << "\n";
    outs() << "  Attempts:    " << ftr.totalAttempts << "\n";
    outs() << "  Status:      " << (ftr.succeeded ? "success" : "failed")
           << "\n";
  }
  outs() << "  Pipeline stages (" << stages.size() << "):\n";
  for (size_t i = 0; i < stages.size(); ++i) {
    const PipelineStage &st = stages[i];
    outs() << formatv("    [{0}] {1} ({2}) — {3} rewrites\n", i + 1, st.label,
                      st.passName, st.rewrites);
  }
}

int main(int argc, char **argv) {
  InitLLVM y(argc, argv);
  cl::ParseCommandLineOptions(
      argc, argv, "MLIR Cinema — cinematic terminal visualizer for MLIR logs\n");

  auto logOrErr = CinemaLog::loadFromFile(inputFilename);
  if (!logOrErr) {
    errs() << "mlir-cinema: " << toString(logOrErr.takeError()) << "\n";
    return 1;
  }
  CinemaLog log = std::move(*logOrErr);

  if (printSummary) {
    dumpSummary(log, granularityFilter);
    return 0;
  }

  RenderOptions renderOpts;
  renderOpts.showSidebar = !noSidebar;
  renderOpts.showMinimap = !noMinimap;

  size_t themeIdx = getThemeIndex(themeName);
  auto themes = getAvailableThemes();

  // Deterministic asciicast v2 export mode.
  if (!exportCastPath.empty()) {
    int cols = std::max(40, overrideCols > 0 ? overrideCols.getValue() : 120);
    int rows = std::max(14, overrideRows > 0 ? overrideRows.getValue() : 38);
    int fps = std::clamp(targetFPS.getValue(), 5, 60);
    if (Error err = exportAsciicastV2(exportCastPath, log, granularityFilter,
                                      themes[themeIdx], renderOpts, cols, rows,
                                      fps, playbackSpeed)) {
      errs() << "mlir-cinema: " << toString(std::move(err)) << "\n";
      return 1;
    }
    outs() << "Exported asciicast v2 recording to " << exportCastPath << " ("
           << cols << "x" << rows << " @ " << fps << " fps)\n";
    return 0;
  }

  // Non-interactive single-frame render mode (great for previews & tests).
  if (renderFrameIndex >= 0) {
    int cols = overrideCols > 0 ? overrideCols.getValue() : 120;
    int rows = overrideRows > 0 ? overrideRows.getValue() : 36;
    CinemaRenderer renderer(cols, rows);
    LayoutMetrics L = renderer.computeLayout(renderOpts);
    Director director(log, granularityFilter, playbackSpeed, /*autoplay=*/false,
                      /*loop=*/false);
    director.jumpToTrackIndex(static_cast<size_t>(renderFrameIndex),
                              /*snapCamera=*/true);
    director.seekBeat(renderBeatPhase.getValue(),
                      static_cast<size_t>(L.codeHeight));
    TransitionSnapshot snap =
        director.buildSnapshot(static_cast<size_t>(L.codeHeight));
    renderOpts.showKeyhints = false;
    renderOpts.syncOutput = false;
    std::string ansi =
        renderer.renderFrame(log, director, snap, themes[themeIdx], renderOpts,
                             /*forceFullRedraw=*/true);
    if (renderPlainText)
      outs() << renderer.getCurrentBuffer().toPlainText();
    else
      outs() << "\x1b[2J\x1b[H" << ansi << "\x1b[0m\n";
    return 0;
  }

  // Live interactive terminal playback!
  TerminalSession term;
  if (!term.enter()) {
    errs() << "mlir-cinema: stdout/stdin is not an interactive TTY. "
              "Use --export-cast=<file.cast>, --render-frame=<N>, or --summary.\n";
    return 1;
  }

  auto [termCols, termRows] = term.getSize();
  int cols = overrideCols > 0 ? overrideCols.getValue() : termCols;
  int rows = overrideRows > 0 ? overrideRows.getValue() : termRows;

  CinemaRenderer renderer(cols, rows);
  Director director(log, granularityFilter, playbackSpeed, !startPaused,
                    loopPlayback);

  int fps = std::clamp(targetFPS.getValue(), 5, 60);
  auto framePeriod = std::chrono::microseconds(1000000 / fps);
  auto lastTick = std::chrono::steady_clock::now();
  bool forceRedraw = true;

  while (!term.shouldQuit()) {
    if (term.consumeResized()) {
      auto [nw, nh] = term.getSize();
      cols = overrideCols > 0 ? overrideCols.getValue() : nw;
      rows = overrideRows > 0 ? overrideRows.getValue() : nh;
      renderer.resize(cols, rows);
      forceRedraw = true;
    }

    LayoutMetrics L = renderer.computeLayout(renderOpts);

    auto now = std::chrono::steady_clock::now();
    float dt = std::chrono::duration<float>(now - lastTick).count();
    lastTick = now;

    director.tick(dt, static_cast<size_t>(L.codeHeight));
    TransitionSnapshot snap =
        director.buildSnapshot(static_cast<size_t>(L.codeHeight));

    std::string out = renderer.renderFrame(log, director, snap,
                                           themes[themeIdx], renderOpts,
                                           forceRedraw);
    forceRedraw = false;
    term.writeOutput(out);

    if (exitOnEnd && director.isFinished()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(800));
      break;
    }

    auto elapsed = std::chrono::steady_clock::now() - now;
    int waitMs = std::max(
        1, static_cast<int>(
               std::chrono::duration_cast<std::chrono::milliseconds>(
                   framePeriod - elapsed)
                   .count()));

    Key k = term.pollKey(waitMs);
    switch (k) {
    case Key::Quit:
      goto done;
    case Key::Space:
      director.togglePlay();
      break;
    case Key::Right:
      director.setPlaying(false);
      director.stepForward();
      break;
    case Key::Left:
      director.setPlaying(false);
      director.stepBackward();
      break;
    case Key::NextPass:
      director.jumpNextPass();
      break;
    case Key::PrevPass:
      director.jumpPrevPass();
      break;
    case Key::Up:
      director.scrollCamera(-3.0f, 0.0f, snap.lines.size(),
                            static_cast<size_t>(L.codeHeight));
      break;
    case Key::Down:
      director.scrollCamera(3.0f, 0.0f, snap.lines.size(),
                            static_cast<size_t>(L.codeHeight));
      break;
    case Key::SpeedUp:
      director.setSpeed(director.getSpeed() * 1.25f);
      break;
    case Key::SpeedDown:
      director.setSpeed(director.getSpeed() / 1.25f);
      break;
    case Key::CycleTheme:
      themeIdx = (themeIdx + 1) % themes.size();
      forceRedraw = true;
      break;
    case Key::CycleFilter:
      director.setFilter(nextFilter(director.getFilter()));
      break;
    case Key::ToggleSidebar:
      renderOpts.showSidebar = !renderOpts.showSidebar;
      forceRedraw = true;
      break;
    case Key::ToggleMinimap:
      renderOpts.showMinimap = !renderOpts.showMinimap;
      forceRedraw = true;
      break;
    case Key::Restart:
      director.restart();
      break;
    case Key::None:
      break;
    }
  }

done:
  term.leave();
  return 0;
}
