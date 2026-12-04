//===- Renderer.cpp - Double-Buffered Truecolor TUI Renderer --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Renderer.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace mlir::cinema;

//===----------------------------------------------------------------------===//
// UTF-8 helpers (single-column glyphs)
//===----------------------------------------------------------------------===//

static size_t utf8CharLen(unsigned char lead) {
  if ((lead & 0x80) == 0)
    return 1;
  if ((lead & 0xE0) == 0xC0)
    return 2;
  if ((lead & 0xF0) == 0xE0)
    return 3;
  if ((lead & 0xF8) == 0xF0)
    return 4;
  return 1;
}

static int utf8DisplayWidth(llvm::StringRef s) {
  int count = 0;
  size_t i = 0;
  while (i < s.size()) {
    i += utf8CharLen(static_cast<unsigned char>(s[i]));
    ++count;
  }
  return count;
}

static std::string truncateText(llvm::StringRef s, int maxCols) {
  if (maxCols <= 0)
    return "";
  if (utf8DisplayWidth(s) <= maxCols)
    return s.str();
  if (maxCols == 1)
    return "…";
  std::string out;
  int cols = 0;
  size_t i = 0;
  while (i < s.size() && cols < maxCols - 1) {
    size_t len = utf8CharLen(static_cast<unsigned char>(s[i]));
    if (i + len > s.size())
      break;
    out.append(s.data() + i, len);
    i += len;
    ++cols;
  }
  out += "…";
  return out;
}

static std::string formatDuration(int64_t us) {
  if (us < 1000)
    return llvm::formatv("{0}us", us).str();
  if (us < 1000000)
    return llvm::formatv("{0:F1}ms", static_cast<double>(us) / 1000.0).str();
  return llvm::formatv("{0:F2}s", static_cast<double>(us) / 1000000.0).str();
}

static llvm::StringRef kindBadgeLabel(llvm::StringRef kind) {
  if (kind == "pass")
    return "PASS";
  if (kind == "pattern")
    return "PATTERN";
  if (kind == "fold")
    return "FOLD";
  if (kind == "dce")
    return "DCE";
  if (kind == "conversion")
    return "CONVERT";
  if (kind == "iteration")
    return "ITER";
  if (kind == "initial")
    return "INPUT";
  return "ACTION";
}

static const char *kindGlyph(llvm::StringRef kind) {
  if (kind == "pass")
    return "▶";
  if (kind == "pattern")
    return "◆";
  if (kind == "fold")
    return "✦";
  if (kind == "dce")
    return "✕";
  if (kind == "conversion")
    return "◈";
  if (kind == "iteration")
    return "↻";
  return "●";
}

static llvm::StringRef filterLabel(ReplayFilter f) {
  switch (f) {
  case ReplayFilter::All:
    return "pattern";
  case ReplayFilter::Iteration:
    return "iter";
  case ReplayFilter::Pass:
    return "pass";
  }
  return "pattern";
}

//===----------------------------------------------------------------------===//
// ScreenBuffer
//===----------------------------------------------------------------------===//

ScreenBuffer::ScreenBuffer(int w, int h) { resize(w, h); }

void ScreenBuffer::resize(int w, int h) {
  cols = std::max(20, w);
  rows = std::max(10, h);
  cells.assign(static_cast<size_t>(cols) * rows, Cell{});
}

void ScreenBuffer::clear(RGB fg, RGB bg) {
  Cell blank;
  blank.setAscii(' ');
  blank.fg = fg;
  blank.bg = bg;
  blank.style = STYLE_NONE;
  std::fill(cells.begin(), cells.end(), blank);
}

void ScreenBuffer::putCell(int x, int y, const char *utf8, size_t len, RGB fg,
                           RGB bg, uint8_t style) {
  if (x < 0 || x >= cols || y < 0 || y >= rows)
    return;
  Cell &c = cells[static_cast<size_t>(y) * cols + x];
  c.setGlyph(utf8, len);
  c.fg = fg;
  c.bg = bg;
  c.style = style;
}

void ScreenBuffer::putChar(int x, int y, char ch, RGB fg, RGB bg,
                           uint8_t style) {
  if (x < 0 || x >= cols || y < 0 || y >= rows)
    return;
  Cell &c = cells[static_cast<size_t>(y) * cols + x];
  c.setAscii(ch);
  c.fg = fg;
  c.bg = bg;
  c.style = style;
}

void ScreenBuffer::putText(int x, int y, llvm::StringRef utf8Text, RGB fg,
                           RGB bg, uint8_t style, int maxWidth) {
  if (y < 0 || y >= rows)
    return;
  int limit = (maxWidth >= 0) ? std::min(cols, x + maxWidth) : cols;
  int cx = x;
  size_t i = 0;
  while (i < utf8Text.size() && cx < limit) {
    size_t len = utf8CharLen(static_cast<unsigned char>(utf8Text[i]));
    if (i + len > utf8Text.size())
      break;
    if (cx >= 0)
      putCell(cx, y, utf8Text.data() + i, len, fg, bg, style);
    i += len;
    ++cx;
  }
}

void ScreenBuffer::fillRect(int x, int y, int w, int h, RGB fg, RGB bg) {
  int x0 = std::max(0, x);
  int y0 = std::max(0, y);
  int x1 = std::min(cols, x + w);
  int y1 = std::min(rows, y + h);
  for (int ry = y0; ry < y1; ++ry) {
    for (int rx = x0; rx < x1; ++rx)
      putChar(rx, ry, ' ', fg, bg, STYLE_NONE);
  }
}

void ScreenBuffer::drawHLine(int x, int y, int w, const char *glyph, RGB fg,
                             RGB bg) {
  size_t len = std::strlen(glyph);
  for (int i = 0; i < w; ++i)
    putCell(x + i, y, glyph, len, fg, bg, STYLE_NONE);
}

void ScreenBuffer::drawVLine(int x, int y, int h, const char *glyph, RGB fg,
                             RGB bg) {
  size_t len = std::strlen(glyph);
  for (int i = 0; i < h; ++i)
    putCell(x, y + i, glyph, len, fg, bg, STYLE_NONE);
}

static void appendSGRDelta(std::string &out, bool haveState, RGB curFg,
                           RGB curBg, uint8_t curStyle, RGB fg, RGB bg,
                           uint8_t style) {
  char buf[96];
  // If any style bit turned off or we don't have prior state, reset cleanly.
  bool needReset = !haveState || ((curStyle & ~style) != 0);
  if (needReset) {
    out += "\x1b[0";
    if (style & STYLE_BOLD)
      out += ";1";
    if (style & STYLE_DIM)
      out += ";2";
    if (style & STYLE_ITALIC)
      out += ";3";
    if (style & STYLE_UNDERLINE)
      out += ";4";
    if (style & STYLE_STRIKE)
      out += ";9";
    int n = std::snprintf(buf, sizeof(buf), ";38;2;%u;%u;%u;48;2;%u;%u;%um",
                          fg.r, fg.g, fg.b, bg.r, bg.g, bg.b);
    out.append(buf, n);
    return;
  }

  // Otherwise emit only the delta codes!
  out += "\x1b[";
  bool first = true;
  auto sep = [&] {
    if (!first)
      out += ';';
    first = false;
  };
  uint8_t added = style & ~curStyle;
  if (added & STYLE_BOLD) {
    sep();
    out += '1';
  }
  if (added & STYLE_DIM) {
    sep();
    out += '2';
  }
  if (added & STYLE_ITALIC) {
    sep();
    out += '3';
  }
  if (added & STYLE_UNDERLINE) {
    sep();
    out += '4';
  }
  if (added & STYLE_STRIKE) {
    sep();
    out += '9';
  }
  if (fg != curFg) {
    sep();
    int n = std::snprintf(buf, sizeof(buf), "38;2;%u;%u;%u", fg.r, fg.g, fg.b);
    out.append(buf, n);
  }
  if (bg != curBg) {
    sep();
    int n = std::snprintf(buf, sizeof(buf), "48;2;%u;%u;%u", bg.r, bg.g, bg.b);
    out.append(buf, n);
  }
  out += 'm';
}

std::string ScreenBuffer::flushDiff(const ScreenBuffer *prev, bool fullRedraw,
                                    bool syncOutput) const {
  std::string out;
  out.reserve(static_cast<size_t>(cols) * rows * 2);

  bool haveState = false;
  RGB curFg{}, curBg{};
  uint8_t curStyle = 0;
  int curX = -1;
  int curY = -1;
  bool anyChanged = false;

  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      const Cell &c = at(x, y);
      if (!fullRedraw && prev && prev->cols == cols && prev->rows == rows &&
          c == prev->at(x, y))
        continue;

      if (!anyChanged) {
        anyChanged = true;
        if (syncOutput)
          out += "\x1b[?2026h";
      }

      if (curY != y || curX != x) {
        char posBuf[32];
        int n = std::snprintf(posBuf, sizeof(posBuf), "\x1b[%d;%dH", y + 1,
                              x + 1);
        out.append(posBuf, n);
        curX = x;
        curY = y;
      }

      if (!haveState || c.fg != curFg || c.bg != curBg || c.style != curStyle) {
        appendSGRDelta(out, haveState, curFg, curBg, curStyle, c.fg, c.bg,
                       c.style);
        curFg = c.fg;
        curBg = c.bg;
        curStyle = c.style;
        haveState = true;
      }

      out += c.utf8;
      ++curX;
    }
  }

  if (!anyChanged)
    return "";

  out += "\x1b[0m";
  if (syncOutput)
    out += "\x1b[?2026l";
  return out;
}

std::string ScreenBuffer::toPlainText() const {
  std::string out;
  out.reserve(static_cast<size_t>(cols + 1) * rows);
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x)
      out += at(x, y).utf8;
    out += '\n';
  }
  return out;
}

//===----------------------------------------------------------------------===//
// CinemaRenderer
//===----------------------------------------------------------------------===//

CinemaRenderer::CinemaRenderer(int width, int height)
    : front(width, height), back(width, height) {}

void CinemaRenderer::resize(int width, int height) {
  front.resize(width, height);
  back.resize(width, height);
  hasPrev = false;
}

LayoutMetrics CinemaRenderer::computeLayout(const RenderOptions &opts) const {
  LayoutMetrics L;
  L.width = front.width();
  L.height = front.height();
  L.headerRows = 3;
  L.footerRows = 1;

  if (opts.showSidebar && L.width >= 94)
    L.sidebarWidth = std::clamp(L.width / 4, 26, 34);
  if (opts.showMinimap && L.width >= 76)
    L.minimapWidth = 13;

  L.codeX = L.sidebarWidth;
  L.codeY = L.headerRows;
  L.codeWidth = std::max(20, L.width - L.sidebarWidth - L.minimapWidth);
  L.codeHeight = std::max(4, L.height - L.headerRows - L.footerRows);
  return L;
}

std::string CinemaRenderer::renderFrame(const CinemaLog &log,
                                        const Director &director,
                                        const TransitionSnapshot &snap,
                                        const Theme &theme,
                                        const RenderOptions &opts,
                                        bool forceFullRedraw) {
  LayoutMetrics L = computeLayout(opts);
  front.clear(theme.fg, theme.bg);

  drawHeader(L, log, director, snap, theme);
  if (L.sidebarWidth > 0)
    drawSidebar(L, log, snap, theme);
  drawCodeStage(L, log, director, snap, theme);
  if (L.minimapWidth > 0)
    drawMinimap(L, director, snap, theme);
  drawFooter(L, log, director, snap, theme, opts);

  std::string ansi =
      front.flushDiff(hasPrev ? &back : nullptr, !hasPrev || forceFullRedraw,
                      opts.syncOutput);
  back = front;
  hasPrev = true;
  return ansi;
}

void CinemaRenderer::drawHeader(const LayoutMetrics &L, const CinemaLog &log,
                                const Director &director,
                                const TransitionSnapshot &snap,
                                const Theme &theme) {
  front.fillRect(0, 0, L.width, L.headerRows, theme.fg, theme.bgHeader);

  const CinemaEvent &ev = log.getEvents()[snap.rawEventIdx];
  RGB accent = theme.accentForKind(ev.kind);

  // Row 0: Brand pill + Active Kind Badge + Action Name + Playback status
  int cx = 1;
  front.putText(cx, 0, " ◈ MLIR CINEMA ", theme.bgHeader, theme.accentPrimary,
                STYLE_BOLD);
  cx += 16;

  std::string badge = (" " + std::string(kindGlyph(ev.kind)) + " " +
                       kindBadgeLabel(ev.kind).str() + " ");
  front.putText(cx, 0, badge, theme.bgHeader, accent, STYLE_BOLD);
  cx += utf8DisplayWidth(badge) + 1;

  // Right-side status cluster: Play/Pause + Speed + Event Counter
  std::string statePill = director.isFinished()
                              ? " ■ END "
                              : (director.isPlaying() ? " ▶ PLAY " : " ⏸ PAUSE ");
  RGB stateBg = director.isPlaying() && !director.isFinished()
                    ? theme.insertFg
                    : theme.accentFold;
  std::string speedPill =
      llvm::formatv(" {0:F2}x ", director.getSpeed()).str();
  std::string countPill =
      llvm::formatv(" {0}/{1} ", snap.trackIdx + 1,
                    std::max<size_t>(1, snap.trackSize))
          .str();
  int rightWidth = utf8DisplayWidth(statePill) + utf8DisplayWidth(speedPill) +
                   utf8DisplayWidth(countPill) + 4;
  int rightX = std::max(cx + 4, L.width - rightWidth);

  int titleBudget = std::max(0, rightX - cx - 2);
  std::string title = ev.prettyName;
  if (!ev.detail.empty() && ev.detail != ev.prettyName)
    title += "  ·  " + ev.detail;
  front.putText(cx, 0, truncateText(title, titleBudget), theme.fgBright,
                theme.bgHeader, STYLE_BOLD);

  int rx = rightX;
  front.putText(rx, 0, statePill, theme.bgHeader, stateBg, STYLE_BOLD);
  rx += utf8DisplayWidth(statePill) + 1;
  front.putText(rx, 0, speedPill, theme.fgBright, theme.bgPill, STYLE_BOLD);
  rx += utf8DisplayWidth(speedPill) + 1;
  front.putText(rx, 0, countPill, theme.fg, theme.bgPill);

  // Row 1: Breadcrumb trail + input file + target symbol
  int bx = 1;
  if (!ev.stack.empty()) {
    for (size_t i = 0; i < ev.stack.size(); ++i) {
      if (i > 0) {
        front.putText(bx, 1, " › ", theme.fgMuted, theme.bgHeader);
        bx += 3;
      }
      bool isLast = (i + 1 == ev.stack.size());
      std::string seg = truncateText(ev.stack[i], 28);
      front.putText(bx, 1, seg, isLast ? accent : theme.fgMuted, theme.bgHeader,
                    isLast ? STYLE_BOLD : STYLE_NONE, L.width - bx - 24);
      bx += utf8DisplayWidth(seg);
      if (bx >= L.width - 24)
        break;
    }
  } else {
    std::string inputLbl = log.getHeader().input.empty()
                               ? "MLIR Compilation Replay"
                               : log.getHeader().input;
    front.putText(bx, 1, truncateText(inputLbl, L.width - 30), theme.fgMuted,
                  theme.bgHeader);
  }

  // Right side of Row 1: Symbol & Granularity filter
  std::string rightMeta;
  if (!ev.symbol.empty())
    rightMeta += ev.symbol + "  ";
  rightMeta += "filter:" + filterLabel(director.getFilter()).str();
  int rmx = std::max(bx + 2, L.width - utf8DisplayWidth(rightMeta) - 1);
  front.putText(rmx, 1, rightMeta, theme.synSymbol, theme.bgHeader);

  // Row 2: Continuous Progress Track with glowing playhead dot
  float frac = 0.0f;
  if (snap.trackSize > 1) {
    frac = (static_cast<float>(snap.trackIdx) + snap.beatProgress) /
           static_cast<float>(snap.trackSize);
  } else {
    frac = snap.beatProgress;
  }
  frac = std::clamp(frac, 0.0f, 1.0f);
  int barW = std::max(1, L.width);
  int filled = static_cast<int>(std::lround(frac * static_cast<float>(barW - 1)));
  for (int x = 0; x < barW; ++x) {
    if (x < filled) {
      front.putCell(x, 2, "━", 3, accent, theme.bgHeader, STYLE_BOLD);
    } else if (x == filled) {
      front.putCell(x, 2, "●", 3, theme.fgBright, theme.bgHeader, STYLE_BOLD);
    } else {
      front.putCell(x, 2, "─", 3, theme.border, theme.bgHeader);
    }
  }
}

void CinemaRenderer::drawSidebar(const LayoutMetrics &L, const CinemaLog &log,
                                 const TransitionSnapshot &snap,
                                 const Theme &theme) {
  int sw = L.sidebarWidth;
  int y0 = L.codeY;
  int h = L.codeHeight;

  front.fillRect(0, y0, sw - 1, h, theme.fg, theme.bgAlt);
  front.drawVLine(sw - 1, y0, h, "│", theme.border, theme.bg);

  int innerW = sw - 3;
  int y = y0;

  // Section header: PIPELINE TIMELINE
  front.putText(1, y++, " PIPELINE TIMELINE", theme.fgMuted, theme.bgAlt,
                STYLE_BOLD, innerW);
  front.drawHLine(1, y++, innerW, "─", theme.border, theme.bgAlt);

  const auto &stages = log.getPipelineStages();
  const CinemaEvent &curEv = log.getEvents()[snap.rawEventIdx];
  int activeStage = curEv.pipelineStageIndex;

  // Reserve bottom rows for the Telemetry, Provenance, and Sparkline card.
  int telemetryRows = std::min(11, std::max(0, h - 6));
  int listAvail = std::max(1, h - 2 - telemetryRows);

  // Scroll pipeline list smoothly to keep `activeStage` visible.
  int startStage = 0;
  if (static_cast<int>(stages.size()) > listAvail && activeStage >= 0) {
    startStage = std::clamp(activeStage - listAvail / 2, 0,
                            static_cast<int>(stages.size()) - listAvail);
  }

  for (int row = 0; row < listAvail && y < y0 + h - telemetryRows; ++row) {
    int idx = startStage + row;
    if (idx >= static_cast<int>(stages.size()))
      break;
    const PipelineStage &st = stages[idx];

    bool isDone = false;
    bool isActive = (idx == activeStage);
    if (st.observed && !isActive && activeStage >= 0 && idx < activeStage)
      isDone = true;
    else if (st.observed && isActive && snap.rawEventIdx >= st.endEventIdx &&
             curEv.type == EventType::Frame && curEv.kind == "pass")
      isDone = true;

    RGB rowBg = theme.bgAlt;
    RGB glyphColor = theme.fgMuted;
    RGB labelColor = theme.fgMuted;
    uint8_t labelStyle = STYLE_NONE;
    const char *glyph = "○";

    if (isActive && !isDone) {
      float pulse = 0.5f + 0.5f * std::sin(snap.globalTime * 4.0f);
      pulse = std::round(pulse * 6.0f) / 6.0f;
      rowBg = blendRGB(theme.bgAlt, theme.focusBg, 0.55f + 0.30f * pulse);
      glyph = "▶";
      glyphColor = theme.accentPrimary;
      labelColor = theme.fgBright;
      labelStyle = STYLE_BOLD;
      front.fillRect(1, y, innerW, 1, labelColor, rowBg);
    } else if (isDone) {
      glyph = "✓";
      glyphColor = theme.insertFg;
      labelColor = theme.fg;
    }

    front.putText(1, y, glyph, glyphColor, rowBg, STYLE_BOLD);

    std::string countSuffix;
    if (st.rewrites > 0 && (isDone || isActive))
      countSuffix = llvm::formatv(" +{0}", st.rewrites).str();
    int labelW =
        std::max(4, innerW - 2 - utf8DisplayWidth(countSuffix));
    std::string lbl = truncateText(st.label, labelW);
    front.putText(3, y, lbl, labelColor, rowBg, labelStyle, labelW);

    if (!countSuffix.empty()) {
      int cx = 1 + innerW - utf8DisplayWidth(countSuffix);
      front.putText(cx, y, countSuffix,
                    isActive ? theme.accentPattern : theme.fgMuted, rowBg);
    }
    ++y;
  }

  if (telemetryRows < 5)
    return;

  // Telemetry & Sparkline Panel at bottom of sidebar
  int ty = y0 + h - telemetryRows;
  front.drawHLine(1, ty++, innerW, "─", theme.border, theme.bgAlt);
  front.putText(1, ty++, " TELEMETRY", theme.fgMuted, theme.bgAlt, STYLE_BOLD,
                innerW);

  size_t curLines = snap.lines.size();
  const auto &opHist = log.getOpHistory();
  size_t curOps =
      opHist.empty()
          ? 0
          : opHist[std::min(snap.rawEventIdx, opHist.size() - 1)];

  // Ops & Lines metrics with live delta badges
  std::string opsStr = llvm::formatv("Ops: {0}", curOps).str();
  front.putText(2, ty, opsStr, theme.fgBright, theme.bgAlt, STYLE_BOLD);
  if (curEv.mutated && curEv.opDelta != 0) {
    std::string dStr = (curEv.opDelta > 0)
                           ? llvm::formatv(" (+{0})", curEv.opDelta).str()
                           : llvm::formatv(" ({0})", curEv.opDelta).str();
    RGB dCol = (curEv.opDelta > 0) ? theme.insertFg : theme.deleteFg;
    front.putText(2 + utf8DisplayWidth(opsStr), ty, dStr, dCol, theme.bgAlt,
                  STYLE_BOLD);
  }
  ++ty;

  std::string linesStr = llvm::formatv("Lines: {0}", curLines).str();
  front.putText(2, ty, linesStr, theme.fg, theme.bgAlt);
  if (curEv.mutated && curEv.lineDelta != 0) {
    std::string dStr = (curEv.lineDelta > 0)
                           ? llvm::formatv(" (+{0})", curEv.lineDelta).str()
                           : llvm::formatv(" ({0})", curEv.lineDelta).str();
    RGB dCol = (curEv.lineDelta > 0) ? theme.insertFg : theme.deleteFg;
    front.putText(2 + utf8DisplayWidth(linesStr), ty, dStr, dCol, theme.bgAlt);
  }
  ++ty;

  // Rewrite breakdown chips + elapsed compile timestamp
  std::string counts =
      llvm::formatv("◆{0} ✦{1} ✕{2} · {3}", snap.patternsSoFar, snap.foldsSoFar,
                    snap.dceSoFar, formatDuration(curEv.tsUs))
          .str();
  front.putText(2, ty++, truncateText(counts, innerW - 1), theme.accentPattern,
                theme.bgAlt);

  // Source provenance & DebugCounter tag index (keep :line:col and #index
  // visible even in narrow sidebars).
  if (ty < y0 + h && !curEv.sourceLoc.empty()) {
    std::string locLine = curEv.sourceLoc.formatShort();
    int maxW = innerW - 1;
    if (utf8DisplayWidth(locLine) > maxW && !curEv.sourceLoc.file.empty()) {
      std::string suffix =
          llvm::formatv(":{0}:{1}", curEv.sourceLoc.line, curEv.sourceLoc.col)
              .str();
      int nameBudget = std::max(1, maxW - utf8DisplayWidth(suffix));
      llvm::StringRef base = llvm::sys::path::filename(curEv.sourceLoc.file);
      locLine = truncateText(base.empty() ? llvm::StringRef(curEv.sourceLoc.file)
                                          : base,
                             nameBudget) +
                suffix;
    }
    front.putText(2, ty++, truncateText(locLine, maxW), theme.synSymbol,
                  theme.bgAlt);
  }
  if (ty < y0 + h && curEv.hasTagIndex && !curEv.tag.empty()) {
    std::string idxSuffix = llvm::formatv("#{0}", curEv.tagIndex).str();
    int tagBudget = std::max(1, innerW - 1 - utf8DisplayWidth(idxSuffix));
    std::string idxLine = truncateText(curEv.tag, tagBudget) + idxSuffix;
    front.putText(2, ty++, idxLine, theme.fgMuted, theme.bgAlt);
  }

  // Unicode block sparkline of IR op count over compilation
  if (ty + 1 < y0 + h) {
    static const char *kBlocks[8] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    const auto &hist = log.getOpHistory();
    size_t maxOps = 1;
    for (size_t v : hist)
      maxOps = std::max(maxOps, v);
    int sparkW = std::max(4, innerW - 2);
    front.putText(2, ty++, "IR Size Curve:", theme.fgMuted, theme.bgAlt);
    for (int sx = 0; sx < sparkW; ++sx) {
      size_t hi = (hist.size() <= 1)
                      ? 0
                      : (static_cast<size_t>(sx) * (hist.size() - 1)) /
                            std::max(1, sparkW - 1);
      size_t val = hist[hi];
      int level = static_cast<int>(
          std::lround(7.0 * static_cast<double>(val) / static_cast<double>(maxOps)));
      level = std::clamp(level, 0, 7);
      bool reached = (hi <= snap.rawEventIdx);
      RGB col = reached ? blendRGB(theme.accentIteration, theme.accentPrimary,
                                   static_cast<float>(sx) / sparkW)
                        : theme.border;
      front.putText(2 + sx, ty, kBlocks[level], col, theme.bgAlt);
    }
  }
}

void CinemaRenderer::drawCodeStage(const LayoutMetrics &L, const CinemaLog &log,
                                   const Director &director,
                                   const TransitionSnapshot &snap,
                                   const Theme &theme) {
  const CinemaEvent &ev = log.getEvents()[snap.rawEventIdx];
  RGB accent = theme.accentForKind(ev.kind);

  int gutterNumW = 4;
  int gutterMarkW = 2; // "┃ " or "+ " or "- "
  int codeTextX = L.codeX + gutterNumW + 1 + gutterMarkW;
  int codeTextW = std::max(8, L.codeWidth - gutterNumW - 1 - gutterMarkW - 1);

  int topLine = director.getCamera().getTopLine();
  int leftCol = director.getCamera().getLeftCol();
  int totalLines = static_cast<int>(snap.lines.size());

  for (int row = 0; row < L.codeHeight; ++row) {
    int lineIdx = topLine + row;
    int screenY = L.codeY + row;
    if (lineIdx < 0 || lineIdx >= totalLines) {
      // Subtle tilde for rows past end of IR
      front.putChar(L.codeX + gutterNumW - 1, screenY, '~', theme.border,
                    theme.bg);
      continue;
    }

    const DisplayLine &dl = snap.lines[lineIdx];

    // Compute smoothly blended row background & gutter marker
    RGB rowBg = theme.bg;
    RGB numFg = theme.fgMuted;
    RGB markFg = theme.border;
    const char *markGlyph = " ";
    uint8_t extraStyle = STYLE_NONE;

    if (dl.role == LineRole::Focused && dl.glow > 0.01f) {
      rowBg = blendRGB(theme.bg, theme.focusBg, dl.glow * 0.9f);
      markGlyph = "┃";
      markFg = blendRGB(theme.border, accent, dl.glow);
      numFg = blendRGB(theme.fgMuted, theme.fgBright, dl.glow);
    } else if (dl.role == LineRole::Deleted) {
      rowBg = blendRGB(theme.bg, theme.deleteBg, dl.glow);
      markGlyph = "−";
      markFg = theme.deleteFg;
      numFg = theme.deleteFg;
      extraStyle = STYLE_STRIKE | STYLE_DIM;
    } else if (dl.role == LineRole::Inserted) {
      rowBg = blendRGB(theme.bg, theme.insertBg, dl.glow);
      markGlyph = (dl.glow > 0.15f) ? "+" : " ";
      markFg = blendRGB(theme.border, theme.insertFg, dl.glow);
      numFg = blendRGB(theme.fgMuted, theme.insertFg, dl.glow);
    }

    front.fillRect(L.codeX, screenY, L.codeWidth, 1, theme.fg, rowBg);

    // Line number column
    if (dl.lineNumber > 0) {
      char numBuf[16];
      std::snprintf(numBuf, sizeof(numBuf), "%4zu", dl.lineNumber);
      front.putText(L.codeX, screenY, numBuf, numFg, rowBg);
    } else {
      front.putText(L.codeX, screenY, "   ·", numFg, rowBg);
    }

    // Gutter indicator
    front.putText(L.codeX + gutterNumW + 1, screenY, markGlyph, markFg, rowBg,
                  STYLE_BOLD);

    // Syntax-highlighted MLIR line (UTF-8 codepoint-aware with left-to-right
    // wipe reveal on inserted lines)
    std::vector<HighlightSpan> spans = highlightMLIRLine(dl.text, theme);
    int totalCols = utf8DisplayWidth(dl.text);
    int maxRevealCols = totalCols;
    if (dl.role == LineRole::Inserted && dl.revealFrac < 0.999f) {
      maxRevealCols = static_cast<int>(
          std::ceil(static_cast<float>(totalCols) * dl.revealFrac));
    }

    int displayCol = 0;
    for (const HighlightSpan &sp : spans) {
      size_t bytePos = sp.start;
      size_t byteEnd = std::min(sp.start + sp.len, dl.text.size());
      while (bytePos < byteEnd) {
        size_t cpLen = utf8CharLen(static_cast<unsigned char>(dl.text[bytePos]));
        if (bytePos + cpLen > dl.text.size())
          cpLen = dl.text.size() - bytePos;

        if (displayCol >= maxRevealCols)
          break;

        int col = displayCol - leftCol;
        if (col >= 0 && col < codeTextW) {
          RGB fg = sp.fg;
          if (dl.role == LineRole::Deleted)
            fg = blendRGB(sp.fg, theme.deleteFg, 0.65f * dl.glow);
          else if (dl.role == LineRole::Inserted && dl.glow > 0.3f)
            fg = blendRGB(sp.fg, theme.insertFg, 0.30f * dl.glow);

          // Leading wipe sparkle on freshly revealed edge of inserted line
          uint8_t st = sp.style | extraStyle;
          if (dl.role == LineRole::Inserted && dl.revealFrac < 0.98f &&
              displayCol + 2 >= maxRevealCols) {
            fg = theme.fgBright;
            st |= STYLE_BOLD;
          }

          front.putCell(codeTextX + col, screenY, dl.text.data() + bytePos,
                        cpLen, fg, rowBg, st);
        }

        bytePos += cpLen;
        ++displayCol;
      }
      if (displayCol >= maxRevealCols)
        break;
    }
  }

  // Subtle scroll-context indicators at top/bottom edges of stage
  if (topLine > 0) {
    std::string upHint = llvm::formatv(" ▲ {0} lines above ", topLine).str();
    int hx = L.codeX + L.codeWidth - utf8DisplayWidth(upHint) - 2;
    front.putText(hx, L.codeY, upHint, theme.fgMuted, theme.bgPill);
  }
  int below = totalLines - (topLine + L.codeHeight);
  if (below > 0) {
    std::string dnHint = llvm::formatv(" ▼ {0} lines below ", below).str();
    int hx = L.codeX + L.codeWidth - utf8DisplayWidth(dnHint) - 2;
    front.putText(hx, L.codeY + L.codeHeight - 1, dnHint, theme.fgMuted,
                  theme.bgPill);
  }

  // Floating Action Callout Pill (during Focus & Morph phases)
  if ((snap.phase == BeatPhase::Focus || snap.phase == BeatPhase::Morph) &&
      ev.type == EventType::Frame && L.codeWidth >= 42) {
    std::string pill = std::string(" ") + kindGlyph(ev.kind) + " " +
                       kindBadgeLabel(ev.kind).str() + " · " + ev.prettyName;
    if (ev.lineDelta != 0) {
      pill += (ev.lineDelta > 0)
                  ? llvm::formatv(" (+{0}L)", ev.lineDelta).str()
                  : llvm::formatv(" ({0}L)", ev.lineDelta).str();
    }
    pill += " ";
    int maxPillW = std::min(L.codeWidth - 6, 58);
    pill = truncateText(pill, maxPillW);
    int pw = utf8DisplayWidth(pill);
    int px = L.codeX + L.codeWidth - pw - 2;
    int py = L.codeY + (topLine > 0 ? 1 : 0);
    front.putText(px, py, pill, theme.bgHeader, accent, STYLE_BOLD);
  }

  // Sleek Pass Chapter Banner overlay on PassBegin
  if (snap.phase == BeatPhase::PassCard && ev.type == EventType::PassBegin &&
      L.codeWidth >= 40 && L.codeHeight >= 7) {
    float cardAlpha = std::sin(snap.beatProgress * 3.1415926f);
    if (cardAlpha > 0.15f) {
      int boxW = std::min(L.codeWidth - 6, 56);
      int bx = L.codeX + (L.codeWidth - boxW) / 2;
      int by = L.codeY + 1;
      RGB boxBg = blendRGB(theme.bg, theme.bgHeader, 0.92f);
      RGB borderCol = blendRGB(theme.border, theme.accentPrimary, cardAlpha);

      front.fillRect(bx, by, boxW, 4, theme.fgBright, boxBg);
      front.putText(bx, by, "╭", borderCol, boxBg);
      front.drawHLine(bx + 1, by, boxW - 2, "─", borderCol, boxBg);
      front.putText(bx + boxW - 1, by, "╮", borderCol, boxBg);

      front.putText(bx, by + 1, "│", borderCol, boxBg);
      front.putText(bx + boxW - 1, by + 1, "│", borderCol, boxBg);
      std::string hdr =
          " ▶ ENTERING PASS  " + truncateText(ev.prettyName, boxW - 21);
      front.putText(bx + 1, by + 1, hdr, theme.fgBright, boxBg, STYLE_BOLD,
                    boxW - 3);

      front.putText(bx, by + 2, "│", borderCol, boxBg);
      front.putText(bx + boxW - 1, by + 2, "│", borderCol, boxBg);
      std::string sub = "   ";
      if (!ev.detail.empty())
        sub += ev.detail;
      if (!ev.symbol.empty())
        sub += "  on " + ev.symbol;
      front.putText(bx + 1, by + 2, truncateText(sub, boxW - 3),
                    theme.accentPattern, boxBg, STYLE_NONE, boxW - 3);

      front.putText(bx, by + 3, "╰", borderCol, boxBg);
      front.drawHLine(bx + 1, by + 3, boxW - 2, "─", borderCol, boxBg);
      front.putText(bx + boxW - 1, by + 3, "╯", borderCol, boxBg);
    }
  }
}

void CinemaRenderer::drawMinimap(const LayoutMetrics &L, const Director &director,
                                 const TransitionSnapshot &snap,
                                 const Theme &theme) {
  int mx = L.codeX + L.codeWidth;
  int mw = L.minimapWidth;
  int y0 = L.codeY;
  int h = L.codeHeight;

  front.drawVLine(mx, y0, h, "│", theme.border, theme.bg);
  front.fillRect(mx + 1, y0, mw - 1, h, theme.minimapDot, theme.bgAlt);

  int totalLines = static_cast<int>(snap.lines.size());
  if (totalLines <= 0 || mw <= 3)
    return;

  int topLine = director.getCamera().getTopLine();
  int botLine = topLine + L.codeHeight;
  int mapCols = mw - 3;
  int maxSubY = h * 2; // 2 vertical sub-pixels per row via half-blocks ▀▄█

  float linesPerSubRow =
      std::max(1.0f, static_cast<float>(totalLines) / static_cast<float>(maxSubY));

  auto sampleSubRow = [&](int subRow, int col, bool &filled, LineRole &role) {
    filled = false;
    role = LineRole::Normal;
    int docLine = static_cast<int>(std::floor(subRow * linesPerSubRow));
    if (docLine < 0 || docLine >= totalLines)
      return;
    const DisplayLine &dl = snap.lines[docLine];
    role = dl.role;
    size_t firstNonSpace = dl.text.find_first_not_of(" \t");
    if (firstNonSpace == std::string::npos)
      return;
    size_t lastNonSpace = dl.text.find_last_not_of(" \t");
    int cStart = static_cast<int>((firstNonSpace * mapCols) / 76);
    int cEnd = std::max(cStart, static_cast<int>((lastNonSpace * mapCols) / 76));
    if (col >= cStart && col <= cEnd)
      filled = true;
  };

  auto roleColor = [&](LineRole role, bool inViewport) -> RGB {
    if (role == LineRole::Inserted)
      return theme.insertFg;
    if (role == LineRole::Deleted)
      return theme.deleteFg;
    if (role == LineRole::Focused)
      return theme.minimapChanged;
    if (inViewport)
      return blendRGB(theme.minimapDot, theme.fg, 0.35f);
    return theme.minimapDot;
  };

  for (int row = 0; row < h; ++row) {
    int lineStart = static_cast<int>(std::floor(row * 2 * linesPerSubRow));
    int lineEnd = static_cast<int>(std::ceil((row + 1) * 2 * linesPerSubRow));
    bool inViewport = (lineEnd >= topLine && lineStart < botLine);
    RGB cellBg = inViewport ? theme.minimapViewportBg : theme.bgAlt;

    // Viewport rail bar on the left edge of minimap
    if (inViewport)
      front.putText(mx + 1, y0 + row, "┃", theme.accentPrimary, cellBg,
                    STYLE_BOLD);
    else
      front.putChar(mx + 1, y0 + row, ' ', theme.border, cellBg);

    for (int cx = 0; cx < mapCols; ++cx) {
      bool topOn = false, botOn = false;
      LineRole topRole = LineRole::Normal, botRole = LineRole::Normal;
      sampleSubRow(row * 2, cx, topOn, topRole);
      sampleSubRow(row * 2 + 1, cx, botOn, botRole);

      if (!topOn && !botOn) {
        front.putChar(mx + 2 + cx, y0 + row, ' ', theme.minimapDot, cellBg);
      } else if (topOn && botOn) {
        RGB topCol = roleColor(topRole, inViewport);
        RGB botCol = roleColor(botRole, inViewport);
        if (topCol == botCol)
          front.putCell(mx + 2 + cx, y0 + row, "█", 3, topCol, cellBg);
        else
          front.putCell(mx + 2 + cx, y0 + row, "▀", 3, topCol, botCol);
      } else if (topOn) {
        front.putCell(mx + 2 + cx, y0 + row, "▀", 3,
                      roleColor(topRole, inViewport), cellBg);
      } else {
        front.putCell(mx + 2 + cx, y0 + row, "▄", 3,
                      roleColor(botRole, inViewport), cellBg);
      }
    }
  }
}

void CinemaRenderer::drawFooter(const LayoutMetrics &L, const CinemaLog &log,
                                const Director &director,
                                const TransitionSnapshot &snap,
                                const Theme &theme, const RenderOptions &opts) {
  int fy = L.height - 1;
  front.fillRect(0, fy, L.width, 1, theme.fgMuted, theme.bgHeader);

  int topL = director.getCamera().getTopLine() + 1;
  int botL = std::min<int>(snap.lines.size(), topL + L.codeHeight - 1);
  std::string rightInfo =
      llvm::formatv(" L{0}-{1}/{2} · {3} ", topL, std::max(topL, botL),
                    snap.lines.size(), theme.name)
          .str();
  int rightX = L.width - utf8DisplayWidth(rightInfo);

  int x = 1;
  if (opts.showKeyhints) {
    struct Hint {
      const char *key;
      const char *desc;
    };
    static constexpr Hint kHints[] = {
        {"Space", "Play/Pause"},
        {"←/→", "Step"},
        {"[/]", "Pass"},
        {"+/-", "Speed"},
        {"g", "Granularity"},
        {"t", "Theme"},
        {"p", "Panel"},
        {"m", "Map"},
        {"r", "Restart"},
        {"q", "Quit"},
    };
    for (const Hint &h : kHints) {
      int needed = utf8DisplayWidth(h.key) + utf8DisplayWidth(h.desc) + 4;
      if (x + needed >= rightX - 1)
        break;
      front.putText(x, fy, std::string(" ") + h.key + " ", theme.fgBright,
                    theme.bgPill, STYLE_BOLD);
      x += utf8DisplayWidth(h.key) + 2;
      front.putText(x, fy, std::string(" ") + h.desc + " ", theme.fgMuted,
                    theme.bgHeader);
      x += utf8DisplayWidth(h.desc) + 2;
    }
  } else {
    const CinemaHeader &hdr = log.getHeader();
    const CinemaEvent &ev = log.getEvents()[snap.rawEventIdx];
    std::string status = hdr.tool.empty() ? "mlir-opt" : hdr.tool;
    if (!hdr.input.empty())
      status += " · " + hdr.input;
    if (!ev.symbol.empty())
      status += " · " + ev.symbol;
    if (!ev.sourceLoc.empty())
      status += " · " + ev.sourceLoc.formatShort();
    status += llvm::formatv(" · {0} rewrites · {1}", snap.totalRewritesSoFar,
                            formatDuration(ev.tsUs))
                  .str();
    int budget = std::max(0, rightX - x - 1);
    front.putText(x, fy, truncateText(status, budget), theme.fgMuted,
                  theme.bgHeader);
    x += std::min(budget, utf8DisplayWidth(status));
  }

  if (rightX > x)
    front.putText(rightX, fy, rightInfo, theme.fgMuted, theme.bgHeader);
}
