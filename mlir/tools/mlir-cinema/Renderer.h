//===- Renderer.h - Double-Buffered Truecolor TUI Renderer ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_RENDERER_H
#define MLIR_TOOLS_MLIR_CINEMA_RENDERER_H

#include "CinemaLog.h"
#include "Director.h"
#include "SyntaxHighlighter.h"
#include "Theme.h"
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mlir::cinema {

struct Cell {
  char utf8[8] = {' ', 0, 0, 0, 0, 0, 0, 0};
  RGB fg;
  RGB bg;
  uint8_t style = STYLE_NONE;

  void setAscii(char c) {
    utf8[0] = c;
    utf8[1] = 0;
  }
  void setGlyph(const char *s, size_t len) {
    size_t n = std::min<size_t>(len, 7);
    std::memcpy(utf8, s, n);
    utf8[n] = 0;
  }
  bool operator==(const Cell &o) const {
    return fg == o.fg && bg == o.bg && style == o.style &&
           std::strcmp(utf8, o.utf8) == 0;
  }
  bool operator!=(const Cell &o) const { return !(*this == o); }
};

struct RenderOptions {
  bool showSidebar = true;
  bool showMinimap = true;
  bool showKeyhints = true; // Interactive keybindings in footer (false for .cast)
  bool syncOutput = true;   // Wrap frame diff in DEC 2026 synchronized output
};

struct LayoutMetrics {
  int width = 120;
  int height = 36;
  int headerRows = 3;
  int footerRows = 1;
  int sidebarWidth = 0;
  int minimapWidth = 0;
  int codeX = 0;
  int codeY = 3;
  int codeWidth = 120;
  int codeHeight = 32;
};

class ScreenBuffer {
public:
  ScreenBuffer(int w = 120, int h = 36);

  void resize(int w, int h);
  int width() const { return cols; }
  int height() const { return rows; }

  void clear(RGB fg, RGB bg);
  void putCell(int x, int y, const char *utf8, size_t len, RGB fg, RGB bg,
               uint8_t style = STYLE_NONE);
  void putChar(int x, int y, char c, RGB fg, RGB bg,
               uint8_t style = STYLE_NONE);
  void putText(int x, int y, llvm::StringRef utf8Text, RGB fg, RGB bg,
               uint8_t style = STYLE_NONE, int maxWidth = -1);
  void fillRect(int x, int y, int w, int h, RGB fg, RGB bg);
  void drawHLine(int x, int y, int w, const char *glyph, RGB fg, RGB bg);
  void drawVLine(int x, int y, int h, const char *glyph, RGB fg, RGB bg);

  const Cell &at(int x, int y) const { return cells[y * cols + x]; }

  /// Emit ANSI escape sequences updating only changed cells relative to `prev`
  /// (or emitting the entire screen when `fullRedraw` is true).
  std::string flushDiff(const ScreenBuffer *prev, bool fullRedraw,
                        bool syncOutput) const;

  /// Render plain text (no ANSI escapes) for testing / inspection.
  std::string toPlainText() const;

private:
  int cols = 0;
  int rows = 0;
  std::vector<Cell> cells;
};

/// Renders a complete MLIR Cinema frame (Header, Pipeline Timeline Sidebar,
/// Syntax-Highlighted IR Stage with Choreographed Diffs & Callouts, Unicode
/// Half-Block Code Minimap, and Footer) into a double-buffered `ScreenBuffer`.
class CinemaRenderer {
public:
  CinemaRenderer(int width, int height);

  void resize(int width, int height);
  LayoutMetrics computeLayout(const RenderOptions &opts) const;

  /// Compose the next frame and return the ANSI byte stream to write to the
  /// terminal (or `.cast` stream).
  std::string renderFrame(const CinemaLog &log, const Director &director,
                          const TransitionSnapshot &snap, const Theme &theme,
                          const RenderOptions &opts, bool forceFullRedraw = false);

  /// Return the most recently composed screen buffer (for plain-text dumps).
  const ScreenBuffer &getCurrentBuffer() const { return front; }

  void invalidatePrev() { hasPrev = false; }

private:
  void drawHeader(const LayoutMetrics &L, const CinemaLog &log,
                  const Director &director, const TransitionSnapshot &snap,
                  const Theme &theme);
  void drawSidebar(const LayoutMetrics &L, const CinemaLog &log,
                   const TransitionSnapshot &snap, const Theme &theme);
  void drawCodeStage(const LayoutMetrics &L, const CinemaLog &log,
                     const Director &director, const TransitionSnapshot &snap,
                     const Theme &theme);
  void drawMinimap(const LayoutMetrics &L, const Director &director,
                   const TransitionSnapshot &snap, const Theme &theme);
  void drawFooter(const LayoutMetrics &L, const CinemaLog &log,
                  const Director &director, const TransitionSnapshot &snap,
                  const Theme &theme, const RenderOptions &opts);

  ScreenBuffer front;
  ScreenBuffer back;
  bool hasPrev = false;
};

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_RENDERER_H
