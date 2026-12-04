//===- Theme.h - Truecolor Themes for MLIR Cinema ---------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_THEME_H
#define MLIR_TOOLS_MLIR_CINEMA_THEME_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <algorithm>
#include <cstdint>

namespace mlir::cinema {

struct RGB {
  uint8_t r = 0;
  uint8_t g = 0;
  uint8_t b = 0;

  constexpr bool operator==(const RGB &o) const {
    return r == o.r && g == o.g && b == o.b;
  }
  constexpr bool operator!=(const RGB &o) const { return !(*this == o); }
};

inline RGB blendRGB(RGB a, RGB b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  auto mix = [t](uint8_t x, uint8_t y) -> uint8_t {
    float v = static_cast<float>(x) + (static_cast<float>(y) - x) * t;
    return static_cast<uint8_t>(std::clamp(v + 0.5f, 0.0f, 255.0f));
  };
  return {mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b)};
}

struct Theme {
  llvm::StringLiteral name;

  // Surfaces & chrome
  RGB bg;
  RGB bgAlt;       // Sidebar / subtle panel
  RGB bgHeader;    // Top & bottom cinema bars
  RGB bgPill;      // Badge / keyhint pill background
  RGB border;      // Subtle box dividers
  RGB fg;          // Default code foreground
  RGB fgMuted;     // Secondary metadata / line numbers
  RGB fgBright;    // Emphasized headers / titles

  // Brand & action accents
  RGB accentPrimary;    // Pass / brand glow
  RGB accentPattern;    // Pattern rewrite
  RGB accentFold;       // Constant folding
  RGB accentDCE;        // Dead code elimination
  RGB accentConversion; // Dialect conversion
  RGB accentIteration;  // Iteration / CFG simplify

  // Diff & focus glow colors
  RGB focusBg;
  RGB insertBg;
  RGB insertFg;
  RGB deleteBg;
  RGB deleteFg;

  // Minimap
  RGB minimapDot;
  RGB minimapViewportBg;
  RGB minimapChanged;

  // MLIR syntax highlighting
  RGB synComment;
  RGB synString;
  RGB synNumber;
  RGB synSSA;
  RGB synSymbol;
  RGB synBlock;
  RGB synDialect;
  RGB synOp;
  RGB synType;
  RGB synAttr;
  RGB synKeyword;
  RGB synPunct;

  RGB accentForKind(llvm::StringRef kind) const;
};

llvm::ArrayRef<Theme> getAvailableThemes();
const Theme &getThemeByName(llvm::StringRef name);
size_t getThemeIndex(llvm::StringRef name);

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_THEME_H
