//===- SyntaxHighlighter.h - MLIR IR Lexical Highlighter --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_SYNTAXHIGHLIGHTER_H
#define MLIR_TOOLS_MLIR_CINEMA_SYNTAXHIGHLIGHTER_H

#include "Theme.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <vector>

namespace mlir::cinema {

enum StyleFlags : uint8_t {
  STYLE_NONE = 0,
  STYLE_BOLD = 1 << 0,
  STYLE_DIM = 1 << 1,
  STYLE_ITALIC = 1 << 2,
  STYLE_UNDERLINE = 1 << 3,
  STYLE_STRIKE = 1 << 4,
};

struct HighlightSpan {
  size_t start = 0;
  size_t len = 0;
  RGB fg;
  uint8_t style = STYLE_NONE;
};

/// Highlight a single line of MLIR textual IR into contiguous styled spans.
std::vector<HighlightSpan> highlightMLIRLine(llvm::StringRef line,
                                             const Theme &theme);

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_SYNTAXHIGHLIGHTER_H
