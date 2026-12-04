//===- SyntaxHighlighter.cpp - MLIR IR Lexical Highlighter ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SyntaxHighlighter.h"
#include "llvm/ADT/StringSwitch.h"
#include <cctype>

using namespace mlir::cinema;

static bool isIdentStart(char c) {
  return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

static bool isIdentChar(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$';
}

static bool isSSAChar(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' ||
         c == '#' || c == '$' || c == '-';
}

static bool isBuiltinScalarType(llvm::StringRef tok) {
  if (tok == "index" || tok == "none" || tok == "f16" || tok == "bf16" ||
      tok == "f32" || tok == "f64" || tok == "f80" || tok == "f128" ||
      tok == "tf32" || tok == "tensor" || tok == "memref" || tok == "vector" ||
      tok == "complex" || tok == "tuple" || tok == "ranked_tensor")
    return true;
  if (tok.size() >= 2 && (tok[0] == 'i' || tok[0] == 'f')) {
    return llvm::all_of(tok.drop_front(), [](char c) {
      return std::isdigit(static_cast<unsigned char>(c));
    });
  }
  if (tok.size() >= 3 && (tok.starts_with("si") || tok.starts_with("ui"))) {
    return llvm::all_of(tok.drop_front(2), [](char c) {
      return std::isdigit(static_cast<unsigned char>(c));
    });
  }
  return false;
}

static bool isMLIRKeyword(llvm::StringRef tok) {
  return llvm::StringSwitch<bool>(tok)
      .Cases({"module", "func", "return", "ins", "outs", "iter_args", "to",
              "step", "attributes", "dense", "dense_resource", "affine_map",
              "affine_set", "loc", "true", "false", "private", "public",
              "nested", "parallel", "reduction", "indexing_maps",
              "iterator_types", "sym_visibility", "unit", "undef", "poison",
              "else", "then", "do", "yield"},
             true)
      .Default(false);
}

std::vector<HighlightSpan> mlir::cinema::highlightMLIRLine(llvm::StringRef line,
                                                           const Theme &theme) {
  std::vector<HighlightSpan> spans;
  const size_t n = line.size();
  size_t i = 0;

  auto push = [&](size_t start, size_t len, RGB fg,
                  uint8_t style = STYLE_NONE) {
    if (len == 0)
      return;
    spans.push_back({start, len, fg, style});
  };

  while (i < n) {
    char c = line[i];

    // Whitespace
    if (c == ' ' || c == '\t') {
      size_t start = i;
      while (i < n && (line[i] == ' ' || line[i] == '\t'))
        ++i;
      push(start, i - start, theme.fg);
      continue;
    }

    // Line comment
    if (c == '/' && i + 1 < n && line[i + 1] == '/') {
      push(i, n - i, theme.synComment, STYLE_ITALIC);
      break;
    }

    // String literal
    if (c == '"') {
      size_t start = i++;
      while (i < n) {
        if (line[i] == '\\' && i + 1 < n) {
          i += 2;
          continue;
        }
        if (line[i] == '"') {
          ++i;
          break;
        }
        ++i;
      }
      push(start, i - start, theme.synString);
      continue;
    }

    // SSA value (%foo, %c-1_i32, %0:2)
    if (c == '%') {
      size_t start = i++;
      while (i < n && isSSAChar(line[i])) {
        if (line[i] == '-' && i + 1 < n && line[i + 1] == '>')
          break;
        ++i;
      }
      push(start, i - start, theme.synSSA);
      continue;
    }

    // Symbol (@matmul, @"escaped\"name")
    if (c == '@') {
      size_t start = i++;
      if (i < n && line[i] == '"') {
        ++i;
        while (i < n) {
          if (line[i] == '\\' && i + 1 < n) {
            i += 2;
            continue;
          }
          if (line[i] == '"') {
            ++i;
            break;
          }
          ++i;
        }
      } else {
        while (i < n &&
               (isIdentChar(line[i]) || line[i] == '.' || line[i] == '-')) {
          if (line[i] == '-' && i + 1 < n && line[i + 1] == '>')
            break;
          ++i;
        }
      }
      push(start, i - start, theme.synSymbol, STYLE_BOLD);
      continue;
    }

    // Block label (^bb0, ^loop-header)
    if (c == '^') {
      size_t start = i++;
      while (i < n &&
             (isIdentChar(line[i]) || line[i] == '.' || line[i] == '-')) {
        if (line[i] == '-' && i + 1 < n && line[i + 1] == '>')
          break;
        ++i;
      }
      push(start, i - start, theme.synBlock, STYLE_BOLD);
      continue;
    }

    // Attribute alias (#map, #affine-map)
    if (c == '#') {
      size_t start = i++;
      while (i < n && (isIdentChar(line[i]) || line[i] == '.' ||
                       line[i] == ':' || line[i] == '-')) {
        if (line[i] == '-' && i + 1 < n && line[i + 1] == '>')
          break;
        ++i;
      }
      push(start, i - start, theme.synAttr);
      continue;
    }

    // Dialect type (!llvm.ptr, !pdl.operation)
    if (c == '!') {
      size_t start = i++;
      while (i < n && (isIdentChar(line[i]) || line[i] == '.' ||
                       line[i] == ':' || line[i] == '-')) {
        if (line[i] == '-' && i + 1 < n && line[i + 1] == '>')
          break;
        ++i;
      }
      push(start, i - start, theme.synType);
      continue;
    }

    // Dynamic shaped dimension list starting with `?x...` (e.g. `?x16xf32`)
    if (c == '?' && i + 1 < n && line[i + 1] == 'x') {
      size_t start = i;
      while (i < n && (std::isalnum(static_cast<unsigned char>(line[i])) ||
                       line[i] == '?' || line[i] == '_'))
        ++i;
      push(start, i - start, theme.synType);
      continue;
    }

    // Numbers (integers, floats, hex) and shaped dimension lists (`16x32xf32`)
    if (std::isdigit(static_cast<unsigned char>(c)) ||
        (c == '-' && i + 1 < n &&
         std::isdigit(static_cast<unsigned char>(line[i + 1])))) {
      size_t start = i++;
      if (line[start] == '0' && i < n && (line[i] == 'x' || line[i] == 'X')) {
        ++i;
        while (i < n && std::isxdigit(static_cast<unsigned char>(line[i])))
          ++i;
        push(start, i - start, theme.synNumber);
        continue;
      }
      while (i < n && (std::isdigit(static_cast<unsigned char>(line[i])) ||
                       line[i] == '.'))
        ++i;
      // Shaped type dimension sequence like `16x32xf32` or `4x?xi32`
      if (line[start] != '-' && i < n && line[i] == 'x' && i + 1 < n &&
          (std::isdigit(static_cast<unsigned char>(line[i + 1])) ||
           line[i + 1] == '?' || line[i + 1] == 'f' || line[i + 1] == 'i' ||
           line[i + 1] == 'b' || line[i + 1] == 's' || line[i + 1] == 'u')) {
        while (i < n && (std::isalnum(static_cast<unsigned char>(line[i])) ||
                         line[i] == '?' || line[i] == '_'))
          ++i;
        push(start, i - start, theme.synType);
        continue;
      }
      if (i < n && (line[i] == 'e' || line[i] == 'E')) {
        ++i;
        if (i < n && (line[i] == '+' || line[i] == '-'))
          ++i;
        while (i < n && std::isdigit(static_cast<unsigned char>(line[i])))
          ++i;
      }
      push(start, i - start, theme.synNumber);
      continue;
    }

    // Identifiers, dialect.op names, keywords, types
    if (isIdentStart(c)) {
      size_t start = i++;
      while (i < n && isIdentChar(line[i]))
        ++i;
      llvm::StringRef head = line.substr(start, i - start);

      // Dialect-qualified operation (`linalg.matmul`, `arith.addi`, `func.func`)
      if (i < n && line[i] == '.' && i + 1 < n && isIdentStart(line[i + 1])) {
        size_t dotPos = i++;
        size_t opStart = i;
        while (i < n && (isIdentChar(line[i]) || line[i] == '.'))
          ++i;
        push(start, dotPos - start, theme.synDialect);
        push(dotPos, 1, theme.synPunct);
        push(opStart, i - opStart, theme.synOp, STYLE_BOLD);
        continue;
      }

      if (isBuiltinScalarType(head)) {
        push(start, head.size(), theme.synType);
      } else if (isMLIRKeyword(head)) {
        push(start, head.size(), theme.synKeyword, STYLE_BOLD);
      } else {
        push(start, head.size(), theme.fg);
      }
      continue;
    }

    // Arrow `->`
    if (c == '-' && i + 1 < n && line[i + 1] == '>') {
      push(i, 2, theme.synPunct, STYLE_BOLD);
      i += 2;
      continue;
    }

    // Punctuation / delimiters
    if (c == '{' || c == '}' || c == '(' || c == ')' || c == '[' || c == ']' ||
        c == '<' || c == '>' || c == '=' || c == ':' || c == ',' || c == ';') {
      push(i, 1, theme.synPunct);
      ++i;
      continue;
    }

    push(i, 1, theme.fg);
    ++i;
  }

  return spans;
}
