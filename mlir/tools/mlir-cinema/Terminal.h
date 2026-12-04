//===- Terminal.h - POSIX Raw Terminal & Input Handling ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_TERMINAL_H
#define MLIR_TOOLS_MLIR_CINEMA_TERMINAL_H

#include "llvm/ADT/StringRef.h"
#include <utility>

namespace mlir::cinema {

enum class Key {
  None,
  Quit,
  Space,
  Left,
  Right,
  Up,
  Down,
  PrevPass,
  NextPass,
  SpeedUp,
  SpeedDown,
  CycleTheme,
  CycleFilter,
  ToggleSidebar,
  ToggleMinimap,
  Restart,
};

/// RAII manager for raw terminal mode, alternate screen buffer, cursor hiding,
/// window size queries, and safe restoration on exit or signal.
class TerminalSession {
public:
  TerminalSession();
  ~TerminalSession();

  TerminalSession(const TerminalSession &) = delete;
  TerminalSession &operator=(const TerminalSession &) = delete;

  bool enter();
  void leave();

  /// Return `{cols, rows}` of the terminal (with sensible fallback).
  std::pair<int, int> getSize() const;

  /// Return true if a SIGWINCH resize occurred since the last check.
  bool consumeResized();

  /// Return true if SIGINT/SIGTERM requested graceful exit.
  bool shouldQuit() const;

  /// Non-blocking poll for keyboard input (waits up to `timeoutMs` ms).
  Key pollKey(int timeoutMs);

  /// Write raw ANSI bytes to stdout.
  void writeOutput(llvm::StringRef data);

private:
  bool active = false;
};

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_TERMINAL_H
