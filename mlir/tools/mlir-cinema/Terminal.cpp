//===- Terminal.cpp - Raw Terminal & Input Handling -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Terminal.h"
#include <csignal>
#include <cstdio>

#if !defined(_WIN32)
#include <cerrno>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#endif

using namespace mlir::cinema;

#if !defined(_WIN32)

static volatile std::sig_atomic_t gResized = 0;
static volatile std::sig_atomic_t gQuitRequested = 0;
static struct termios gOrigTermios;
static bool gHasOrigTermios = false;
static void (*gPrevSigWinch)(int) = SIG_DFL;
static void (*gPrevSigInt)(int) = SIG_DFL;
static void (*gPrevSigTerm)(int) = SIG_DFL;

static void handleWinch(int) { gResized = 1; }

static void handleTermSignal(int) { gQuitRequested = 1; }

static void writeAll(int fd, const char *data, size_t len) {
  while (len > 0) {
    ssize_t n = ::write(fd, data, len);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      break;
    }
    if (n == 0)
      break;
    data += n;
    len -= static_cast<size_t>(n);
  }
}

static bool readByteWithTimeout(int fd, char &out, int timeoutUs) {
  fd_set rfds;
  FD_ZERO(&rfds);
  FD_SET(fd, &rfds);
  struct timeval tv {0, timeoutUs};
  int ready = ::select(fd + 1, &rfds, nullptr, nullptr, &tv);
  if (ready <= 0)
    return false;
  return ::read(fd, &out, 1) == 1;
}

TerminalSession::TerminalSession() = default;

TerminalSession::~TerminalSession() { leave(); }

bool TerminalSession::enter() {
  if (active)
    return true;
  if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO))
    return false;
  if (::tcgetattr(STDIN_FILENO, &gOrigTermios) != 0)
    return false;
  gHasOrigTermios = true;

  struct termios raw = gOrigTermios;
  raw.c_iflag &= ~(ICRNL | IXON | BRKINT | INPCK | ISTRIP);
  raw.c_oflag &= ~(OPOST);
  raw.c_cflag |= (CS8);
  raw.c_lflag &= ~(ECHO | ICANON | IEXTEN | ISIG);
  raw.c_cc[VMIN] = 0;
  raw.c_cc[VTIME] = 0;
  if (::tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0)
    return false;

  gResized = 0;
  gQuitRequested = 0;
  gPrevSigWinch = std::signal(SIGWINCH, handleWinch);
  gPrevSigInt = std::signal(SIGINT, handleTermSignal);
  gPrevSigTerm = std::signal(SIGTERM, handleTermSignal);

  // Enter alternate screen buffer, hide cursor, clear screen.
  const char *initSeq = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H";
  writeAll(STDOUT_FILENO, initSeq, std::char_traits<char>::length(initSeq));
  active = true;
  return true;
}

void TerminalSession::leave() {
  if (!active)
    return;
  active = false;
  const char *exitSeq = "\x1b[0m\x1b[?25h\x1b[?1049l";
  writeAll(STDOUT_FILENO, exitSeq, std::char_traits<char>::length(exitSeq));
  if (gHasOrigTermios)
    ::tcsetattr(STDIN_FILENO, TCSAFLUSH, &gOrigTermios);
  std::signal(SIGWINCH, gPrevSigWinch);
  std::signal(SIGINT, gPrevSigInt);
  std::signal(SIGTERM, gPrevSigTerm);
}

std::pair<int, int> TerminalSession::getSize() const {
  struct winsize ws {};
  if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 &&
      ws.ws_row > 0)
    return {ws.ws_col, ws.ws_row};
  return {120, 36};
}

bool TerminalSession::consumeResized() {
  if (!gResized)
    return false;
  gResized = 0;
  return true;
}

bool TerminalSession::shouldQuit() const { return gQuitRequested != 0; }

void TerminalSession::writeOutput(llvm::StringRef data) {
  writeAll(STDOUT_FILENO, data.data(), data.size());
}

Key TerminalSession::pollKey(int timeoutMs) {
  fd_set rfds;
  FD_ZERO(&rfds);
  FD_SET(STDIN_FILENO, &rfds);

  struct timeval tv {};
  tv.tv_sec = timeoutMs / 1000;
  tv.tv_usec = (timeoutMs % 1000) * 1000;

  int ready = ::select(STDIN_FILENO + 1, &rfds, nullptr, nullptr, &tv);
  if (ready <= 0)
    return Key::None;

  char ch = 0;
  if (::read(STDIN_FILENO, &ch, 1) <= 0)
    return Key::None;

  if (ch == 'q' || ch == 'Q' || ch == 3) // Ctrl-C
    return Key::Quit;
  if (ch == ' ')
    return Key::Space;
  if (ch == '[')
    return Key::PrevPass;
  if (ch == ']')
    return Key::NextPass;
  if (ch == '+' || ch == '=')
    return Key::SpeedUp;
  if (ch == '-' || ch == '_')
    return Key::SpeedDown;
  if (ch == 't' || ch == 'T')
    return Key::CycleTheme;
  if (ch == 'g' || ch == 'G')
    return Key::CycleFilter;
  if (ch == 'p' || ch == 'P')
    return Key::ToggleSidebar;
  if (ch == 'm' || ch == 'M')
    return Key::ToggleMinimap;
  if (ch == 'r' || ch == 'R')
    return Key::Restart;
  if (ch == 'j')
    return Key::Down;
  if (ch == 'k')
    return Key::Up;
  if (ch == 'h')
    return Key::Left;
  if (ch == 'l')
    return Key::Right;

  // Escape sequences (CSI `\x1b[A-D` and SS3 application-cursor `\x1bOA-D`).
  if (ch == '\x1b') {
    char seq0 = 0;
    char seq1 = 0;
    if (readByteWithTimeout(STDIN_FILENO, seq0, 15000) &&
        (seq0 == '[' || seq0 == 'O') &&
        readByteWithTimeout(STDIN_FILENO, seq1, 15000)) {
      switch (seq1) {
      case 'A':
        return Key::Up;
      case 'B':
        return Key::Down;
      case 'C':
        return Key::Right;
      case 'D':
        return Key::Left;
      default:
        break;
      }
    }
    return Key::None;
  }

  return Key::None;
}

#else // _WIN32

TerminalSession::TerminalSession() = default;
TerminalSession::~TerminalSession() = default;
bool TerminalSession::enter() { return false; }
void TerminalSession::leave() { active = false; }
std::pair<int, int> TerminalSession::getSize() const { return {120, 36}; }
bool TerminalSession::consumeResized() { return false; }
bool TerminalSession::shouldQuit() const { return false; }
void TerminalSession::writeOutput(llvm::StringRef data) {
  std::fwrite(data.data(), 1, data.size(), stdout);
  std::fflush(stdout);
}
Key TerminalSession::pollKey(int) { return Key::None; }

#endif
