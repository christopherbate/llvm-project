//===- Camera.h - Critically-Damped Spring Virtual Camera -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_CAMERA_H
#define MLIR_TOOLS_MLIR_CINEMA_CAMERA_H

#include <cstddef>

namespace mlir::cinema {

/// Smooth, critically-damped spring camera for panning smoothly across IR
/// lines without jarring jumps or micro-jitter.
class SpringCamera {
public:
  SpringCamera(float stiffness = 9.5f) : omega(stiffness) {}

  /// Snap immediately (e.g., on startup or restart).
  void snapTo(float y, float x = 0.0f);

  /// Aim the camera at a 0-based focus line span `[focusStart, focusEnd]`
  /// within a document of `totalLines` visible in a viewport of `viewHeight`.
  /// Applies a gentle deadzone so nearby edits keep the camera calm.
  void aimAt(size_t focusStart, size_t focusEnd, size_t totalLines,
             size_t viewHeight, bool forceCenter = false);

  /// Manually nudge the target (e.g., user arrow keys while paused).
  void nudgeTarget(float dy, float dx, size_t totalLines, size_t viewHeight);

  /// Advance spring physics by `dt` seconds.
  void update(float dt);

  float getY() const { return posY; }
  float getX() const { return posX; }
  float getTargetY() const { return targetY; }
  int getTopLine() const;
  int getLeftCol() const;

private:
  float clampY(float y, size_t totalLines, size_t viewHeight) const;

  float omega = 9.5f;
  float posY = 0.0f;
  float velY = 0.0f;
  float targetY = 0.0f;

  float posX = 0.0f;
  float velX = 0.0f;
  float targetX = 0.0f;
};

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_CAMERA_H
