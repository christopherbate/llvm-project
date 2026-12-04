//===- Camera.cpp - Critically-Damped Spring Virtual Camera ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Camera.h"
#include <algorithm>
#include <cmath>

using namespace mlir::cinema;

float SpringCamera::clampY(float y, size_t totalLines,
                           size_t viewHeight) const {
  if (totalLines <= viewHeight)
    return 0.0f;
  float maxY = static_cast<float>(totalLines - viewHeight);
  return std::clamp(y, 0.0f, maxY);
}

void SpringCamera::snapTo(float y, float x) {
  posY = targetY = std::max(0.0f, y);
  velY = 0.0f;
  posX = targetX = std::max(0.0f, x);
  velX = 0.0f;
}

void SpringCamera::aimAt(size_t focusStart, size_t focusEnd, size_t totalLines,
                         size_t viewHeight, bool forceCenter) {
  if (totalLines <= viewHeight || viewHeight == 0) {
    targetY = 0.0f;
    return;
  }

  float fStart = static_cast<float>(focusStart);
  float fEnd = static_cast<float>(std::max(focusStart, focusEnd));
  float vh = static_cast<float>(viewHeight);

  // Deadzone check: if the edited region already sits comfortably inside
  // [18%, 74%] of the current target viewport, keep the camera steady.
  if (!forceCenter) {
    float topSafe = targetY + vh * 0.18f;
    float botSafe = targetY + vh * 0.74f;
    if (fStart >= topSafe && fEnd <= botSafe)
      return;
  }

  // Place focus start around the golden-ratio upper third (~30% from top),
  // or center small spans nicely.
  float span = fEnd - fStart;
  float desired = 0.0f;
  if (span < vh * 0.45f)
    desired = fStart - vh * 0.30f;
  else
    desired = fStart - vh * 0.15f;

  targetY = clampY(desired, totalLines, viewHeight);
}

void SpringCamera::nudgeTarget(float dy, float dx, size_t totalLines,
                               size_t viewHeight) {
  targetY = clampY(targetY + dy, totalLines, viewHeight);
  targetX = std::max(0.0f, targetX + dx);
}

void SpringCamera::update(float dt) {
  dt = std::clamp(dt, 0.0005f, 0.1f);

  // Analytical critically-damped spring integration:
  //   x(t) = target + (x0 + (v0 + w*x0)*t) * exp(-w*t)
  auto step = [dt, w = omega](float &pos, float &vel, float target) {
    float dx = pos - target;
    if (std::fabs(dx) < 0.01f && std::fabs(vel) < 0.02f) {
      pos = target;
      vel = 0.0f;
      return;
    }
    float expTerm = std::exp(-w * dt);
    float c1 = dx;
    float c2 = vel + w * dx;
    pos = target + (c1 + c2 * dt) * expTerm;
    vel = (c2 - w * (c1 + c2 * dt)) * expTerm;
  };

  step(posY, velY, targetY);
  step(posX, velX, targetX);
}

int SpringCamera::getTopLine() const {
  return std::max(0, static_cast<int>(std::lround(posY)));
}

int SpringCamera::getLeftCol() const {
  return std::max(0, static_cast<int>(std::lround(posX)));
}
