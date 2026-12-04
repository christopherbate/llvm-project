//===- CastExporter.h - Asciicast v2 Deterministic Exporter -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TOOLS_MLIR_CINEMA_CASTEXPORTER_H
#define MLIR_TOOLS_MLIR_CINEMA_CASTEXPORTER_H

#include "CinemaLog.h"
#include "Director.h"
#include "Renderer.h"
#include "Theme.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace mlir::cinema {

/// Render the complete cinematic playback deterministically to an asciicast v2
/// `.cast` JSON Lines file with zero external dependencies.
llvm::Error exportAsciicastV2(llvm::StringRef outputPath, const CinemaLog &log,
                              ReplayFilter filter, const Theme &theme,
                              const RenderOptions &renderOpts, int cols,
                              int rows, int fps, float speed);

} // namespace mlir::cinema

#endif // MLIR_TOOLS_MLIR_CINEMA_CASTEXPORTER_H
