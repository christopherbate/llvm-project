//===- Theme.cpp - Truecolor Themes for MLIR Cinema -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Theme.h"
#include <iterator>

using namespace mlir::cinema;

RGB Theme::accentForKind(llvm::StringRef kind) const {
  if (kind == "pass")
    return accentPrimary;
  if (kind == "pattern")
    return accentPattern;
  if (kind == "fold")
    return accentFold;
  if (kind == "dce")
    return accentDCE;
  if (kind == "conversion")
    return accentConversion;
  if (kind == "iteration")
    return accentIteration;
  return accentPrimary;
}

static constexpr Theme kThemes[] = {
    // 0. Tokyo Night (default — deep cinematic midnight slate)
    {
        "tokyo-night",
        /*bg=*/{26, 27, 38},
        /*bgAlt=*/{22, 22, 30},
        /*bgHeader=*/{19, 20, 29},
        /*bgPill=*/{41, 46, 66},
        /*border=*/{59, 66, 97},
        /*fg=*/{192, 202, 245},
        /*fgMuted=*/{86, 95, 137},
        /*fgBright=*/{230, 236, 255},
        /*accentPrimary=*/{122, 162, 247},
        /*accentPattern=*/{125, 207, 255},
        /*accentFold=*/{224, 175, 104},
        /*accentDCE=*/{247, 118, 142},
        /*accentConversion=*/{187, 154, 247},
        /*accentIteration=*/{115, 218, 202},
        /*focusBg=*/{40, 52, 87},
        /*insertBg=*/{29, 59, 53},
        /*insertFg=*/{158, 206, 106},
        /*deleteBg=*/{63, 33, 45},
        /*deleteFg=*/{247, 118, 142},
        /*minimapDot=*/{75, 84, 122},
        /*minimapViewportBg=*/{41, 48, 74},
        /*minimapChanged=*/{125, 207, 255},
        /*synComment=*/{86, 95, 137},
        /*synString=*/{158, 206, 106},
        /*synNumber=*/{255, 158, 100},
        /*synSSA=*/{125, 207, 255},
        /*synSymbol=*/{224, 175, 104},
        /*synBlock=*/{187, 154, 247},
        /*synDialect=*/{122, 162, 247},
        /*synOp=*/{180, 249, 248},
        /*synType=*/{115, 218, 202},
        /*synAttr=*/{255, 158, 100},
        /*synKeyword=*/{187, 154, 247},
        /*synPunct=*/{137, 221, 255},
    },
    // 1. Catppuccin Mocha (velvet espresso with rich pastels)
    {
        "catppuccin-mocha",
        /*bg=*/{30, 30, 46},
        /*bgAlt=*/{24, 24, 37},
        /*bgHeader=*/{17, 17, 27},
        /*bgPill=*/{49, 50, 68},
        /*border=*/{69, 71, 90},
        /*fg=*/{205, 214, 244},
        /*fgMuted=*/{108, 112, 134},
        /*fgBright=*/{245, 247, 255},
        /*accentPrimary=*/{180, 190, 254},
        /*accentPattern=*/{137, 220, 235},
        /*accentFold=*/{249, 226, 175},
        /*accentDCE=*/{243, 139, 168},
        /*accentConversion=*/{203, 166, 247},
        /*accentIteration=*/{148, 226, 213},
        /*focusBg=*/{47, 50, 77},
        /*insertBg=*/{34, 58, 52},
        /*insertFg=*/{166, 227, 161},
        /*deleteBg=*/{68, 36, 48},
        /*deleteFg=*/{243, 139, 168},
        /*minimapDot=*/{88, 91, 112},
        /*minimapViewportBg=*/{49, 50, 68},
        /*minimapChanged=*/{137, 220, 235},
        /*synComment=*/{108, 112, 134},
        /*synString=*/{166, 227, 161},
        /*synNumber=*/{250, 179, 135},
        /*synSSA=*/{137, 220, 235},
        /*synSymbol=*/{249, 226, 175},
        /*synBlock=*/{245, 194, 231},
        /*synDialect=*/{137, 180, 250},
        /*synOp=*/{180, 190, 254},
        /*synType=*/{148, 226, 213},
        /*synAttr=*/{250, 179, 135},
        /*synKeyword=*/{203, 166, 247},
        /*synPunct=*/{147, 153, 178},
    },
    // 2. Dracula (high-contrast midnight neon)
    {
        "dracula",
        /*bg=*/{40, 42, 54},
        /*bgAlt=*/{33, 34, 44},
        /*bgHeader=*/{25, 26, 33},
        /*bgPill=*/{68, 71, 90},
        /*border=*/{98, 114, 164},
        /*fg=*/{248, 248, 242},
        /*fgMuted=*/{98, 114, 164},
        /*fgBright=*/{255, 255, 255},
        /*accentPrimary=*/{189, 147, 249},
        /*accentPattern=*/{139, 233, 253},
        /*accentFold=*/{241, 250, 140},
        /*accentDCE=*/{255, 85, 85},
        /*accentConversion=*/{255, 121, 198},
        /*accentIteration=*/{80, 250, 123},
        /*focusBg=*/{58, 62, 88},
        /*insertBg=*/{33, 66, 52},
        /*insertFg=*/{80, 250, 123},
        /*deleteBg=*/{76, 35, 44},
        /*deleteFg=*/{255, 85, 85},
        /*minimapDot=*/{98, 114, 164},
        /*minimapViewportBg=*/{60, 64, 84},
        /*minimapChanged=*/{139, 233, 253},
        /*synComment=*/{98, 114, 164},
        /*synString=*/{241, 250, 140},
        /*synNumber=*/{189, 147, 249},
        /*synSSA=*/{139, 233, 253},
        /*synSymbol=*/{255, 184, 108},
        /*synBlock=*/{255, 121, 198},
        /*synDialect=*/{189, 147, 249},
        /*synOp=*/{80, 250, 123},
        /*synType=*/{139, 233, 253},
        /*synAttr=*/{255, 184, 108},
        /*synKeyword=*/{255, 121, 198},
        /*synPunct=*/{180, 186, 210},
    },
    // 3. Nord (arctic cool blue-grey)
    {
        "nord",
        /*bg=*/{46, 52, 64},
        /*bgAlt=*/{40, 46, 57},
        /*bgHeader=*/{34, 39, 49},
        /*bgPill=*/{59, 66, 82},
        /*border=*/{76, 86, 106},
        /*fg=*/{216, 222, 233},
        /*fgMuted=*/{110, 122, 145},
        /*fgBright=*/{236, 239, 244},
        /*accentPrimary=*/{129, 161, 193},
        /*accentPattern=*/{136, 192, 208},
        /*accentFold=*/{235, 203, 139},
        /*accentDCE=*/{191, 97, 106},
        /*accentConversion=*/{180, 142, 173},
        /*accentIteration=*/{143, 188, 187},
        /*focusBg=*/{59, 69, 88},
        /*insertBg=*/{46, 68, 60},
        /*insertFg=*/{163, 190, 140},
        /*deleteBg=*/{74, 46, 54},
        /*deleteFg=*/{191, 97, 106},
        /*minimapDot=*/{86, 98, 120},
        /*minimapViewportBg=*/{62, 70, 88},
        /*minimapChanged=*/{136, 192, 208},
        /*synComment=*/{110, 122, 145},
        /*synString=*/{163, 190, 140},
        /*synNumber=*/{180, 142, 173},
        /*synSSA=*/{136, 192, 208},
        /*synSymbol=*/{235, 203, 139},
        /*synBlock=*/{208, 135, 112},
        /*synDialect=*/{129, 161, 193},
        /*synOp=*/{143, 188, 187},
        /*synType=*/{143, 188, 187},
        /*synAttr=*/{208, 135, 112},
        /*synKeyword=*/{129, 161, 193},
        /*synPunct=*/{165, 176, 196},
    },
    // 4. Gruvbox Dark (warm retro studio)
    {
        "gruvbox",
        /*bg=*/{40, 40, 40},
        /*bgAlt=*/{32, 32, 32},
        /*bgHeader=*/{24, 24, 24},
        /*bgPill=*/{60, 56, 54},
        /*border=*/{80, 73, 69},
        /*fg=*/{235, 219, 178},
        /*fgMuted=*/{146, 131, 116},
        /*fgBright=*/{251, 241, 199},
        /*accentPrimary=*/{250, 189, 47},
        /*accentPattern=*/{131, 165, 152},
        /*accentFold=*/{254, 128, 25},
        /*accentDCE=*/{251, 73, 52},
        /*accentConversion=*/{211, 134, 155},
        /*accentIteration=*/{142, 192, 124},
        /*focusBg=*/{66, 58, 49},
        /*insertBg=*/{48, 60, 42},
        /*insertFg=*/{184, 187, 38},
        /*deleteBg=*/{72, 38, 34},
        /*deleteFg=*/{251, 73, 52},
        /*minimapDot=*/{102, 92, 84},
        /*minimapViewportBg=*/{64, 59, 55},
        /*minimapChanged=*/{250, 189, 47},
        /*synComment=*/{146, 131, 116},
        /*synString=*/{184, 187, 38},
        /*synNumber=*/{211, 134, 155},
        /*synSSA=*/{131, 165, 152},
        /*synSymbol=*/{250, 189, 47},
        /*synBlock=*/{211, 134, 155},
        /*synDialect=*/{254, 128, 25},
        /*synOp=*/{142, 192, 124},
        /*synType=*/{250, 189, 47},
        /*synAttr=*/{254, 128, 25},
        /*synKeyword=*/{251, 73, 52},
        /*synPunct=*/{189, 174, 147},
    },
    // 5. Solarized Light (crisp daylight / conference slides)
    {
        "solarized-light",
        /*bg=*/{253, 246, 227},
        /*bgAlt=*/{245, 238, 218},
        /*bgHeader=*/{238, 232, 213},
        /*bgPill=*/{226, 219, 198},
        /*border=*/{198, 191, 170},
        /*fg=*/{88, 110, 117},
        /*fgMuted=*/{147, 161, 161},
        /*fgBright=*/{7, 54, 66},
        /*accentPrimary=*/{38, 139, 210},
        /*accentPattern=*/{42, 161, 152},
        /*accentFold=*/{181, 137, 0},
        /*accentDCE=*/{220, 50, 47},
        /*accentConversion=*/{108, 113, 196},
        /*accentIteration=*/{133, 153, 0},
        /*focusBg=*/{235, 228, 206},
        /*insertBg=*/{223, 240, 216},
        /*insertFg=*/{100, 130, 0},
        /*deleteBg=*/{249, 223, 221},
        /*deleteFg=*/{210, 40, 38},
        /*minimapDot=*/{178, 172, 155},
        /*minimapViewportBg=*/{232, 225, 204},
        /*minimapChanged=*/{38, 139, 210},
        /*synComment=*/{147, 161, 161},
        /*synString=*/{42, 161, 152},
        /*synNumber=*/{211, 54, 130},
        /*synSSA=*/{38, 139, 210},
        /*synSymbol=*/{181, 137, 0},
        /*synBlock=*/{108, 113, 196},
        /*synDialect=*/{38, 139, 210},
        /*synOp=*/{42, 161, 152},
        /*synType=*/{133, 153, 0},
        /*synAttr=*/{203, 75, 22},
        /*synKeyword=*/{108, 113, 196},
        /*synPunct=*/{101, 123, 131},
    },
};

llvm::ArrayRef<Theme> mlir::cinema::getAvailableThemes() { return kThemes; }

size_t mlir::cinema::getThemeIndex(llvm::StringRef name) {
  for (size_t i = 0; i < std::size(kThemes); ++i) {
    if (kThemes[i].name.equals_insensitive(name))
      return i;
  }
  return 0;
}

const Theme &mlir::cinema::getThemeByName(llvm::StringRef name) {
  return kThemes[getThemeIndex(name)];
}
