//===- ActionMetadataTest.cpp - Action Metadata Hook Unit Tests -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/Action.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::tracing;

namespace {
struct DefaultMetadataAction : public ActionImpl<DefaultMetadataAction> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DefaultMetadataAction)
  static constexpr StringLiteral tag = "default-metadata-action";
};

struct DummyLeafPass : public PassWrapper<DummyLeafPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DummyLeafPass)
  StringRef getArgument() const override { return "dummy-leaf"; }
  StringRef getName() const override { return "DummyLeafPass"; }
  void runOnOperation() override {}
};

struct NamedTestPattern : public RewritePattern {
  NamedTestPattern(MLIRContext *ctx)
      : RewritePattern("test.src", /*benefit=*/1, ctx, {"test.dst"}) {
    setDebugName("NamedTestPattern");
  }
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    return failure();
  }
};

struct AnonymousAnyPattern : public RewritePattern {
  AnonymousAnyPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    return failure();
  }
};
} // namespace

TEST(ActionMetadataTest, DefaultActionFallback) {
  DefaultMetadataAction action;
  EXPECT_EQ(action.getKind(), "custom");
  EXPECT_EQ(action.getDisplayName(), "default-metadata-action");
  std::string detail;
  llvm::raw_string_ostream os(detail);
  action.printDetail(os);
  EXPECT_TRUE(detail.empty());
}

TEST(ActionMetadataTest, ApplyPatternActionMetadataAndGetter) {
  MLIRContext ctx;
  NamedTestPattern namedPat(&ctx);
  ApplyPatternAction namedAction({}, namedPat);
  EXPECT_EQ(&namedAction.getPattern(), &namedPat);
  EXPECT_EQ(namedAction.getKind(), "pattern");
  EXPECT_EQ(namedAction.getDisplayName(), "NamedTestPattern");
  std::string detail;
  llvm::raw_string_ostream os(detail);
  namedAction.printDetail(os);
  EXPECT_EQ(detail, "test.src -> (test.dst)");

  AnonymousAnyPattern anonPat(&ctx);
  ApplyPatternAction anonAction({}, anonPat);
  EXPECT_EQ(&anonAction.getPattern(), &anonPat);
  EXPECT_EQ(anonAction.getKind(), "pattern");
  EXPECT_FALSE(anonAction.getDisplayName().empty());
  std::string anonDetail;
  llvm::raw_string_ostream anonOS(anonDetail);
  anonAction.printDetail(anonOS);
  EXPECT_EQ(anonDetail, "*");
}

TEST(ActionMetadataTest, PassExecutionActionLeafAndAdaptor) {
  MLIRContext ctx;
  OpBuilder builder(&ctx);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());

  PassManager pm(&ctx);
  pm.addPass(std::make_unique<DummyLeafPass>());

  SmallVector<std::string> kinds;
  SmallVector<std::string> names;
  SmallVector<std::string> details;
  ctx.registerActionHandler([&](function_ref<void()> fn, const Action &act) {
    if (auto *passAct = dyn_cast<PassExecutionAction>(&act)) {
      kinds.push_back(passAct->getKind().str());
      names.push_back(passAct->getDisplayName().str());
      std::string det;
      llvm::raw_string_ostream detOS(det);
      passAct->printDetail(detOS);
      details.push_back(std::move(det));
    }
    fn();
  });

  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_GE(kinds.size(), 1u);
  // Find the leaf pass action and verify its metadata.
  bool sawLeaf = false;
  for (size_t i = 0; i < kinds.size(); ++i) {
    if (names[i] == "DummyLeafPass") {
      EXPECT_EQ(kinds[i], "pass");
      EXPECT_EQ(details[i], "dummy-leaf");
      sawLeaf = true;
    }
  }
  EXPECT_TRUE(sawLeaf);
}
