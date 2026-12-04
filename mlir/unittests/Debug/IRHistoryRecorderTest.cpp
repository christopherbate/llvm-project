//===- IRHistoryRecorderTest.cpp - IR History Recorder Unit Tests ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Debug/Observers/IRHistoryRecorder.h"
#include "mlir/Debug/ExecutionContext.h"
#include "mlir/IR/Action.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace mlir::tracing;

namespace {
class CustomRewriteAction : public ActionImpl<CustomRewriteAction> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CustomRewriteAction)
  CustomRewriteAction(ArrayRef<IRUnit> units, StringRef name, StringRef detail)
      : ActionImpl<CustomRewriteAction>(units), name(name), detail(detail) {}
  static constexpr StringLiteral tag = "custom-rewrite";
  StringRef getKind() const override { return "pattern"; }
  StringRef getDisplayName() const override { return name; }
  void printDetail(raw_ostream &os) const override { os << detail; }

private:
  StringRef name;
  StringRef detail;
};

class CustomKindAction : public ActionImpl<CustomKindAction> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CustomKindAction)
  CustomKindAction(ArrayRef<IRUnit> units, StringRef kind, StringRef name)
      : ActionImpl<CustomKindAction>(units), kind(kind), name(name) {}
  static constexpr StringLiteral tag = "custom-kind";
  StringRef getKind() const override { return kind; }
  StringRef getDisplayName() const override { return name; }

private:
  StringRef kind;
  StringRef name;
};
} // namespace

static SmallVector<llvm::json::Value> parseJsonLines(StringRef jsonl) {
  SmallVector<llvm::json::Value> records;
  SmallVector<StringRef> lines;
  jsonl.split(lines, '\n', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef line : lines) {
    auto parsed = llvm::json::parse(line);
    EXPECT_TRUE(static_cast<bool>(parsed)) << line.str();
    if (parsed)
      records.push_back(std::move(*parsed));
  }
  return records;
}

TEST(IRHistoryRecorderTest, LineDiffRoundTrip) {
  auto verifyRoundTrip = [](ArrayRef<std::string> a, ArrayRef<std::string> b) {
    auto hunks = computeIRHistoryLineDiff(a, b);
    std::vector<std::string> reconstructed(a.begin(), a.end());
    applyIRHistoryLineDiff(reconstructed, hunks);
    EXPECT_EQ(reconstructed, std::vector<std::string>(b.begin(), b.end()));
  };

  verifyRoundTrip({}, {});
  verifyRoundTrip({}, {"a", "b"});
  verifyRoundTrip({"a", "b"}, {});
  verifyRoundTrip({"a", "b", "c"}, {"a", "b", "c"});
  verifyRoundTrip({"a", "b", "c", "d"}, {"a", "X", "Y", "d"});
  verifyRoundTrip({"1", "2", "3", "4", "5"}, {"0", "1", "3", "4", "5", "6"});
  verifyRoundTrip({"module {", "  %0 = op.a", "  %1 = op.b", "}"},
                  {"module {", "  %0 = op.c", "  %1 = op.d", "  %2 = op.e",
                   "}"});

  // Exercise Myers diff fallback when edit distance exceeds 256 lines.
  std::vector<std::string> largeA;
  std::vector<std::string> largeB;
  largeA.reserve(320);
  largeB.reserve(320);
  for (int i = 0; i < 320; ++i) {
    largeA.push_back("old_line_" + std::to_string(i));
    largeB.push_back("new_line_" + std::to_string(i));
  }
  verifyRoundTrip(largeA, largeB);
}

TEST(IRHistoryRecorderTest, RecordsProgrammaticCustomActionsAndTagIndex) {
  MLIRContext ctx;
  ctx.allowUnregisteredDialects();
  OpBuilder builder(&ctx);
  Location modLoc = NameLoc::get(builder.getStringAttr("my_kernel"),
                                 FileLineColLoc::get(&ctx, "kernel.py", 42, 8));
  OwningOpRef<ModuleOp> module = ModuleOp::create(modLoc);

  std::string jsonl;
  llvm::raw_string_ostream os(jsonl);
  IRHistoryConfig cfg;
  cfg.granularity = IRHistoryGranularity::Pattern;
  cfg.keyframeInterval = 2;
  cfg.toolName = "downstream-compiler";
  cfg.inputName = "test.mlir";
  cfg.plannedPipeline = "builtin.module(my-pass)";

  ExecutionContext execCtx;
  IRHistoryRecorder recorder(os, cfg);
  execCtx.registerObserver(&recorder);
  ctx.registerActionHandler(execCtx);

  Operation *modOp = module->getOperation();
  // Populate enough baseline ops so a single-op insertion is smaller as a
  // delta than a full keyframe.
  builder.setInsertionPointToEnd(module->getBody());
  for (int i = 0; i < 6; ++i) {
    OperationState st(builder.getUnknownLoc(), "test.baseline");
    builder.create(st);
  }

  // 1. No-op action (tag_index == 0): captures initial snapshot, does not emit
  // a mutating frame, but still advances tag_index for DebugCounter parity.
  ctx.executeAction<CustomRewriteAction>([&] {}, {modOp}, "NoOpRule",
                                         "nothing");

  // 2. Mutating action 1 (tag_index == 1): inserts an op -> delta frame.
  ctx.executeAction<CustomRewriteAction>(
      [&] {
        builder.setInsertionPointToEnd(module->getBody());
        OperationState st(builder.getUnknownLoc(), "test.op_one");
        builder.create(st);
      },
      {modOp}, "InsertFirstOp", "-> test.op_one");

  // 3. Mutating action 2 (tag_index == 2): inserts another op -> triggers
  // keyframe (interval=2).
  ctx.executeAction<CustomRewriteAction>(
      [&] {
        builder.setInsertionPointToEnd(module->getBody());
        OperationState st(builder.getUnknownLoc(), "test.op_two");
        builder.create(st);
      },
      {modOp}, "InsertSecondOp", "-> test.op_two");

  recorder.finalize(/*succeeded=*/true);
  os.flush();

  auto records = parseJsonLines(jsonl);
  ASSERT_GE(records.size(), 5u);

  const auto *hdr = records[0].getAsObject();
  ASSERT_NE(hdr, nullptr);
  EXPECT_EQ(*hdr->getString("type"), "header");
  EXPECT_EQ(*hdr->getString("tool"), "downstream-compiler");
  EXPECT_EQ(*hdr->getString("pipeline"), "builtin.module(my-pass)");

  const auto *init = records[1].getAsObject();
  ASSERT_NE(init, nullptr);
  EXPECT_EQ(*init->getString("type"), "initial");
  EXPECT_TRUE(init->getString("ir").has_value());

  const auto *f1 = records[2].getAsObject();
  ASSERT_NE(f1, nullptr);
  EXPECT_EQ(*f1->getString("type"), "frame");
  EXPECT_EQ(*f1->getString("name"), "InsertFirstOp");
  EXPECT_EQ(*f1->getString("detail"), "-> test.op_one");
  EXPECT_EQ(*f1->getInteger("tag_index"), 1);
  EXPECT_EQ(*f1->getString("encoding"), "delta");
  EXPECT_TRUE(*f1->getBoolean("mutated"));
  const auto *loc1 = f1->getObject("loc");
  ASSERT_NE(loc1, nullptr);
  EXPECT_EQ(*loc1->getString("file"), "kernel.py");
  EXPECT_EQ(*loc1->getInteger("line"), 42);
  EXPECT_EQ(*loc1->getInteger("col"), 8);
  EXPECT_EQ(*loc1->getString("name"), "my_kernel");

  const auto *f2 = records[3].getAsObject();
  ASSERT_NE(f2, nullptr);
  EXPECT_EQ(*f2->getString("type"), "frame");
  EXPECT_EQ(*f2->getString("name"), "InsertSecondOp");
  EXPECT_EQ(*f2->getInteger("tag_index"), 2);
  EXPECT_EQ(*f2->getString("encoding"), "keyframe");
  EXPECT_TRUE(f2->getString("ir")->contains("test.op_two"));

  const auto *ftr = records.back().getAsObject();
  ASSERT_NE(ftr, nullptr);
  EXPECT_EQ(*ftr->getString("type"), "footer");
  EXPECT_EQ(*ftr->getInteger("mutating_frames"), 2);
  EXPECT_EQ(*ftr->getInteger("keyframes"), 2);
  EXPECT_TRUE(*ftr->getBoolean("succeeded"));
}

TEST(IRHistoryRecorderTest, GranularityPassOnlyEmitsPassFrames) {
  MLIRContext ctx;
  ctx.disableMultithreading();
  ctx.allowUnregisteredDialects();
  OpBuilder builder(&ctx);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());
  Operation *modOp = module->getOperation();

  std::string jsonl;
  llvm::raw_string_ostream os(jsonl);
  IRHistoryConfig cfg;
  cfg.granularity = IRHistoryGranularity::Pass;

  ExecutionContext execCtx;
  IRHistoryRecorder recorder(os, cfg);
  execCtx.registerObserver(&recorder);
  ctx.registerActionHandler(execCtx);

  // Simulate a pass executing two GreedyPatternRewriteIterations where
  // iteration 1 mutates the IR and iteration 2 checks convergence.
  ctx.executeAction<CustomKindAction>(
      [&] {
        ctx.executeAction<CustomKindAction>(
            [&] {
              builder.setInsertionPointToEnd(module->getBody());
              OperationState st(builder.getUnknownLoc(), "test.added");
              builder.create(st);
            },
            {modOp}, "iteration", "Iter1");
        ctx.executeAction<CustomKindAction>([&] {}, {modOp}, "iteration",
                                            "Iter2");
      },
      {modOp}, "pass", "MyPass");

  recorder.finalize(/*succeeded=*/true);
  os.flush();

  auto records = parseJsonLines(jsonl);
  bool sawMutatingPassFrame = false;
  for (const auto &rec : records) {
    const auto *obj = rec.getAsObject();
    ASSERT_NE(obj, nullptr);
    if (*obj->getString("type") == "frame") {
      EXPECT_EQ(*obj->getString("kind"), "pass");
      if (*obj->getString("name") == "MyPass") {
        EXPECT_TRUE(*obj->getBoolean("mutated"));
        EXPECT_EQ(*obj->getInteger("tag_index"), 0);
        sawMutatingPassFrame = true;
      }
    }
  }
  EXPECT_TRUE(sawMutatingPassFrame);
}

TEST(IRHistoryRecorderTest, ErasingIsolatedChildOpUnderMultithreading) {
  MLIRContext ctx; // Multi-threading enabled by default.
  ctx.allowUnregisteredDialects();
  OpBuilder builder(&ctx);
  OwningOpRef<ModuleOp> outer = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToEnd(outer->getBody());
  // Nested ModuleOp has OpTrait::IsIsolatedFromAbove.
  ModuleOp inner = ModuleOp::create(builder, builder.getUnknownLoc());
  Operation *outerOp = outer->getOperation();
  Operation *innerOp = inner.getOperation();

  std::string jsonl;
  llvm::raw_string_ostream os(jsonl);
  IRHistoryConfig cfg;
  cfg.granularity = IRHistoryGranularity::Pattern;

  ExecutionContext execCtx;
  IRHistoryRecorder recorder(os, cfg);
  execCtx.registerObserver(&recorder);
  ctx.registerActionHandler(execCtx);

  // Erase the isolated child op inside a pattern action nested under a module
  // pass; recorder must anchor on a surviving op and never UAF `innerOp`.
  inner->setAttr(SymbolTable::getSymbolAttrName(),
                 builder.getStringAttr("nested_mod"));
  ctx.executeAction<CustomKindAction>(
      [&] {
        ctx.executeAction<CustomKindAction>([&] {}, {innerOp}, "pass",
                                            "InnerPass");
        ctx.executeAction<CustomRewriteAction>([&] { innerOp->erase(); },
                                               {innerOp}, "EraseIsolated",
                                               "erase builtin.module");
      },
      {outerOp}, "pass", "ModuleCleanupPass");

  recorder.finalize(/*succeeded=*/true);
  os.flush();

  auto records = parseJsonLines(jsonl);
  bool sawErase = false;
  bool sawNestedAnchorPath = false;
  for (const auto &rec : records) {
    const auto *obj = rec.getAsObject();
    if (!obj)
      continue;
    if (*obj->getString("type") == "pass_begin" &&
        *obj->getString("name") == "InnerPass") {
      const auto *ap = obj->getArray("anchor_path");
      ASSERT_NE(ap, nullptr);
      ASSERT_EQ(ap->size(), 2u);
      EXPECT_EQ(*(*ap)[0].getAsObject()->getString("op"), "builtin.module");
      EXPECT_EQ(*(*ap)[1].getAsObject()->getString("op"), "builtin.module");
      EXPECT_EQ(*(*ap)[1].getAsObject()->getString("symbol"), "@nested_mod");
      sawNestedAnchorPath = true;
    }
    if (*obj->getString("type") == "frame" &&
        *obj->getString("name") == "EraseIsolated") {
      EXPECT_TRUE(*obj->getBoolean("mutated"));
      sawErase = true;
    }
  }
  EXPECT_TRUE(sawNestedAnchorPath);
  EXPECT_TRUE(sawErase);
}

TEST(IRHistoryRecorderTest, DeferredSnapshotsInsideConversion) {
  MLIRContext ctx;
  ctx.disableMultithreading();
  ctx.allowUnregisteredDialects();
  OpBuilder builder(&ctx);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());
  Operation *modOp = module->getOperation();

  std::string jsonl;
  llvm::raw_string_ostream os(jsonl);
  IRHistoryConfig cfg;
  cfg.granularity = IRHistoryGranularity::Pattern;

  ExecutionContext execCtx;
  IRHistoryRecorder recorder(os, cfg);
  execCtx.registerObserver(&recorder);
  ctx.registerActionHandler(execCtx);

  ctx.executeAction<CustomKindAction>(
      [&] {
        ctx.executeAction<CustomRewriteAction>(
            [&] {
              builder.setInsertionPointToEnd(module->getBody());
              OperationState st(builder.getUnknownLoc(), "test.converted");
              builder.create(st);
            },
            {modOp}, "ConvertOpPattern", "test.old -> test.converted");
      },
      {modOp}, "conversion", "DialectConversion");

  recorder.finalize(/*succeeded=*/true);
  os.flush();

  auto records = parseJsonLines(jsonl);
  bool sawConversion = false;
  for (const auto &rec : records) {
    const auto *obj = rec.getAsObject();
    if (!obj || *obj->getString("type") != "frame")
      continue;
    // Child pattern inside conversion must be deferred, not emitted directly.
    EXPECT_NE(*obj->getString("kind"), "pattern");
    if (*obj->getString("kind") == "conversion") {
      sawConversion = true;
      EXPECT_TRUE(*obj->getBoolean("mutated"));
      EXPECT_TRUE(obj->getString("detail")->contains("ConvertOpPattern"));
    }
  }
  EXPECT_TRUE(sawConversion);
}
