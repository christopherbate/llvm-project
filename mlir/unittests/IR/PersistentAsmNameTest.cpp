//===- PersistentAsmNameTest.cpp - AsmState::PersistentNameMap tests ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// These tests drive `AsmState::PersistentNameMap` directly: clearing and moving
// the map, prints of operations that are not isolated from above, nested and
// moved scopes, names requested through locations, and prints that fall back to
// the generic form. The naming seen through `--mlir-print-ir-stable-ssa-names`
// is tested in mlir/test/Pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace mlir;

namespace {
class PersistentAsmNameTest : public ::testing::Test {
protected:
  PersistentAsmNameTest() { context.allowUnregisteredDialects(); }

  OwningOpRef<ModuleOp> parse(StringRef source) {
    OwningOpRef<ModuleOp> module =
        parseSourceString<ModuleOp>(source, &context);
    EXPECT_TRUE(module);
    return module;
  }

  /// Print `op` with a new `AsmState` that uses `names`.
  std::string print(Operation *op, OpPrintingFlags flags = OpPrintingFlags()) {
    std::string out;
    llvm::raw_string_ostream os(out);
    AsmState state(op, flags, /*locationMap=*/nullptr, /*map=*/nullptr, &names);
    op->print(os, state);
    return out;
  }

  MLIRContext context;
  AsmState::PersistentNameMap names;
};
} // namespace

/// Return the first operation named `name` nested in `root`.
static Operation *findOp(Operation *root, StringRef name) {
  Operation *found = nullptr;
  root->walk([&](Operation *op) {
    if (op->getName().getStringRef() != name)
      return WalkResult::advance();
    found = op;
    return WalkResult::interrupt();
  });
  EXPECT_TRUE(found) << "no operation named " << name.str();
  return found;
}

TEST_F(PersistentAsmNameTest, ClearDropsAllNames) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    %0 = "test.a"() : () -> i32
    %1 = "test.b"() : () -> i32
  )mlir");
  EXPECT_TRUE(names.empty());
  (void)print(*module);
  EXPECT_FALSE(names.empty());

  findOp(*module, "test.a")->erase();
  names.clear();
  EXPECT_TRUE(names.empty());
  // Nothing is cached, so the surviving value is numbered from scratch.
  EXPECT_EQ(print(*module), "module {\n"
                            "  %0 = \"test.b\"() : () -> i32\n"
                            "}\n");
  EXPECT_FALSE(names.empty());
}

// A print that falls back to the generic form because the IR does not verify
// keeps the cached names, and later prints keep the names it gave to new IR.
TEST_F(PersistentAsmNameTest, GenericFallbackKeepsCachedNames) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    %0 = "test.a"() : () -> i32
    %1 = "test.b"() : () -> i32
  )mlir");
  (void)print(*module);

  // A module with a second block does not verify.
  findOp(*module, "test.a")->erase();
  OpBuilder builder(&context);
  builder.setInsertionPointToEnd(module->getBody());
  (void)builder.create(OperationState(builder.getUnknownLoc(), "test.c", {},
                                      {builder.getI32Type()}));
  auto *extraBlock = new Block();
  module->getBodyRegion().push_back(extraBlock);
  std::string expected = "\"builtin.module\"() ({\n"
                         "  %1 = \"test.b\"() : () -> i32\n"
                         "  %2 = \"test.c\"() : () -> i32\n"
                         "^bb1:  // no predecessors\n"
                         "}) : () -> ()\n";
  EXPECT_EQ(print(*module), expected);
  EXPECT_EQ(print(*module), expected);

  extraBlock->erase();
  EXPECT_EQ(print(*module), "module {\n"
                            "  %1 = \"test.b\"() : () -> i32\n"
                            "  %2 = \"test.c\"() : () -> i32\n"
                            "}\n");
}

// An operation printed on its own is the root of its own naming scope. Its
// fresh names avoid the cached names of the enclosing scope, which it shares
// names with when that scope is printed.
TEST_F(PersistentAsmNameTest, LocalScopePrintIsItsOwnScope) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    %0 = "test.a"() : () -> i32
    %1 = "test.b"() : () -> i32
    %2 = "test.c"(%1) : (i32) -> i32
  )mlir");
  (void)print(*module);

  OpPrintingFlags localScope;
  localScope.useLocalScope();
  findOp(*module, "test.a")->erase();
  Operation *c = findOp(*module, "test.c");
  EXPECT_EQ(print(c, localScope),
            "%3 = \"test.c\"(<<UNKNOWN SSA VALUE>>) : (i32) -> i32");

  // The module print keeps the names the module print assigned.
  OpBuilder builder(c);
  (void)builder.create(OperationState(builder.getUnknownLoc(), "test.new", {},
                                      {builder.getI32Type()}));
  EXPECT_EQ(print(*module), "module {\n"
                            "  %1 = \"test.b\"() : () -> i32\n"
                            "  %3 = \"test.new\"() : () -> i32\n"
                            "  %2 = \"test.c\"(%1) : (i32) -> i32\n"
                            "}\n");
}

// The names of an isolated operation nested in a scope are distinct from the
// names of the enclosing scope, which the parser requires, and are kept when
// the enclosing scope changes.
TEST_F(PersistentAsmNameTest, NestedScopeAvoidsEnclosingNames) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    %0 = "test.a"() : () -> i32
    module @nested {
      %1 = "test.b"() : () -> i32
    }
  )mlir");
  std::string before = print(*module);
  EXPECT_EQ(before, "module {\n"
                    "  %0 = \"test.a\"() : () -> i32\n"
                    "  module @nested {\n"
                    "    %1 = \"test.b\"() : () -> i32\n"
                    "  }\n"
                    "}\n");
  EXPECT_TRUE(parseSourceString<ModuleOp>(before, &context));

  // A new value in the enclosing scope does not take the name of the nested
  // value.
  OpBuilder builder = OpBuilder::atBlockBegin(module->getBody());
  (void)builder.create(OperationState(builder.getUnknownLoc(), "test.new", {},
                                      {builder.getI32Type()}));
  std::string after = print(*module);
  EXPECT_EQ(after, "module {\n"
                   "  %2 = \"test.new\"() : () -> i32\n"
                   "  %0 = \"test.a\"() : () -> i32\n"
                   "  module @nested {\n"
                   "    %1 = \"test.b\"() : () -> i32\n"
                   "  }\n"
                   "}\n");
  EXPECT_TRUE(parseSourceString<ModuleOp>(after, &context));
}

// A naming scope that moves to another printed scope keeps its names.
TEST_F(PersistentAsmNameTest, MovedScopeKeepsNames) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    module @a {
      module @moved {
        %0 = "test.x"() : () -> i32
        %1 = "test.y"() : () -> i32
      }
    }
    module @b {
    }
  )mlir");
  (void)print(*module);

  Operation *moved = findOp(*module, "test.x")->getParentOp();
  findOp(*module, "test.x")->erase();
  ModuleOp b = cast<ModuleOp>(moved->getParentOp()->getNextNode());
  moved->moveBefore(b.getBody(), b.getBody()->end());
  EXPECT_EQ(print(*module), "module {\n"
                            "  module @a {\n"
                            "  }\n"
                            "  module @b {\n"
                            "    module @moved {\n"
                            "      %1 = \"test.y\"() : () -> i32\n"
                            "    }\n"
                            "  }\n"
                            "}\n");
}

// A cached textual name is only kept while the value asks for the same name,
// so names derived from the IR stay accurate.
TEST_F(PersistentAsmNameTest, ChangedNameRequestTakesNewName) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    %0 = "test.a"() : () -> i32 loc("x")
    %1 = "test.b"() : () -> i32 loc("x")
  )mlir");
  OpPrintingFlags flags;
  flags.printNameLocAsPrefix();
  EXPECT_EQ(print(*module, flags), "module {\n"
                                   "  %x = \"test.a\"() : () -> i32\n"
                                   "  %x_0 = \"test.b\"() : () -> i32\n"
                                   "}\n");

  findOp(*module, "test.a")
      ->setLoc(NameLoc::get(StringAttr::get(&context, "y"),
                            UnknownLoc::get(&context)));
  EXPECT_EQ(print(*module, flags), "module {\n"
                                   "  %y = \"test.a\"() : () -> i32\n"
                                   "  %x_0 = \"test.b\"() : () -> i32\n"
                                   "}\n");
}

// A moved-from map is empty and can be used again.
TEST_F(PersistentAsmNameTest, MovedFromMapIsUsable) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    %0 = "test.a"() : () -> i32
  )mlir");
  (void)print(*module);
  AsmState::PersistentNameMap other = std::move(names);
  EXPECT_FALSE(other.empty());
  EXPECT_TRUE(names.empty());
  names.clear();
  EXPECT_EQ(print(*module), "module {\n"
                            "  %0 = \"test.a\"() : () -> i32\n"
                            "}\n");
  EXPECT_FALSE(names.empty());
}

// Printing one naming scope does not drop the names of a sibling scope.
TEST_F(PersistentAsmNameTest, PrintingOneScopeKeepsSiblingScopes) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    module @a {
      %0 = "test.a0"() : () -> i32
      %1 = "test.a1"() : () -> i32
    }
    module @b {
      %0 = "test.b0"() : () -> i32
      %1 = "test.b1"() : () -> i32
    }
  )mlir");
  (void)print(*module);

  Operation *moduleA = findOp(*module, "test.a0")->getParentOp();
  Operation *moduleB = findOp(*module, "test.b0")->getParentOp();
  findOp(*module, "test.a0")->erase();
  EXPECT_EQ(print(moduleA), "module @a {\n"
                            "  %1 = \"test.a1\"() : () -> i32\n"
                            "}");

  findOp(*module, "test.b0")->erase();
  EXPECT_EQ(print(moduleB), "module @b {\n"
                            "  %1 = \"test.b1\"() : () -> i32\n"
                            "}");

  EXPECT_EQ(print(*module), "module {\n"
                            "  module @a {\n"
                            "    %1 = \"test.a1\"() : () -> i32\n"
                            "  }\n"
                            "  module @b {\n"
                            "    %1 = \"test.b1\"() : () -> i32\n"
                            "  }\n"
                            "}\n");
}

// A print of the enclosing scope drops the names of a nested naming scope that
// is no longer in the IR. The nested module is removed and later inserted back,
// so the same operation shows whether its names were dropped.
TEST_F(PersistentAsmNameTest, RemovedNestedScopeIsPruned) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    module {
      module @nested {
        %0 = "test.a"() : () -> i32
        %1 = "test.b"() : () -> i32
      }
    }
  )mlir");
  (void)print(*module);

  Operation *nested = findOp(*module, "test.a")->getParentOp();
  nested->remove();
  findOp(nested, "test.a")->erase();
  (void)print(*module);

  module->getBody()->push_back(nested);
  EXPECT_EQ(print(*module), "module {\n"
                            "  module @nested {\n"
                            "    %0 = \"test.b\"() : () -> i32\n"
                            "  }\n"
                            "}\n");
}
