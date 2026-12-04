//===- TestMutateMarkedIR.cpp - Erase and clone marked IR -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass applies deterministic edits to the IR nested in the operation it
// runs on, selected by discardable attributes:
//   * an operation with `test.clone` is cloned, and the clone is inserted right
//     before it. The attribute is removed from both operations, so running the
//     pass again does not clone the operation again.
//   * an operation with `test.erase` is erased. Its results must be unused.
//   * an operation with `test.replace_with_previous` is erased after replacing
//     the uses of its results with the results of the operation right before
//     it, which must have the same result types.
//   * the block that contains an operation with `test.erase_block` is erased.
//     The block must not have predecessors, and the values it defines must
//     only be used in the block.
// An operation has at most one of `test.erase` and
// `test.replace_with_previous`, and no marked operation is nested in an
// operation that has either.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;

namespace {
struct TestMutateMarkedIRPass
    : public PassWrapper<TestMutateMarkedIRPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestMutateMarkedIRPass)

  StringRef getArgument() const final { return "test-mutate-marked-ir"; }
  StringRef getDescription() const final {
    return "Clone, erase, and replace operations and erase blocks selected "
           "by test.clone, test.erase, test.replace_with_previous, and "
           "test.erase_block attributes";
  }

  void runOnOperation() override;
};
} // namespace

/// Return true if `op` is erased by `test.erase` or
/// `test.replace_with_previous`.
static bool isErased(Operation *op) {
  return op->hasAttr("test.erase") || op->hasAttr("test.replace_with_previous");
}

void TestMutateMarkedIRPass::runOnOperation() {
  Operation *root = getOperation();
  SmallVector<Operation *> toClone, toErase, toReplace;
  llvm::SetVector<Block *> blocksToErase;
  WalkResult result = root->walk([&](Operation *op) {
    if (op == root)
      return WalkResult::advance();
    bool marked = isErased(op) || op->hasAttr("test.clone") ||
                  op->hasAttr("test.erase_block");
    if (!marked)
      return WalkResult::advance();
    if (op->hasAttr("test.erase") &&
        op->hasAttr("test.replace_with_previous")) {
      op->emitError("expected at most one of test.erase and "
                    "test.replace_with_previous");
      return WalkResult::interrupt();
    }
    for (Operation *parent = op->getParentOp(); parent != root;
         parent = parent->getParentOp()) {
      if (isErased(parent)) {
        op->emitError("expected no marked operation nested in an erased "
                      "operation");
        return WalkResult::interrupt();
      }
    }
    if (op->hasAttr("test.clone"))
      toClone.push_back(op);
    if (op->hasAttr("test.erase"))
      toErase.push_back(op);
    if (op->hasAttr("test.replace_with_previous"))
      toReplace.push_back(op);
    if (op->hasAttr("test.erase_block"))
      blocksToErase.insert(op->getBlock());
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return signalPassFailure();

  for (Operation *op : toClone) {
    op->removeAttr("test.clone");
    OpBuilder builder(op);
    builder.clone(*op);
  }

  for (Operation *op : toErase) {
    if (!op->use_empty()) {
      op->emitError("cannot erase an operation whose results are used");
      return signalPassFailure();
    }
    op->erase();
  }

  for (Operation *op : toReplace) {
    Operation *previous = op->getPrevNode();
    if (!previous || previous->getResultTypes() != op->getResultTypes()) {
      op->emitError("expected the previous operation to have the same result "
                    "types");
      return signalPassFailure();
    }
    op->replaceAllUsesWith(previous);
    op->erase();
  }

  for (Block *block : blocksToErase) {
    if (!block->hasNoPredecessors()) {
      root->emitError("cannot erase a block that has predecessors");
      return signalPassFailure();
    }
    block->erase();
  }
}

namespace mlir {
void registerTestMutateMarkedIRPass() {
  PassRegistration<TestMutateMarkedIRPass>();
}
} // namespace mlir
