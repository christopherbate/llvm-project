// Checks that --mlir-print-ir-stable-ssa-names keeps the names of values and
// blocks that a pass moves into a replacement operation.

// RUN: mlir-opt %s --split-input-file --allow-unregistered-dialect \
// RUN:   --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir,canonicalize),convert-func-to-emitc)' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null 2>&1 | FileCheck %s

// The canonicalizer replaces the `scf.execute_region` to drop its unused
// result and moves the blocks into the new operation, and
// `convert-func-to-emitc` moves them into a new function. The blocks keep their
// names.

// CHECK-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// CHECK-NEXT:  func.func @blocks(%arg0: index, %arg1: i1) -> index {
// CHECK-NEXT:    %0:2 = scf.execute_region
// CHECK-NEXT:      cf.cond_br %arg1, ^bb2, ^bb3
// CHECK-NEXT:    ^bb2:
// CHECK-NEXT:      %1 = arith.addi %arg0, %arg0 : index
// CHECK:         ^bb3:
// CHECK:         ^bb4(%2: index):
// CHECK-LABEL: IR Dump After{{.*}}canonicalize
// CHECK-NEXT:  func.func @blocks(%arg0: index, %arg1: i1) -> index {
// CHECK-NEXT:    %3 = scf.execute_region
// CHECK-NEXT:      cf.cond_br %arg1, ^bb2, ^bb3
// CHECK-NEXT:    ^bb2:
// CHECK-NEXT:      %1 = arith.addi %arg0, %arg0 : index
// CHECK:         ^bb3:
// CHECK:         ^bb4(%2: index):
// CHECK-LABEL: IR Dump After{{.*}}convert-func-to-emitc
// CHECK-NEXT:  module {
// CHECK-NEXT:    emitc.func @blocks(%arg0: index, %arg1: i1) -> index {
// CHECK-NEXT:      %3 = scf.execute_region
// CHECK-NEXT:        cf.cond_br %arg1, ^bb2, ^bb3
func.func @blocks(%a: index, %c: i1) -> index {
  %r:2 = scf.execute_region -> (index, index) no_inline {
    cf.cond_br %c, ^bb2, ^bb3
  ^bb1:
    "test.dead"() {test.erase_block} : () -> ()
    cf.br ^bb4(%a : index)
  ^bb2:
    %x = arith.addi %a, %a : index
    "test.foo"(%x) : (index) -> ()
    cf.br ^bb4(%x : index)
  ^bb3:
    "test.bar"() : () -> ()
    cf.br ^bb4(%a : index)
  ^bb4(%y: index):
    scf.yield %y, %a : index, index
  }
  return %r#0 : index
}

// -----

// `convert-func-to-emitc` replaces the function and moves its body into the
// new function. The values of the body keep their names.

// CHECK-LABEL: IR Dump Before{{.*}}convert-func-to-emitc
// CHECK-NEXT:  module {
// CHECK-NEXT:    func.func @body(%arg0: i32, %arg1: i32) -> i32 {
// CHECK-NEXT:      %1 = arith.muli %arg0, %arg1 : i32
// CHECK-NEXT:      %2 = arith.subi %1, %arg0 : i32
// CHECK-LABEL: IR Dump After{{.*}}convert-func-to-emitc
// CHECK-NEXT:  module {
// CHECK-NEXT:    emitc.func @body(%arg0: i32, %arg1: i32) -> i32 {
// CHECK-NEXT:      %1 = arith.muli %arg0, %arg1 : i32
// CHECK-NEXT:      %2 = arith.subi %1, %arg0 : i32
func.func @body(%a: i32, %b: i32) -> i32 {
  %dead = arith.addi %a, %b {test.erase} : i32
  %x = arith.muli %a, %b : i32
  %y = arith.subi %x, %a : i32
  return %y : i32
}
