// Checks --mlir-print-ir-stable-ssa-names when the functions are processed in
// parallel and each dump goes to its own file. The names of a function do not
// depend on the order in which the dumps of the other functions are printed.

// RUN: rm -rf %t
// RUN: mlir-opt %s --mlir-print-ir-tree-dir=%t \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null
// RUN: FileCheck %s --check-prefix=BEFORE-A \
// RUN:   --input-file=%t/builtin_module_m/func_func_a/0_0_test-mutate-marked-ir.mlir
// RUN: FileCheck %s --check-prefix=AFTER-A \
// RUN:   --input-file=%t/builtin_module_m/func_func_a/0_1_test-mutate-marked-ir.mlir
// RUN: FileCheck %s --check-prefix=AFTER-B \
// RUN:   --input-file=%t/builtin_module_m/func_func_b/0_1_test-mutate-marked-ir.mlir
// RUN: FileCheck %s --check-prefix=AFTER-C \
// RUN:   --input-file=%t/builtin_module_m/func_func_c/0_1_test-mutate-marked-ir.mlir
// RUN: FileCheck %s --check-prefix=AFTER-D \
// RUN:   --input-file=%t/builtin_module_m/func_func_d/0_1_test-mutate-marked-ir.mlir

// Each dump is valid IR on its own.
// RUN: mlir-opt %t/builtin_module_m/func_func_d/0_1_test-mutate-marked-ir.mlir \
// RUN:   -o /dev/null

// BEFORE-A:      func.func @a(%arg0: i32) -> i32 {
// BEFORE-A-NEXT:   %0 = arith.addi %arg0, %arg0 {test.erase} : i32
// BEFORE-A-NEXT:   %1 = arith.muli %arg0, %arg0 : i32
// BEFORE-A-NEXT:   return %1 : i32

// AFTER-A:      func.func @a(%arg0: i32) -> i32 {
// AFTER-A-NEXT:   %1 = arith.muli %arg0, %arg0 : i32
// AFTER-A-NEXT:   return %1 : i32
builtin.module @m {
func.func @a(%x: i32) -> i32 {
  %dead = arith.addi %x, %x {test.erase} : i32
  %y = arith.muli %x, %x : i32
  return %y : i32
}

// AFTER-B:      func.func @b(%arg0: i32) -> i32 {
// AFTER-B-NEXT:   %2 = arith.subi %arg0, %arg0 : i32
// AFTER-B-NEXT:   return %2 : i32
func.func @b(%x: i32) -> i32 {
  %dead0 = arith.addi %x, %x {test.erase} : i32
  %dead1 = arith.muli %x, %x {test.erase} : i32
  %y = arith.subi %x, %x : i32
  return %y : i32
}

// AFTER-C:      func.func @c(%arg0: i32) -> i32 {
// AFTER-C-NEXT:   %1 = arith.muli %arg0, %arg0 : i32
// AFTER-C-NEXT:   %3 = arith.addi %1, %1 : i32
// AFTER-C-NEXT:   %2 = arith.addi %1, %1 : i32
// AFTER-C-NEXT:   return %2 : i32
func.func @c(%x: i32) -> i32 {
  %dead = arith.addi %x, %x {test.erase} : i32
  %y = arith.muli %x, %x : i32
  %z = arith.addi %y, %y {test.clone} : i32
  return %z : i32
}

// AFTER-D:      func.func @d(%arg0: index) {
// AFTER-D-NEXT:   %0 = arith.muli %arg0, %arg0 : index
// AFTER-D-NEXT:   test.isolated_region %0 {
// AFTER-D-NEXT:     %2 = arith.addi %0, %0 : index
// AFTER-D-NEXT:     "test.use"(%2) : (index) -> ()
func.func @d(%x: index) {
  %w = arith.muli %x, %x : index
  %v = arith.addi %x, %x {test.replace_with_previous} : index
  test.isolated_region %v {
    %r = arith.addi %v, %v : index
    "test.use"(%r) : (index) -> ()
  }
  return
}
}
