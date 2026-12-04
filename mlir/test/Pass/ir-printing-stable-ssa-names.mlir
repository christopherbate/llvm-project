// Checks that --mlir-print-ir-stable-ssa-names keeps the names of values and
// blocks that survive a pass when each function is printed at local scope.
// test-mutate-marked-ir clones, erases, and replaces the operations and erases
// the blocks marked with `test.*` attributes.

// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=STABLE

// Without the flag, the values and blocks after an erased one are renumbered.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-after-all -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEFAULT

// Every dump is valid IR. Each dump reparses on its own, as the dump headers
// start with a split marker. The dumps follow a line that is not a marker.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null 2> %t.dumps.mlir
// RUN: echo "// Dumps" > %t.reparse.mlir
// RUN: cat %t.dumps.mlir >> %t.reparse.mlir
// RUN: mlir-opt --split-input-file %t.reparse.mlir \
// RUN:   | FileCheck %s --check-prefix=REPARSE

// Numeric IDs survive the erasure of an earlier value, and a new value takes
// an ID greater than every ID assigned before in the function.

// STABLE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @numeric(%arg0: i32, %arg1: i32) -> i32 {
// STABLE-NEXT:    %0 = arith.addi %arg0, %arg1 {test.erase} : i32
// STABLE-NEXT:    %1 = arith.muli %arg0, %arg1 : i32
// STABLE-NEXT:    %2 = arith.subi %1, %arg0 {test.clone} : i32
// STABLE-NEXT:    return %2 : i32
// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @numeric(%arg0: i32, %arg1: i32) -> i32 {
// STABLE-NEXT:    %1 = arith.muli %arg0, %arg1 : i32
// STABLE-NEXT:    %3 = arith.subi %1, %arg0 : i32
// STABLE-NEXT:    %2 = arith.subi %1, %arg0 : i32
// STABLE-NEXT:    return %2 : i32

// DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// DEFAULT-NEXT:  func.func @numeric(%arg0: i32, %arg1: i32) -> i32 {
// DEFAULT-NEXT:    %0 = arith.muli %arg0, %arg1 : i32
// DEFAULT-NEXT:    %1 = arith.subi %0, %arg0 : i32
// DEFAULT-NEXT:    %2 = arith.subi %0, %arg0 : i32
// DEFAULT-NEXT:    return %2 : i32
func.func @numeric(%a: i32, %b: i32) -> i32 {
  %dead = arith.addi %a, %b {test.erase} : i32
  %x = arith.muli %a, %b : i32
  %y = arith.subi %x, %a {test.clone} : i32
  return %y : i32
}

// A textual name with a conflict suffix survives the erasure of the value
// that holds the unsuffixed name, and a new value whose name is taken gets a
// suffix instead of renaming the existing value.

// STABLE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @textual() -> (i32, i32) {
// STABLE-NEXT:    %c0_i32 = arith.constant {test.erase} 0 : i32
// STABLE-NEXT:    %c0_i32_0 = arith.constant 0 : i32
// STABLE-NEXT:    %c1_i32 = arith.constant {test.clone} 1 : i32
// STABLE-NEXT:    return %c0_i32_0, %c1_i32 : i32, i32
// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @textual() -> (i32, i32) {
// STABLE-NEXT:    %c0_i32_0 = arith.constant 0 : i32
// STABLE-NEXT:    %c1_i32_0 = arith.constant 1 : i32
// STABLE-NEXT:    %c1_i32 = arith.constant 1 : i32
// STABLE-NEXT:    return %c0_i32_0, %c1_i32 : i32, i32

// DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// DEFAULT-NEXT:  func.func @textual() -> (i32, i32) {
// DEFAULT-NEXT:    %c0_i32 = arith.constant 0 : i32
// DEFAULT-NEXT:    %c1_i32 = arith.constant 1 : i32
// DEFAULT-NEXT:    %c1_i32_0 = arith.constant 1 : i32
// DEFAULT-NEXT:    return %c0_i32, %c1_i32_0 : i32, i32
func.func @textual() -> (i32, i32) {
  %c0 = arith.constant {test.erase} 0 : i32
  %c0_dup = arith.constant 0 : i32
  %c1 = arith.constant {test.clone} 1 : i32
  return %c0_dup, %c1 : i32, i32
}

// Block labels survive the erasure of an earlier block.

// STABLE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @blocks(%arg0: i1) {
// STABLE-NEXT:    cf.br ^bb2
// STABLE-NEXT:  ^bb1:
// STABLE-NEXT:    cf.br ^bb2 {test.erase_block}
// STABLE-NEXT:  ^bb2:
// STABLE-NEXT:    cf.cond_br %arg0, ^bb3, ^bb4
// STABLE-NEXT:  ^bb3:
// STABLE-NEXT:    return
// STABLE-NEXT:  ^bb4:
// STABLE-NEXT:    return
// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @blocks(%arg0: i1) {
// STABLE-NEXT:    cf.br ^bb2
// STABLE-NEXT:  ^bb2:
// STABLE-NEXT:    cf.cond_br %arg0, ^bb3, ^bb4
// STABLE-NEXT:  ^bb3:
// STABLE-NEXT:    return
// STABLE-NEXT:  ^bb4:
// STABLE-NEXT:    return

// DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// DEFAULT-NEXT:  func.func @blocks(%arg0: i1) {
// DEFAULT-NEXT:    cf.br ^bb1
// DEFAULT-NEXT:  ^bb1:
// DEFAULT-NEXT:    cf.cond_br %arg0, ^bb2, ^bb3
func.func @blocks(%cond: i1) {
  cf.br ^live
^dead:
  cf.br ^live {test.erase_block}
^live:
  cf.cond_br %cond, ^then, ^else
^then:
  return
^else:
  return
}

// The default `arg<N>` names of nested region arguments survive the erasure of
// an earlier region, and the arguments of a new region take fresh `arg<N>`
// names instead of reusing the names of erased arguments.

// STABLE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @region_args(%arg0: index, %arg1: index, %arg2: index) {
// STABLE-NEXT:    scf.for %arg3 = %arg0 to %arg1 step %arg2 {
// STABLE-NEXT:      "test.use"(%arg3) : (index) -> ()
// STABLE-NEXT:    } {test.erase}
// STABLE-NEXT:    scf.for %arg4 = %arg0 to %arg1 step %arg2 {
// STABLE-NEXT:      scf.for %arg5 = %arg0 to %arg4 step %arg2 {
// STABLE-NEXT:        "test.use"(%arg4, %arg5) : (index, index) -> ()
// STABLE-NEXT:      }
// STABLE-NEXT:    } {test.clone}
// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @region_args(%arg0: index, %arg1: index, %arg2: index) {
// STABLE-NEXT:    scf.for %arg6 = %arg0 to %arg1 step %arg2 {
// STABLE-NEXT:      scf.for %arg7 = %arg0 to %arg6 step %arg2 {
// STABLE-NEXT:        "test.use"(%arg6, %arg7) : (index, index) -> ()
// STABLE-NEXT:      }
// STABLE-NEXT:    }
// STABLE-NEXT:    scf.for %arg4 = %arg0 to %arg1 step %arg2 {
// STABLE-NEXT:      scf.for %arg5 = %arg0 to %arg4 step %arg2 {
// STABLE-NEXT:        "test.use"(%arg4, %arg5) : (index, index) -> ()

// DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// DEFAULT-NEXT:  func.func @region_args(%arg0: index, %arg1: index, %arg2: index) {
// DEFAULT-NEXT:    scf.for %arg3 = %arg0 to %arg1 step %arg2 {
// DEFAULT-NEXT:      scf.for %arg4 = %arg0 to %arg3 step %arg2 {
// DEFAULT-NEXT:        "test.use"(%arg3, %arg4) : (index, index) -> ()
// DEFAULT-NEXT:      }
// DEFAULT-NEXT:    }
// DEFAULT-NEXT:    scf.for %arg3 = %arg0 to %arg1 step %arg2 {
// DEFAULT-NEXT:      scf.for %arg4 = %arg0 to %arg3 step %arg2 {
// DEFAULT-NEXT:        "test.use"(%arg3, %arg4) : (index, index) -> ()
func.func @region_args(%lb: index, %ub: index, %step: index) {
  scf.for %i = %lb to %ub step %step {
    "test.use"(%i) : (index) -> ()
  } {test.erase}
  scf.for %j = %lb to %ub step %step {
    scf.for %k = %lb to %j step %step {
      "test.use"(%j, %k) : (index, index) -> ()
    }
  } {test.clone}
  return
}

// `test.isolated_region` prints its region argument with the name of its
// operand. The values in the region never take a name of the enclosing
// function, so the dump stays valid when the operand changes, and they keep
// their names.

// STABLE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @shadow(%arg0: index) {
// STABLE-NEXT:    %0 = arith.muli %arg0, %arg0 : index
// STABLE-NEXT:    %1 = arith.addi %arg0, %arg0 {test.replace_with_previous} : index
// STABLE-NEXT:    test.isolated_region %1 {
// STABLE-NEXT:      %2 = arith.addi %1, %1 : index
// STABLE-NEXT:      %3 = arith.muli %2, %1 : index
// STABLE-NEXT:      "test.use"(%3) : (index) -> ()
// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @shadow(%arg0: index) {
// STABLE-NEXT:    %0 = arith.muli %arg0, %arg0 : index
// STABLE-NEXT:    test.isolated_region %0 {
// STABLE-NEXT:      %2 = arith.addi %0, %0 : index
// STABLE-NEXT:      %3 = arith.muli %2, %0 : index
// STABLE-NEXT:      "test.use"(%3) : (index) -> ()

// REPARSE-LABEL: func.func @shadow(
// REPARSE-LABEL: func.func @shadow(%arg0: index) {
// REPARSE-NEXT:    %0 = arith.muli %arg0, %arg0 : index
// REPARSE-NEXT:    test.isolated_region %0 {
// REPARSE-NEXT:      %1 = arith.addi %0, %0 : index
// REPARSE-NEXT:      %2 = arith.muli %1, %0 : index
// REPARSE-NEXT:      "test.use"(%2) : (index) -> ()
func.func @shadow(%arg0: index) {
  %w = arith.muli %arg0, %arg0 : index
  %v = arith.addi %arg0, %arg0 {test.replace_with_previous} : index
  test.isolated_region %v {
    %x = arith.addi %v, %v : index
    %y = arith.muli %x, %v : index
    "test.use"(%y) : (index) -> ()
  }
  return
}

// `test.isolated_regions` does not allow its region to shadow the names of
// the enclosing function. The values in the region take names distinct from
// the names of the function, and keep them when an earlier value of the
// function is erased.

// STABLE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @nested_isolated(%arg0: i32) -> i32 {
// STABLE-NEXT:    %c0_i32 = arith.constant 0 : i32
// STABLE-NEXT:    %0 = arith.addi %arg0, %arg0 {test.erase} : i32
// STABLE-NEXT:    %1 = arith.muli %arg0, %arg0 : i32
// STABLE-NEXT:    test.isolated_regions {
// STABLE-NEXT:    ^bb0(%arg1: i32):
// STABLE-NEXT:      %c0_i32_0 = arith.constant 0 : i32
// STABLE-NEXT:      %3 = arith.addi %arg1, %c0_i32_0 : i32
// STABLE-NEXT:      "test.use"(%3) : (i32) -> ()
// STABLE:         %2 = arith.addi %1, %c0_i32 : i32
// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// STABLE-NEXT:  func.func @nested_isolated(%arg0: i32) -> i32 {
// STABLE-NEXT:    %c0_i32 = arith.constant 0 : i32
// STABLE-NEXT:    %1 = arith.muli %arg0, %arg0 : i32
// STABLE-NEXT:    test.isolated_regions {
// STABLE-NEXT:    ^bb0(%arg1: i32):
// STABLE-NEXT:      %c0_i32_0 = arith.constant 0 : i32
// STABLE-NEXT:      %3 = arith.addi %arg1, %c0_i32_0 : i32
// STABLE-NEXT:      "test.use"(%3) : (i32) -> ()
// STABLE:         %2 = arith.addi %1, %c0_i32 : i32

// REPARSE-LABEL: func.func @nested_isolated(
// REPARSE-LABEL: func.func @nested_isolated(%arg0: i32) -> i32 {
// REPARSE-NEXT:    %c0_i32 = arith.constant 0 : i32
// REPARSE-NEXT:    %0 = arith.muli %arg0, %arg0 : i32
// REPARSE-NEXT:    test.isolated_regions {
// REPARSE-NEXT:    ^bb0(%arg1: i32):
// REPARSE-NEXT:      %c0_i32_0 = arith.constant 0 : i32
// REPARSE-NEXT:      %2 = arith.addi %arg1, %c0_i32_0 : i32
// REPARSE-NEXT:      "test.use"(%2) : (i32) -> ()
func.func @nested_isolated(%arg0: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %dead = arith.addi %arg0, %arg0 {test.erase} : i32
  %v = arith.muli %arg0, %arg0 : i32
  test.isolated_regions {
  ^bb0(%x: i32):
    %c0_inner = arith.constant 0 : i32
    %w = arith.addi %x, %c0_inner : i32
    "test.use"(%w) : (i32) -> ()
    "test.finish"() : () -> ()
  }
  %r = arith.addi %v, %c0 : i32
  return %r : i32
}
