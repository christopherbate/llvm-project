// Checks that --mlir-print-ir-stable-ssa-names keeps names stable across dumps
// printed at module scope, and that the names restart for each module the
// pass manager runs on.

// RUN: mlir-opt %s --split-input-file --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(test-func-erase-arg,func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-module-scope --mlir-print-ir-stable-ssa-names \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --check-prefix=STABLE

// RUN: mlir-opt %s --split-input-file --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(test-func-erase-arg,func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-after-all --mlir-print-ir-module-scope \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEFAULT

// Function arguments keep their names when an earlier argument is erased, and
// each function keeps its names in the dumps of the passes that run on the
// other functions.

// STABLE-LABEL: IR Dump Before{{.*}}test-func-erase-arg
// STABLE-NEXT:  module {
// STABLE-NEXT:    func.func @first(%arg0: i32 {test.erase_this_arg}, %arg1: i32) -> i32 {
// STABLE-NEXT:      %0 = arith.addi %arg1, %arg1 {test.erase} : i32
// STABLE-NEXT:      %1 = arith.muli %arg1, %arg1 : i32
// STABLE-NEXT:      return %1 : i32
// STABLE-NEXT:    }
// STABLE-NEXT:    func.func @second(%arg0: i32) -> i32 {
// STABLE-NEXT:      %0 = arith.addi %arg0, %arg0 {test.erase} : i32
// STABLE-NEXT:      %1 = arith.muli %arg0, %arg0 : i32
// STABLE-NEXT:      return %1 : i32

// STABLE-LABEL: IR Dump After{{.*}}test-func-erase-arg
// STABLE-NEXT:  module {
// STABLE-NEXT:    func.func @first(%arg1: i32) -> i32 {
// STABLE-NEXT:      %0 = arith.addi %arg1, %arg1 {test.erase} : i32

// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@first
// STABLE-NEXT:  module {
// STABLE-NEXT:    func.func @first(%arg1: i32) -> i32 {
// STABLE-NEXT:      %1 = arith.muli %arg1, %arg1 : i32
// STABLE-NEXT:      return %1 : i32
// STABLE-NEXT:    }
// STABLE-NEXT:    func.func @second(%arg0: i32) -> i32 {
// STABLE-NEXT:      %0 = arith.addi %arg0, %arg0 {test.erase} : i32
// STABLE-NEXT:      %1 = arith.muli %arg0, %arg0 : i32

// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@second
// STABLE-NEXT:  module {
// STABLE-NEXT:    func.func @first(%arg1: i32) -> i32 {
// STABLE-NEXT:      %1 = arith.muli %arg1, %arg1 : i32
// STABLE-NEXT:      return %1 : i32
// STABLE-NEXT:    }
// STABLE-NEXT:    func.func @second(%arg0: i32) -> i32 {
// STABLE-NEXT:      %1 = arith.muli %arg0, %arg0 : i32
// STABLE-NEXT:      return %1 : i32

// DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@second
// DEFAULT-NEXT:  module {
// DEFAULT-NEXT:    func.func @first(%arg0: i32) -> i32 {
// DEFAULT-NEXT:      %0 = arith.muli %arg0, %arg0 : i32
// DEFAULT-NEXT:      return %0 : i32
// DEFAULT-NEXT:    }
// DEFAULT-NEXT:    func.func @second(%arg0: i32) -> i32 {
// DEFAULT-NEXT:      %0 = arith.muli %arg0, %arg0 : i32
// DEFAULT-NEXT:      return %0 : i32
func.func @first(%unused: i32 {test.erase_this_arg}, %a: i32) -> i32 {
  %dead = arith.addi %a, %a {test.erase} : i32
  %x = arith.muli %a, %a : i32
  return %x : i32
}

func.func @second(%a: i32) -> i32 {
  %dead = arith.addi %a, %a {test.erase} : i32
  %x = arith.muli %a, %a : i32
  return %x : i32
}

// -----

// The names restart for the next module: the clone takes the ID after the
// highest one in this function, not an ID that continues from the functions of
// the previous module.

// STABLE-LABEL: IR Dump Before{{.*}}test-func-erase-arg
// STABLE-NEXT:  module {
// STABLE-NEXT:    func.func @first(%arg0: i32) -> i32 {
// STABLE-NEXT:      %0 = arith.addi %arg0, %arg0 {test.clone} : i32
// STABLE-NEXT:      return %0 : i32

// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@first
// STABLE-NEXT:  module {
// STABLE-NEXT:    func.func @first(%arg0: i32) -> i32 {
// STABLE-NEXT:      %1 = arith.addi %arg0, %arg0 : i32
// STABLE-NEXT:      %0 = arith.addi %arg0, %arg0 : i32
// STABLE-NEXT:      return %0 : i32
func.func @first(%a: i32) -> i32 {
  %x = arith.addi %a, %a {test.clone} : i32
  return %x : i32
}

// -----

// The values of a function take names distinct from the values of the
// enclosing module, and both keep their names when a value of the function is
// erased.

// STABLE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir{{.*}}@module_values
// STABLE-NEXT:  module {
// STABLE-NEXT:    %c1_i32 = arith.constant 1 : i32
// STABLE-NEXT:    %0 = arith.addi %c1_i32, %c1_i32 : i32
// STABLE-NEXT:    func.func @module_values(%arg0: i32) -> i32 {
// STABLE-NEXT:      %c1_i32_0 = arith.constant 1 : i32
// STABLE-NEXT:      %1 = arith.addi %arg0, %arg0 {test.erase} : i32
// STABLE-NEXT:      %2 = arith.muli %arg0, %c1_i32_0 : i32
// STABLE-NEXT:      return %2 : i32

// STABLE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@module_values
// STABLE-NEXT:  module {
// STABLE-NEXT:    %c1_i32 = arith.constant 1 : i32
// STABLE-NEXT:    %0 = arith.addi %c1_i32, %c1_i32 : i32
// STABLE-NEXT:    func.func @module_values(%arg0: i32) -> i32 {
// STABLE-NEXT:      %c1_i32_0 = arith.constant 1 : i32
// STABLE-NEXT:      %2 = arith.muli %arg0, %c1_i32_0 : i32
// STABLE-NEXT:      return %2 : i32

// DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@module_values
// DEFAULT-NEXT:  module {
// DEFAULT-NEXT:    %c1_i32 = arith.constant 1 : i32
// DEFAULT-NEXT:    %0 = arith.addi %c1_i32, %c1_i32 : i32
// DEFAULT-NEXT:    func.func @module_values(%arg0: i32) -> i32 {
// DEFAULT-NEXT:      %c1_i32_0 = arith.constant 1 : i32
// DEFAULT-NEXT:      %1 = arith.muli %arg0, %c1_i32_0 : i32
// DEFAULT-NEXT:      return %1 : i32
%c1 = arith.constant 1 : i32
%m = arith.addi %c1, %c1 : i32
func.func @module_values(%a: i32) -> i32 {
  %c1_inner = arith.constant 1 : i32
  %dead = arith.addi %a, %a {test.erase} : i32
  %x = arith.muli %a, %c1_inner : i32
  return %x : i32
}
