// Checks that --mlir-print-ir-stable-ssa-names composes with the printing flags
// that change how values are numbered, and with printing only after changes.

// With unique SSA IDs, numeric IDs are unique across the whole dump and stay
// stable across the functions.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-module-scope --mlir-print-unique-ssa-ids \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNIQUE
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-after-all --mlir-print-ir-module-scope \
// RUN:   --mlir-print-unique-ssa-ids -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNIQUE-DEFAULT

// With unique SSA IDs, the functions printed one at a time after a module dump
// keep the names of the module dump, and new values take IDs after every ID of
// that dump, so the functions keep their names when the module is printed.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(symbol-dce,func.func(test-mutate-marked-ir),symbol-dce)' \
// RUN:   --mlir-print-ir-after-all --mlir-print-unique-ssa-ids \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNIQUE-LOCAL

// Names requested through locations are kept while the request is unchanged,
// and a new value does not take the name of an erased value.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-stable-ssa-names --mlir-use-nameloc-as-prefix \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --check-prefix=NAMELOC

// When printing value users, operations without results keep their IDs.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-value-users --mlir-print-ir-stable-ssa-names \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --check-prefix=USERS
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-after-all --mlir-print-value-users -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=USERS-DEFAULT

// Printing does not change the IR, so a pass that changes nothing is not
// dumped after it runs, and the dumps of a pass that changes the IR keep the
// names.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir,test-mutate-marked-ir))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-after-change \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHANGE

// UNIQUE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir{{.*}}@first
// UNIQUE-NEXT:  module {
// UNIQUE-NEXT:    func.func @first(%arg0: i32) -> i32 {
// UNIQUE-NEXT:      %0 = arith.addi %arg0, %arg0 {test.erase} : i32
// UNIQUE-NEXT:      %1 = arith.muli %arg0, %arg0 : i32
// UNIQUE-NEXT:      %2 = arith.subi %1, %arg0 : i32
// UNIQUE-NEXT:      return %2 : i32
// UNIQUE-NEXT:    }
// UNIQUE-NEXT:    func.func @second(%arg1: i32) -> i32 {
// UNIQUE-NEXT:      %3 = arith.muli %arg1, %arg1 : i32
// UNIQUE-NEXT:      return %3 : i32
// UNIQUE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@first
// UNIQUE-NEXT:  module {
// UNIQUE-NEXT:    func.func @first(%arg0: i32) -> i32 {
// UNIQUE-NEXT:      %1 = arith.muli %arg0, %arg0 : i32
// UNIQUE-NEXT:      %2 = arith.subi %1, %arg0 : i32
// UNIQUE-NEXT:      return %2 : i32
// UNIQUE-NEXT:    }
// UNIQUE-NEXT:    func.func @second(%arg1: i32) -> i32 {
// UNIQUE-NEXT:      %3 = arith.muli %arg1, %arg1 : i32
// UNIQUE-NEXT:      return %3 : i32
// UNIQUE-NEXT:    }
// UNIQUE-NEXT:    func.func @users(%arg2: i32) {
// UNIQUE-NEXT:      %4 = arith.addi %arg2, %arg2 {test.erase} : i32
// UNIQUE-NEXT:      %5 = arith.muli %arg2, %arg2 : i32

// UNIQUE-DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir{{.*}}@first
// UNIQUE-DEFAULT-NEXT:  module {
// UNIQUE-DEFAULT-NEXT:    func.func @first(%arg3: i32) -> i32 {
// UNIQUE-DEFAULT-NEXT:      %6 = arith.muli %arg3, %arg3 : i32
// UNIQUE-DEFAULT-NEXT:      %7 = arith.subi %6, %arg3 : i32
// UNIQUE-DEFAULT-NEXT:      return %7 : i32
// UNIQUE-DEFAULT-NEXT:    }
// UNIQUE-DEFAULT-NEXT:    func.func @second(%arg2: i32) -> i32 {
// UNIQUE-DEFAULT-NEXT:      %5 = arith.muli %arg2, %arg2 : i32
// UNIQUE-DEFAULT-NEXT:      return %5 : i32

// UNIQUE-LOCAL-LABEL: IR Dump After{{.*}}symbol-dce
// UNIQUE-LOCAL:         func.func @nameloc(%arg3: i32) -> i32 {
// UNIQUE-LOCAL-NEXT:      %6 = arith.addi %arg3, %arg3 {test.erase} : i32
// UNIQUE-LOCAL-NEXT:      %7 = arith.muli %arg3, %arg3 : i32
// UNIQUE-LOCAL-NEXT:      %8 = arith.subi %7, %arg3 {test.clone} : i32
// UNIQUE-LOCAL-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// UNIQUE-LOCAL-NEXT:  func.func @first(%arg0: i32) -> i32 {
// UNIQUE-LOCAL-NEXT:    %1 = arith.muli %arg0, %arg0 : i32
// UNIQUE-LOCAL-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// UNIQUE-LOCAL-NEXT:  func.func @second(%arg1: i32) -> i32 {
// UNIQUE-LOCAL-NEXT:    %3 = arith.muli %arg1, %arg1 : i32
// UNIQUE-LOCAL-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// UNIQUE-LOCAL-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// UNIQUE-LOCAL-NEXT:  func.func @nameloc(%arg3: i32) -> i32 {
// UNIQUE-LOCAL-NEXT:    %7 = arith.muli %arg3, %arg3 : i32
// UNIQUE-LOCAL-NEXT:    %9 = arith.subi %7, %arg3 : i32
// UNIQUE-LOCAL-NEXT:    %8 = arith.subi %7, %arg3 : i32
// UNIQUE-LOCAL-LABEL: IR Dump After{{.*}}symbol-dce
// UNIQUE-LOCAL-NEXT:  module {
// UNIQUE-LOCAL-NEXT:    func.func @first(%arg0: i32) -> i32 {
// UNIQUE-LOCAL-NEXT:      %1 = arith.muli %arg0, %arg0 : i32
// UNIQUE-LOCAL-NEXT:      %2 = arith.subi %1, %arg0 : i32
// UNIQUE-LOCAL-NEXT:      return %2 : i32
// UNIQUE-LOCAL-NEXT:    }
// UNIQUE-LOCAL-NEXT:    func.func @second(%arg1: i32) -> i32 {
// UNIQUE-LOCAL-NEXT:      %3 = arith.muli %arg1, %arg1 : i32
// UNIQUE-LOCAL:         func.func @nameloc(%arg3: i32) -> i32 {
// UNIQUE-LOCAL-NEXT:      %7 = arith.muli %arg3, %arg3 : i32
// UNIQUE-LOCAL-NEXT:      %9 = arith.subi %7, %arg3 : i32
// UNIQUE-LOCAL-NEXT:      %8 = arith.subi %7, %arg3 : i32

// USERS-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// USERS-NEXT:  func.func @first(%arg0: i32) -> i32 {
// USERS-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// USERS-NEXT:  func.func @first(%arg0: i32) -> i32 {
// USERS-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// USERS-NEXT:  func.func @second(%arg0: i32) -> i32 {
// USERS-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// USERS-NEXT:  func.func @users(%arg0: i32) {
// USERS-NEXT:    // %arg0 is used by %1, %0
// USERS-NEXT:    %0 = arith.addi %arg0, %arg0 {test.erase} : i32 // unused
// USERS-NEXT:    %1 = arith.muli %arg0, %arg0 : i32 // users: %3, %2
// USERS-NEXT:    "test.sink"(%1) : (i32) -> () // id: %2
// USERS-NEXT:    "test.sink"(%1) : (i32) -> () // id: %3
// USERS-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// USERS-NEXT:  func.func @users(%arg0: i32) {
// USERS-NEXT:    // %arg0 is used by %1
// USERS-NEXT:    %1 = arith.muli %arg0, %arg0 : i32 // users: %3, %2
// USERS-NEXT:    "test.sink"(%1) : (i32) -> () // id: %2
// USERS-NEXT:    "test.sink"(%1) : (i32) -> () // id: %3

// USERS-DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// USERS-DEFAULT-NEXT:  func.func @first(%arg0: i32) -> i32 {
// USERS-DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// USERS-DEFAULT-NEXT:  func.func @second(%arg0: i32) -> i32 {
// USERS-DEFAULT-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// USERS-DEFAULT-NEXT:  func.func @users(%arg0: i32) {
// USERS-DEFAULT-NEXT:    // %arg0 is used by %0
// USERS-DEFAULT-NEXT:    %0 = arith.muli %arg0, %arg0 : i32 // users: %2, %1
// USERS-DEFAULT-NEXT:    "test.sink"(%0) : (i32) -> () // id: %1
// USERS-DEFAULT-NEXT:    "test.sink"(%0) : (i32) -> () // id: %2

// CHANGE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// CHANGE-NEXT:  func.func @first(%arg0: i32) -> i32 {
// CHANGE-NEXT:    %0 = arith.addi %arg0, %arg0 {test.erase} : i32
// CHANGE-NEXT:    %1 = arith.muli %arg0, %arg0 : i32
// CHANGE-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// CHANGE-NEXT:  func.func @first(%arg0: i32) -> i32 {
// CHANGE-NEXT:    %1 = arith.muli %arg0, %arg0 : i32
// CHANGE-NEXT:    %2 = arith.subi %1, %arg0 : i32
// CHANGE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// CHANGE-NEXT:  func.func @first(%arg0: i32) -> i32 {
// CHANGE-NEXT:    %1 = arith.muli %arg0, %arg0 : i32
// CHANGE-NEXT:    %2 = arith.subi %1, %arg0 : i32
// CHANGE-NOT:   IR Dump After
// CHANGE-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// CHANGE-NEXT:  func.func @second(%arg0: i32) -> i32 {
func.func @first(%a: i32) -> i32 {
  %dead = arith.addi %a, %a {test.erase} : i32
  %x = arith.muli %a, %a : i32
  %y = arith.subi %x, %a : i32
  return %y : i32
}

func.func @second(%a: i32) -> i32 {
  %x = arith.muli %a, %a : i32
  return %x : i32
}

func.func @users(%a: i32) {
  %dead = arith.addi %a, %a {test.erase} : i32
  %x = arith.muli %a, %a : i32
  "test.sink"(%x) : (i32) -> ()
  "test.sink"(%x) : (i32) -> ()
  return
}

// NAMELOC-LABEL: func.func @nameloc(%arg0: i32) -> i32 {
// NAMELOC-NEXT:    %x = arith.addi %arg0, %arg0 {test.erase} : i32
// NAMELOC-NEXT:    %x_0 = arith.muli %arg0, %arg0 : i32
// NAMELOC-NEXT:    %x_1 = arith.subi %x_0, %arg0 {test.clone} : i32
// NAMELOC-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// NAMELOC-NEXT:  func.func @nameloc(%arg0: i32) -> i32 {
// NAMELOC-NEXT:    %x_0 = arith.muli %arg0, %arg0 : i32
// NAMELOC-NEXT:    %x_2 = arith.subi %x_0, %arg0 : i32
// NAMELOC-NEXT:    %x_1 = arith.subi %x_0, %arg0 : i32
func.func @nameloc(%a: i32) -> i32 {
  %dead = arith.addi %a, %a {test.erase} : i32 loc("x")
  %x = arith.muli %a, %a : i32 loc("x")
  %y = arith.subi %x, %a {test.clone} : i32 loc("x")
  return %y : i32
}
