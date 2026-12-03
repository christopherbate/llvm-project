// UNSUPPORTED: system-windows
// RUN: mlir-reduce %s --no-implicit-module --log-actions-to=%t.log \
// RUN:   -opt-reduction-pass='opt-pass=cse test=%S/script/failure-test.sh' \
// RUN:   -o /dev/null
// RUN: FileCheck %s < %t.log

func.func @cse_action_log(%arg0: i32, %arg1: i32) {
  %0 = arith.addi %arg0, %arg1 : i32
  %1 = arith.addi %arg0, %arg1 : i32
  %2 = "test.op_crash_long"(%0, %0, %1) : (i32, i32, i32) -> i32
  return
}

// CHECK: begins {{.*}} Action `pass-execution`
// CHECK: completed `pass-execution`
