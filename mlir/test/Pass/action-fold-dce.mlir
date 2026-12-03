// RUN: mlir-opt %s --mlir-disable-threading --canonicalize \
// RUN:   --log-actions-to=- -o /dev/null | FileCheck %s --check-prefix=CHECK-LOG

// RUN: mlir-opt %s --mlir-disable-threading --canonicalize \
// RUN:   --log-actions-to=- --log-mlir-actions-filter=%s -o /dev/null \
// RUN:   | FileCheck %s --check-prefix=CHECK-LOG

// RUN: mlir-opt %s --mlir-disable-threading --canonicalize="region-simplify=disabled" \
// RUN:   --mlir-debug-counter=fold-operation-count=0,erase-dead-op-count=0,apply-pattern-count=0 \
// RUN:   | FileCheck %s --check-prefix=CHECK-SKIP

func.func @fold_and_dce(%arg0: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %dead = arith.addi %c0, %c1 : i32
  %folded = arith.addi %arg0, %c0 : i32
  return %folded : i32
}

// CHECK-LOG-DAG: Action `erase-dead-op` on `arith.addi`
// CHECK-LOG-DAG: Action `fold-operation` on `arith.addi`

// CHECK-SKIP-LABEL: func.func @fold_and_dce
// CHECK-SKIP: arith.addi %c0_i32, %c1_i32 : i32
// CHECK-SKIP: arith.addi %arg0, %c0_i32 : i32
