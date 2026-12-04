// Checks that --mlir-print-ir-stable-ssa-names keeps names stable across dumps
// of IR that fails to verify, which are printed in the generic form.

// RUN: mlir-opt %s --verify-each=0 --mlir-disable-threading \
// RUN:   --pass-pipeline='builtin.module(func.func(test-mutate-marked-ir,test-mutate-marked-ir),symbol-dce,symbol-dce,func.func(cse))' \
// RUN:   --mlir-print-ir-before-all --mlir-print-ir-after-all \
// RUN:   --mlir-print-ir-stable-ssa-names -o /dev/null 2>&1 | FileCheck %s

// The first pass erases the terminator, so the function no longer verifies.
// The clone takes a fresh ID and keeps it in the dumps that follow.

// CHECK-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// CHECK-NEXT:  func.func @invalid(%arg0: i32) -> i32 {
// CHECK-NEXT:    %0 = arith.addi %arg0, %arg0 {test.clone} : i32
// CHECK-NEXT:    %1 = arith.muli %0, %0 : i32
// CHECK-NEXT:    return {test.erase} %1 : i32

// CHECK-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// CHECK-NEXT:  "func.func"()
// CHECK-NEXT:  ^bb0(%arg0: i32):
// CHECK-NEXT:    %2 = "arith.addi"(%arg0, %arg0)
// CHECK-NEXT:    %0 = "arith.addi"(%arg0, %arg0)
// CHECK-NEXT:    %1 = "arith.muli"(%0, %0)

// CHECK-LABEL: IR Dump Before{{.*}}test-mutate-marked-ir
// CHECK-NEXT:  "func.func"()
// CHECK-NEXT:  ^bb0(%arg0: i32):
// CHECK-NEXT:    %2 = "arith.addi"(%arg0, %arg0)
// CHECK-NEXT:    %0 = "arith.addi"(%arg0, %arg0)
// CHECK-NEXT:    %1 = "arith.muli"(%0, %0)

// CHECK-LABEL: IR Dump After{{.*}}test-mutate-marked-ir
// CHECK-NEXT:  "func.func"()
// CHECK-NEXT:  ^bb0(%arg0: i32):
// CHECK-NEXT:    %2 = "arith.addi"(%arg0, %arg0)
// CHECK-NEXT:    %0 = "arith.addi"(%arg0, %arg0)
// CHECK-NEXT:    %1 = "arith.muli"(%0, %0)
// In the generic form, all values of the module take unique names. The values
// of @valid that lose their names to @invalid take fresh names, and keep them in
// the next dumps. Its block arguments, which the generic form names `%arg<N>`,
// keep the names requested in the custom form.

// CHECK-LABEL: IR Dump Before{{.*}}symbol-dce
// CHECK:         ^bb0(%arg2: tensor<4xf32>, %arg1: tensor<4xf32>):
// CHECK-NEXT:      %3 = "linalg.generic"(%arg2, %arg1)
// CHECK:           ^bb0(%arg3: f32, %arg4: f32):
// CHECK-NEXT:        %4 = "arith.addf"(%arg3, %arg4)
// CHECK-LABEL: IR Dump After{{.*}}symbol-dce
// CHECK-LABEL: IR Dump Before{{.*}}symbol-dce
// CHECK-LABEL: IR Dump After{{.*}}symbol-dce
// CHECK:         ^bb0(%arg2: tensor<4xf32>, %arg1: tensor<4xf32>):
// CHECK-NEXT:      %3 = "linalg.generic"(%arg2, %arg1)
// CHECK:           ^bb0(%arg3: f32, %arg4: f32):
// CHECK-NEXT:        %4 = "arith.addf"(%arg3, %arg4)

// CHECK-LABEL: IR Dump After{{.*}}cse
// CHECK-LABEL: IR Dump After{{.*}}cse
// CHECK-NEXT:  func.func @valid(%arg2: tensor<4xf32>, %arg1: tensor<4xf32>)
// CHECK-NEXT:    %3 = linalg.generic
// CHECK-NEXT:    ^bb0(%in: f32, %out: f32):
// CHECK-NEXT:      %4 = arith.addf %in, %out : f32

#map = affine_map<(d0) -> (d0)>
func.func @invalid(%a: i32) -> i32 {
  %0 = arith.addi %a, %a {test.clone} : i32
  %1 = arith.muli %0, %0 : i32
  "func.return"(%1) {test.erase} : (i32) -> ()
}

func.func @valid(%t: tensor<4xf32>, %u: tensor<4xf32>) -> tensor<4xf32> {
  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%t : tensor<4xf32>) outs(%u : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %s = arith.addf %in, %out : f32
    linalg.yield %s : f32
  } -> tensor<4xf32>
  return %r : tensor<4xf32>
}
