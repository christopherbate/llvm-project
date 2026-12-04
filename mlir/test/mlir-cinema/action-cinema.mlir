// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline="builtin.module(func.func(canonicalize,cse))" \
// RUN:   --record-ir-history-to=%t.mlir-history.jsonl -o /dev/null
// RUN: FileCheck %s --check-prefix=CHECK-TRACE-JSONL < %t.mlir-history.jsonl
// RUN: mlir-cinema %t.mlir-history.jsonl --summary | FileCheck %s --check-prefix=CHECK-SUMMARY
// RUN: mlir-cinema %t.mlir-history.jsonl --render-frame=0 --render-beat=0.1 --speed=10 --plain --cols=110 --rows=26 | FileCheck %s --check-prefix=CHECK-RENDER
// RUN: mlir-cinema %t.mlir-history.jsonl --render-frame=2 --render-beat=0.95 --speed=16 --plain --cols=110 --rows=26 | FileCheck %s --check-prefix=CHECK-BEAT-NO-OVERSHOOT
// RUN: mlir-cinema %t.mlir-history.jsonl --export-cast=%t.cast --cols=100 --rows=26 --fps=10
// RUN: FileCheck %s --check-prefix=CHECK-CAST < %t.cast

// Test `--ir-history-granularity=pass` records pass-level mutations cleanly
// without emitting intermediate iteration/pattern frames.
// RUN: mlir-opt %s --mlir-disable-threading \
// RUN:   --pass-pipeline="builtin.module(func.func(canonicalize,cse))" \
// RUN:   --ir-history-granularity=pass \
// RUN:   --record-ir-history-to=%t.pass.mlir-history.jsonl -o /dev/null
// RUN: FileCheck %s --check-prefix=CHECK-PASS-JSONL < %t.pass.mlir-history.jsonl
// RUN: mlir-cinema %t.pass.mlir-history.jsonl --summary | FileCheck %s --check-prefix=CHECK-PASS-ONLY

// Test multi-threaded execution (including erasing an isolated dead private
// function via symbol-dce) and UTF-8 / tab characters in IR.
// RUN: mlir-opt %s \
// RUN:   --pass-pipeline="builtin.module(symbol-dce,func.func(canonicalize,cse))" \
// RUN:   --record-ir-history-to=%t.mt.mlir-history.jsonl -o /dev/null
// RUN: mlir-cinema %t.mt.mlir-history.jsonl --summary | FileCheck %s --check-prefix=CHECK-MT

// Test `--split-input-file` captures chunks cleanly into a single log.
// RUN: mlir-opt %s --split-input-file --mlir-disable-threading \
// RUN:   --pass-pipeline="builtin.module(func.func(canonicalize))" \
// RUN:   --record-ir-history-to=%t.split.mlir-history.jsonl -o /dev/null
// RUN: mlir-cinema %t.split.mlir-history.jsonl --summary | FileCheck %s --check-prefix=CHECK-SPLIT

func.func private @dead_helper() {
  return
}

func.func @cinema_sample(%arg0: i32) -> i32 attributes {note = "café — \t tab"} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %dead = arith.addi %c0, %c1 : i32
  %sum = arith.addi %arg0, %c0 : i32
  %dup = arith.addi %sum, %sum : i32
  %dup2 = arith.addi %sum, %sum : i32
  %out = arith.addi %dup, %dup2 : i32
  return %out : i32
}

// -----

func.func @second_chunk(%x: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %res = arith.addi %x, %zero : i32
  return %res : i32
}

// CHECK-TRACE-JSONL: "type":"pass_begin"{{.*}}"tag_index":{{[0-9]+}}{{.*}}"loc":{"file":"{{.*}}action-cinema.mlir"{{.*}}"anchor_path":[{"op":"builtin.module"},{"op":"func.func","symbol":"@
// CHECK-TRACE-JSONL: "type":"frame"{{.*}}"tag_index":{{[0-9]+}}{{.*}}"loc":{"file":"{{.*}}action-cinema.mlir"

// CHECK-SUMMARY: MLIR IR History Summary
// CHECK-SUMMARY:   Tool:        mlir-opt
// CHECK-SUMMARY:   Granularity: pattern
// CHECK-SUMMARY:   Status:      success
// CHECK-SUMMARY:   Pipeline stages (6):
// CHECK-SUMMARY:     [1] canonicalize (CanonicalizerPass)
// CHECK-SUMMARY:     [2] cse (CSEPass)

// CHECK-RENDER: MLIR CINEMA
// CHECK-RENDER: PIPELINE TIMELINE
// CHECK-RENDER: func.func @cinema_sample
// CHECK-RENDER: TELEMETRY
// CHECK-RENDER-NOT: Play/Pause

// Verify `--render-frame=2 --render-beat=0.95 --speed=16` stays on step 3/N
// instead of overshooting to step 4/N and shows source loc + bisect hint.
// CHECK-BEAT-NO-OVERSHOOT: 3/
// CHECK-BEAT-NO-OVERSHOOT: action-cinema{{.*}}:{{[0-9]+}}:{{[0-9]+}}
// CHECK-BEAT-NO-OVERSHOOT: pass-execution#{{[0-9]+}}

// CHECK-CAST: "version":2,"width":100,"height":26
// CHECK-CAST-NOT: Play/Pause
// CHECK-CAST: ,"m","canonicalize"
// CHECK-CAST: ,"m","cse"

// CHECK-PASS-JSONL-NOT: "kind":"iteration"
// CHECK-PASS-JSONL-NOT: "kind":"pattern"
// CHECK-PASS-JSONL: "kind":"pass","name":"CanonicalizerPass"{{.*}}"mutated":true

// CHECK-PASS-ONLY: MLIR IR History Summary
// CHECK-PASS-ONLY:   Granularity: pass
// CHECK-PASS-ONLY:   Mutating:    {{[1-9]}}

// CHECK-MT: MLIR IR History Summary
// CHECK-MT:   Status:      success
// CHECK-MT:   [1] symbol-dce (SymbolDCEPass)

// CHECK-SPLIT: MLIR IR History Summary
// CHECK-SPLIT:   Status:      success
// CHECK-SPLIT:   Pipeline stages (3):
