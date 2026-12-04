# MLIR IR History Event Log Format

This document specifies the streaming [JSON Lines](https://jsonlines.org/) event
log format produced by `mlir::tracing::IRHistoryRecorder`
(`mlir/Debug/Observers/IRHistoryRecorder.h`), together with the design
rationale for the data model and each recorded field. Built on MLIR's
[Action Tracing](ActionTracing.md) framework, the format captures an
incremental, scrubbable history of textual MLIR IR transitions alongside
hierarchical action metadata, source provenance, and bisection indices so
visualizers (such as `mlir-cinema`), IDE plugins, analytics scripts, and
debugging tools can reconstruct and inspect program evolution without linking
MLIR.

[TOC]

## Overview

An IR History log (conventionally using the `.mlir-history.jsonl` suffix)
is a [UTF-8](https://en.wikipedia.org/wiki/UTF-8) **JSON Lines** stream:
every non-empty line is one self-contained JSON object terminated by `\n`.

A complete log contains records in the following order:

1. One `header` record (emitted lazily before the first event, or on
   `finalize()` if no actions ran).
2. One `initial` record capturing the baseline IR before the first observed
   action mutates it.
3. Zero or more interleaved `pass_begin` and `frame` records.
4. One `footer` record emitted when recording finishes.

Consumers reading from a shared stdout stream (for example when
`--record-ir-history-to=-` is used without `-o /dev/null`) may stop reading
after the `footer` record.

## Design Rationale

### Why JSON Lines instead of a single JSON document or binary format?

- **Crash resilience**: A single JSON object or container with a trailing index
  becomes unreadable if a compiler pass crashes or asserts mid-pipeline. Writing
  one complete JSON record per line guarantees that every transformation up to
  the crash point is immediately valid and replayable.
- **Constant-memory streaming writes**: The recorder writes each record directly
  to an output stream via `llvm::json::OStream` without buffering the entire
  compilation history in memory.
- **Tooling independence**: JSON Lines requires no schema compiler or custom
  binary decoder; logs can be inspected with `jq`, Python, or any lightweight
  standalone viewer.

### Why textual IR instead of MLIR bytecode or operation-graph diffs?

Consumers such as `mlir-cinema`, web explorers, IDE extensions, or LLM/MCP
debugging tools should not have to link MLIR dialects, parsers, or `MLIRContext`
just to inspect a recorded compilation. Storing textual MLIR makes every trace
self-contained across arbitrary downstream dialects and maps IR directly to
display lines.

### Why hybrid keyframes + line diffs with stable SSA names?

- Storing full IR text on every rewrite scales quadratically with program size
  across pipelines that fire hundreds of small canonicalizations and folds.
- Storing only forward diffs from the initial IR forces `O(N)` replay to seek
  backward or scrub to an arbitrary frame.
- Combining periodic full-IR **keyframes** with
  [Myers diff](https://en.wikipedia.org/wiki/Diff) line-level
  [**delta hunks**](https://en.wikipedia.org/wiki/Delta_encoding) (computed
  using Eugene Myers'
  [*O(ND)* difference algorithm](https://en.wikipedia.org/wiki/Longest_common_subsequence)
  for minimal [edit distance](https://en.wikipedia.org/wiki/Edit_distance))
  keeps logs compact while bounding random-access reconstruction to `O(K)` steps
  (where `K` is `keyframe_interval`). Precomputing hunks at record time also
  gives visualizers exact changed line ranges without re-running diff
  algorithms during interactive playback.
- By default (`IRHistoryConfig::stableSSANames = true`), the recorder passes an
  `AsmState::PersistentNameMap` across snapshots so surviving SSA values and
  blocks retain their names instead of cascadingly renumbering (`%1 -> %0`,
  `%2 -> %1`, ...) whenever an earlier operation is erased. This keeps delta
  hunks minimal and lets readers track values cleanly across transformations.

### Why separate `pass_begin` and completion `frame` records?

MLIR actions nest: a `PassExecutionAction` stays open on the stack while dozens
of nested `GreedyPatternRewriteIteration`, `ApplyPatternAction`,
`FoldOperationAction`, and `EraseDeadOpAction` actions run inside it. Emitting a
lightweight `pass_begin` record when a pass enters lets a consumer announce the
pass, advance its pipeline timeline, and move focus to the target symbol
*before* child rewrites begin. The matching completion `frame` closes the pass
with its total duration, `skipped_attempts`, and any net mutation not already
captured by child actions.

### Why capture `focus` with `AsmState::LocationMap` alongside `hunks`?

Diff hunks identify which lines changed *after* a rewrite, whereas
`AsmState::LocationMap` records the exact line of the target operation *before*
the rewrite (even if the rewrite erases or replaces that operation) and yields
the exact operation count (`num_ops`) from the same single printing pass.
Together, `before_line`, `after_line`, and `changed_start..changed_end` let a
viewer lock onto an operation before mutating it and keep the rewritten region
framed afterward.

### Why record `tag_index` and source `loc`?

- **`tag_index`**: Incremented unconditionally on every dispatched action of a
  given `tag` (including no-op attempts and uncaptured granularities), matching
  `mlir::tracing::DebugCounter`'s 0-based skip numbering. Anyone spotting a bad
  rewrite in a trace immediately knows the exact
  `--mlir-debug-counter=<tag>-skip=<tag_index>,<tag>-count=1` flag to isolate or
  bisect it.
- **`loc`**: Preserves MLIR source provenance (`FileLineColLoc`, `NameLoc`,
  `CallSiteLoc`, `FusedLoc`) captured before the target operation may be erased,
  letting IDE/Compiler Explorer viewers and provenance analyzers map lowered ops
  back to original frontend source lines.

### Why defer snapshots inside `DialectConversion` transactions?

In rollback mode, [Dialect Conversion](DialectConversion.md) defers operation
erasures until the conversion commits, leaving old and new operations
temporarily coexisting in an unverified state. Printing the module
mid-conversion forces `AsmPrinter` to fall back to generic operation syntax
(`"builtin.module"() ({ ...`) and would record rewrites that might later roll
back. Deferring child snapshots while an `ApplyConversionAction` is active
ensures every emitted frame is valid, pretty-printed IR representing committed
state, while still summarizing the applied patterns in the committed
`conversion` frame's `detail`.

### Why track `scope` explicitly?

When MLIR multi-threading is enabled, sibling passes execute concurrently on
distinct `IsIsolatedFromAbove` operations (for example separate `func.func`
ops; see [Pass Management](PassManagement.md)). Printing the parent module from
a worker thread would cause a
[data race](https://en.wikipedia.org/wiki/Race_condition#Data_race) with sibling
mutations. Scoping concurrent snapshots to the thread-exclusive enclosing pass
anchor—and tagging those frames with `scope`—makes recording thread-safe and
signals to consumers not to compute line diffs across unrelated function scopes.

## Record Schemas and Inline Examples

All timestamps (`ts_us`, `duration_us`) are non-negative integers in
microseconds relative to recorder construction time. Line numbers in `focus` and
`focus_line` are **1-based**; hunk `start` indices are **0-based**.

*(Note: on disk, every record is serialized as a single compact JSON line.)*

### `header`

Emitted once at the start of the stream to declare schema compatibility,
producer context, and the planned pass pipeline.

```json
{"type":"header","version":1,"tool":"mlir-opt","input":"matmul.mlir","pipeline":"builtin.module(func.func(canonicalize,convert-linalg-to-loops,cse))","granularity":"pattern","keyframe_interval":48,"start_epoch_ms":1796336667664}
```

| Field | Type | Why it is needed |
|---|---|---|
| `type` | string | Record discriminator (`"header"`). |
| `version` | integer | Schema version (`1`), allowing readers to reject incompatible future formats cleanly. |
| `tool` | string | Identifies the producing compiler (`"mlir-opt"`, `"mlir-reduce"`, or a downstream compiler name) for titles and status bars. |
| `input` | string | Identifies the compiled input source file for headers, window titles, and exports. |
| `pipeline` | string | Planned textual pass pipeline (`PassManager::printAsTextualPipeline`). Because actions only fire as passes run, this field lets timeline views display *upcoming* passes ahead of the current execution point. |
| `granularity` | string | Records whether the trace was captured at `"pass"`, `"iteration"`, or `"pattern"` granularity so consumers know what level of detail is present. |
| `keyframe_interval` | integer | Communicates the upper bound on delta chain length (`0` means every mutating frame is a keyframe). |
| `start_epoch_ms` | integer | Wall-clock recording start time in milliseconds since the [Unix epoch](https://en.wikipedia.org/wiki/Unix_time); enables deterministic timestamps in downstream exports (such as [asciicast v2](https://docs.asciinema.org/manual/asciicast/v2/) headers). |

### `initial`

Captures the baseline IR before the first observed action mutates it, anchoring
all subsequent deltas and baseline size telemetry.

```json
{"type":"initial","event_id":0,"ts_us":0,"root_op":"builtin.module","scope":"","num_lines":7,"num_ops":5,"ir":"module {\n  func.func @add_zero(%arg0: i32) -> i32 {\n    %c0 = arith.constant 0 : i32\n    %0 = arith.addi %arg0, %c0 : i32\n    return %0 : i32\n  }\n}\n"}
```

| Field | Type | Why it is needed |
|---|---|---|
| `type` | string | Record discriminator (`"initial"`). |
| `event_id` | integer | Monotonic 0-based stream index (`0`), establishing a total order across all event records. |
| `ts_us` | integer | Baseline timestamp (`0`) anchoring the relative microsecond clock. |
| `root_op` | string | Operation name of the snapshotted root (`"builtin.module"`, `"func.func"`, etc.) for initial header context. |
| `scope` | string | Symbol scope of the baseline snapshot (`""` for full module, `"@fn"` when scoped under multi-threading) so consumers can detect scope changes. |
| `num_lines` | integer | Baseline line count for initial telemetry and viewport/minimap sizing before splitting `ir`. |
| `num_ops` | integer | Baseline operation count (from `AsmState::LocationMap::size()`) seeding op-count [sparklines](https://en.wikipedia.org/wiki/Sparkline) and `op_delta` calculations. |
| `ir` | string | Complete baseline textual MLIR; serves as keyframe 0 for all subsequent delta hunks. |

### `pass_begin`

Emitted in `beforeExecute` whenever a non-adaptor pass (`kind == "pass"`)
starts executing.

```json
{"type":"pass_begin","event_id":1,"action_id":2,"parent_id":1,"tag_index":1,"depth":1,"tid":48192,"ts_us":42,"tag":"pass-execution","kind":"pass","name":"CanonicalizerPass","detail":"canonicalize","symbol":"@add_zero","op_name":"func.func","loc":{"file":"sample.mlir","line":2,"col":3},"anchor_path":[{"op":"builtin.module"},{"op":"func.func","symbol":"@add_zero"}],"focus_line":2}
```

| Field | Type | Why it is needed |
|---|---|---|
| `type` | string | Record discriminator (`"pass_begin"`). |
| `event_id` | integer | Monotonic event sequence number for ordering and playback indexing. |
| `action_id` | integer | Unique invocation ID matched against the pass's later completion `frame` to pair start/end lifecycle events (including nested passes). |
| `parent_id` | integer | `action_id` of the enclosing action on the same thread (`0` if root), allowing reconstruction of the action call tree. |
| `tag_index` | integer | 0-based dispatch index for `tag`, matching `DebugCounter`'s skip counter (`--mlir-debug-counter=<tag>-skip=<tag_index>,<tag>-count=1`). |
| `depth` | integer | Nesting depth from `ActionActiveStack::getDepth()`, distinguishing top-level passes from nested dynamic pipelines. |
| `tid` | integer | Producer thread ID so multi-threaded logs can disambiguate interleaved pass starts. |
| `ts_us` | integer | Pass start timestamp in microseconds for timeline progress and elapsed-time display. |
| `tag` | string | `Action::getTag()` (`"pass-execution"`), providing a stable machine identifier. |
| `kind` | string | Coarse category (`"pass"`), letting viewers style and filter pass boundaries uniformly. |
| `name` | string | `Action::getDisplayName()` (e.g. `"CanonicalizerPass"`), used for chapter banners and headers. |
| `detail` | string | `Action::printDetail()` (e.g. `"canonicalize"`), matching entries in `header.pipeline` so consumers can correlate observed passes with planned pipeline stages. |
| `symbol` | string | Enclosing `@symbol` (e.g. `"@add_zero"`), displayed in HUD badges and used to identify which function the pass targets. |
| `op_name` | string | Target operation name (e.g. `"func.func"` or `"builtin.module"`), clarifying pass granularity. |
| `loc` | object | Optional. Source provenance (`file`, `line`, `col`, and/or `name`) extracted from the target op's MLIR `Location` (omitted for `UnknownLoc`). |
| `anchor_path` | array\<object\> | Ancestor operation nesting path from root to target op (`[{"op": "builtin.module"}, {"op": "func.func", "symbol": "@add_zero"}]`), enabling consumers to group passes into an IR hierarchy tree mirroring `--mlir-print-ir-tree-dir` (including nested symbol tables such as `gpu.module` → `gpu.func`). |
| `focus_line` | integer | 1-based line of the pass's target op in the current snapshot so a viewer can focus the function before child rewrites fire (`0` if unavailable). |

### `frame`

Emitted on action completion (and for implicit `ir-update` frames between coarse
actions). A `frame` uses one of three encodings: `"delta"`, `"keyframe"`, or
`"none"`.

#### Example 1: Mutating `delta` frame (fold / pattern / [DCE](https://en.wikipedia.org/wiki/Dead-code_elimination))

```json
{"type":"frame","event_id":2,"action_id":5,"parent_id":4,"tag_index":0,"depth":3,"tid":48192,"ts_us":95,"duration_us":12,"tag":"fold-operation","kind":"fold","name":"arith.addi","detail":"fold arith.addi","stack":["CanonicalizerPass","GreedyPatternRewriteIteration","arith.addi"],"symbol":"@add_zero","op_name":"arith.addi","loc":{"file":"sample.mlir","line":4,"col":10},"scope":"","mutated":true,"skipped_attempts":0,"focus":{"before_line":4,"after_line":4,"changed_start":4,"changed_end":5},"stats":{"num_lines":6,"line_delta":-1,"num_ops":4,"op_delta":-1},"encoding":"delta","hunks":[{"start":3,"del":2,"ins":["    return %arg0 : i32"]}]}
```

#### Example 2: Mutating `keyframe` frame (with optional `hunks` for visual diffing)

Emitted when `keyframe_interval` is reached, when the diff exceeds 75% of the
full IR size, or on a scope change. When the scope did not change, `hunks` is
still attached alongside `ir` so consumers can animate or highlight the exact
lines that changed even across a keyframe boundary:

```json
{"type":"frame","event_id":38,"action_id":91,"parent_id":88,"tag_index":0,"depth":2,"tid":48192,"ts_us":6710,"duration_us":410,"tag":"apply-conversion","kind":"conversion","name":"DialectConversion","detail":"7 pattern attempts (ForLowering)","stack":["SCFToControlFlowPass","DialectConversion"],"symbol":"@matmul","op_name":"func.func","loc":{"file":"matmul.mlir","line":2,"col":3},"scope":"","mutated":true,"skipped_attempts":7,"focus":{"before_line":2,"after_line":8,"changed_start":8,"changed_end":49},"stats":{"num_lines":78,"line_delta":42,"num_ops":55,"op_delta":28},"encoding":"keyframe","ir":"module {\n  func.func @matmul(...) {\n    ...\n  }\n}\n","hunks":[{"start":7,"del":28,"ins":["    cf.br ^bb1(%c0 : index)","    ^bb1(%0: index):","    ..."]}]}
```

#### Example 3: Implicit `ir-update` frame (uninstrumented worklist setup)

Some drivers mutate IR between actions (for example `OperationFolder` constant
[common subexpression elimination (CSE)](https://en.wikipedia.org/wiki/Common_subexpression_elimination)
before `GreedyPatternRewriteIteration` begins). When a captured coarse action
detects that the IR fingerprint drifted prior to execution, the recorder emits
an `"ir-update"` frame attributed to the enclosing pass rather than blaming the
next unrelated child action (omitting `tag_index` because it is not a dispatched
`Action`):

```json
{"type":"frame","event_id":7,"action_id":2,"parent_id":2,"depth":2,"tid":48192,"ts_us":2110,"duration_us":0,"tag":"ir-update","kind":"iteration","name":"CanonicalizerPass","detail":"constant CSE / worklist setup","stack":["CanonicalizerPass","GreedyPatternRewriteIteration"],"symbol":"@matmul","op_name":"func.func","loc":{"file":"matmul.mlir","line":2,"col":3},"scope":"","mutated":true,"skipped_attempts":0,"focus":{"before_line":6,"after_line":6,"changed_start":6,"changed_end":7},"stats":{"num_lines":18,"line_delta":-1,"num_ops":10,"op_delta":-1},"encoding":"delta","hunks":[{"start":5,"del":2,"ins":["    linalg.fill ins(%cst : f32) outs(%arg3 : memref<16x16xf32>)"]}]}
```

#### Example 4: Unchanged pass completion (`encoding: "none"`)

When a pass completes without net changes relative to the last emitted frame
(either because it was a no-op pass like a redundant `cse`, or because its child
patterns already emitted all mutations), a compact `encoding: "none"` record
closes the pass on the timeline without duplicating IR:

```json
{"type":"frame","event_id":3,"action_id":2,"parent_id":1,"tag_index":1,"depth":1,"tid":48192,"ts_us":140,"duration_us":98,"tag":"pass-execution","kind":"pass","name":"CanonicalizerPass","detail":"canonicalize","stack":["CanonicalizerPass"],"symbol":"@add_zero","op_name":"func.func","loc":{"file":"sample.mlir","line":2,"col":3},"mutated":false,"skipped_attempts":3,"stats":{"num_lines":6,"line_delta":0,"num_ops":4,"op_delta":0},"encoding":"none"}
```

#### `frame` Field Reference

| Field | Type | Why it is needed |
|---|---|---|
| `type` | string | Record discriminator (`"frame"`). |
| `event_id` | integer | Monotonic event sequence number for total ordering and seek indexing. |
| `action_id` | integer | Matches the corresponding `pass_begin` (for passes) and uniquely identifies this action in the tree. |
| `parent_id` | integer | Links child patterns/folds/iterations to their enclosing pass or iteration. |
| `tag_index` | integer | Present on dispatched `Action` frames (omitted on synthetic `"ir-update"`). 0-based per-tag dispatch counter matching `--mlir-debug-counter=<tag>-skip=<tag_index>` for direct bisection. |
| `depth` | integer | Action nesting depth for hierarchical filtering or indentation. |
| `tid` | integer | Thread ID for attributing concurrent actions in multi-threaded compilations. |
| `ts_us` | integer | Completion timestamp in microseconds for timeline clocks. |
| `duration_us` | integer | Wall execution time of the action, allowing performance overlays and pass timing displays. |
| `tag` | string | Machine-stable `Action::getTag()` (e.g. `"apply-pattern"`, `"fold-operation"`, `"erase-dead-op"`, `"pass-execution"`, `"ir-update"`). |
| `kind` | string | Coarse category (`"pass"`, `"iteration"`, `"conversion"`, `"pattern"`, `"fold"`, `"dce"`, `"custom"`). Drives replay granularity filtering (`all`/`iteration`/`pass`), pacing heuristics, and color/badge styling without hardcoding every action tag. |
| `name` | string | Human-readable `Action::getDisplayName()` (e.g. pattern class name, pass name, or folded op name) for titles and callouts. |
| `detail` | string | Structured secondary context from `Action::printDetail()` (e.g. `arith.addi -> (arith.constant)`, CLI pass name, or conversion pattern summary). |
| `stack` | array\<string\> | Pre-flattened breadcrumb of enclosing non-adaptor action display names, allowing stateless rendering of any single frame without walking parent pointers. |
| `symbol` | string | Enclosing `@symbol` name captured *before* execution (safe even if the target op is erased), displayed in headers and status bars. |
| `op_name` | string | Target operation name captured *before* execution, preserving what operation was matched/folded/erased. |
| `loc` | object | Optional. Source provenance extracted from the target op's MLIR `Location` before execution (see below; omitted for `UnknownLoc`). |
| `scope` | string | Present when `mutated == true`. Identifies the isolated snapshot scope (`""` for module, `"@fn"` for concurrent function pass) so consumers know when a frame represents a different scope rather than an edit to the previous scope. |
| `mutated` | boolean | Distinguishes state-changing frames from unchanged pass completion ticks. |
| `skipped_attempts` | integer | Counts how many no-op or uncaptured child attempts (e.g. failed pattern matches) occurred under this action, conveying compiler work without bloating the log with no-op frames. |
| `focus` | object | Present when `mutated == true`. Precomputed camera/viewport framing coordinates (see below). |
| `stats` | object | Post-frame IR size and deltas for live telemetry and sparklines (see below). |
| `encoding` | string | Tells the reconstructor whether to replace IR (`"keyframe"`), apply `hunks` (`"delta"`), or leave IR unchanged (`"none"`). |
| `ir` | string | Present when `encoding == "keyframe"`. Full post-action IR text enabling `O(K)` random-access seek. |
| `hunks` | array\<object\> | Present on `"delta"` frames (required for reconstruction) and optionally on same-scope `"keyframe"` frames (enabling exact diff highlighting across keyframe boundaries). |

#### `loc` Sub-object (Source Provenance)

```json
"loc": {"file": "kernel.py", "line": 42, "col": 8, "name": "my_kernel"}
```

| Field | Type | Why it is needed |
|---|---|---|
| `file` | string | Source filename from `FileLineColLoc` (unwrapped through `NameLoc`, `CallSiteLoc`, and `FusedLoc`); omitted if no file location is attached. |
| `line` | integer | 1-based source line number (present when `file` is present). |
| `col` | integer | 1-based source column number (present when `file` is present). |
| `name` | string | Optional symbol/debug label from `NameLoc` (e.g. Python variable or layer name). |

#### `focus` Sub-object

```json
"focus": {"before_line": 4, "after_line": 4, "changed_start": 4, "changed_end": 5}
```

| Field | Type | Why it is needed |
|---|---|---|
| `before_line` | integer | 1-based line of the matched op in the *pre-action* snapshot (from `AsmState::LocationMap`); lets a viewer lock onto the op before mutating it even if the op is deleted. |
| `after_line` | integer | 1-based anchor line in the *post-action* snapshot. |
| `changed_start` | integer | First 1-based changed line in the post-action IR; defines the top of the visual focus region. |
| `changed_end` | integer | Last 1-based changed line in the post-action IR (inclusive); lets a viewer decide whether the full edit fits in the viewport or needs scrolling/framing. |

#### `stats` Sub-object

```json
"stats": {"num_lines": 6, "line_delta": -1, "num_ops": 4, "op_delta": -1}
```

| Field | Type | Why it is needed |
|---|---|---|
| `num_lines` | integer | Post-action line count without requiring consumers to reconstruct the full IR just to plot metrics or check document size. |
| `line_delta` | integer | Net line change (`+N`/`-N`) for callout badges and pacing heuristics (`0` on scope switches). |
| `num_ops` | integer | Exact post-action operation count from `AsmState::LocationMap`, powering IR-size sparklines across the whole compilation. |
| `op_delta` | integer | Net operation count change for live telemetry deltas (`0` on scope switches). |

#### Diff Hunk Object (`hunks[]`)

```json
{"start": 3, "del": 2, "ins": ["    return %arg0 : i32"]}
```

| Field | Type | Why it is needed |
|---|---|---|
| `start` | integer | 0-based line index in the *pre-frame* line array where the edit begins. |
| `del` | integer | Number of pre-frame lines removed starting at `start` (`0` for pure insertion). |
| `ins` | array\<string\> | Exact replacement lines inserted at `start` (empty `[]` for pure deletion). |

### `footer`

Emitted once when recording completes (`IRHistoryRecorder::finalize()` or
destructor) to summarize the session and mark a clean end-of-stream.

```json
{"type":"footer","succeeded":true,"total_events":55,"mutating_frames":40,"keyframes":3,"total_attempts":718,"duration_us":11882}
```

| Field | Type | Why it is needed |
|---|---|---|
| `type` | string | Record discriminator (`"footer"`). Also acts as an explicit end-of-stream sentinel when reading from pipes. |
| `succeeded` | boolean | Records whether the pass pipeline succeeded or failed (distinguishing clean completions from mid-pipeline failures/crashes). |
| `total_events` | integer | Total count of `initial`, `pass_begin`, and `frame` records emitted; enables integrity checks against truncated streams. |
| `mutating_frames` | integer | Count of state-changing frames for summary reports. |
| `keyframes` | integer | Count of full-IR keyframes (including `initial`) for compression/seek diagnostics. |
| `total_attempts` | integer | Total captured action completions evaluated (including no-ops), showing how much compiler work was filtered out. |
| `duration_us` | integer | Total recording duration in microseconds. |

## IR State Reconstruction

### Line Normalization

When splitting full-IR strings (`ir`) into line arrays, lines are delimited by
`\n`, trailing `\r` characters are stripped, and `\t` characters are expanded to
4-column tab stops. Hunk `ins` entries are pre-normalized in the same way so
applying hunks never introduces raw tabs or carriage returns.

### Applying Hunks (Worked Example)

Suppose the pre-frame line array `L` (from `initial`) has 7 lines (0-based):

```text
0: module {
1:   func.func @add_zero(%arg0: i32) -> i32 {
2:     %c0 = arith.constant 0 : i32
3:     %0 = arith.addi %arg0, %c0 : i32
4:     return %0 : i32
5:   }
6: }
```

And a `delta` frame arrives with:

```json
"hunks": [
  {"start": 2, "del": 1, "ins": []},
  {"start": 3, "del": 2, "ins": ["    return %arg0 : i32"]}
]
```

Hunk `start` indices are always in **pre-frame** coordinates, sorted ascending
with non-overlapping `[start, start + del)` spans. Applying hunks in **reverse
order** keeps earlier indices invariant:

1. Apply `{"start": 3, "del": 2, "ins": ["    return %arg0 : i32"]}`:
   erases lines 3..4 (`%0 = arith.addi ...` and `return %0 : i32`) and inserts
   `    return %arg0 : i32` at index 3.
2. Apply `{"start": 2, "del": 1, "ins": []}`:
   erases line 2 (`%c0 = arith.constant 0 : i32`).

Resulting post-frame line array `L'` (5 lines):

```text
0: module {
1:   func.func @add_zero(%arg0: i32) -> i32 {
2:     return %arg0 : i32
3:   }
4: }
```

### Random-Access Seeking

To reconstruct the IR at any event index `i`:

1. Map `i` to the most recent state-bearing event `s <= i` (`type == "initial"`
   or `frame` with `mutated == true`).
2. Walk backward from `s` to the nearest `k <= s` where `type == "initial"` or
   `encoding == "keyframe"`.
3. Initialize `L = splitLines(events[k].ir)`.
4. For each `j` in `(k, s]` with `type == "frame"` and `mutated == true`:
   - If `encoding == "keyframe"`, set `L = splitLines(events[j].ir)`.
   - Otherwise (`encoding == "delta"`), apply `events[j].hunks` to `L` in
     reverse hunk order.

## Recording Semantics

### Granularity Levels

`IRHistoryGranularity` controls which action kinds are evaluated for
snapshots:

- **`pass`**: Captures leaf passes (`kind == "pass"`). Adaptors, iterations,
  conversions, patterns, folds, and dead-op erasures are skipped on a fast path
  in `beforeExecute` without formatting strings or probing location maps (while
  still incrementing `tag_index` for exact `DebugCounter` alignment).
- **`iteration`**: Captures `pass`, `iteration`, and `conversion` actions.
- **`pattern`** *(default)*: Captures all of the above plus `pattern`, `fold`,
  `dce`, and `custom` actions.

`OpToOpPassAdaptor` actions (`kind == "adaptor"`) are never emitted as frames;
they remain on the internal stack solely to preserve parent/depth structure.

### Change Gating and Keyframe Promotion

The recorder maintains a per-scope `OperationFingerPrint` (a
[SHA-1](https://en.wikipedia.org/wiki/SHA-1) structural hash) map. If an action
does not change its scope's fingerprint—or if the resulting textual diff is
empty (e.g. only unprinted metadata changed)—no mutating frame is emitted, and
the attempt increments the enclosing action's `skipped_attempts`. When
`includeUnchangedPasses` is enabled (default), unchanged leaf passes still emit
an `encoding == "none"` completion frame so timeline displays remain accurate.

A mutating frame is promoted to `encoding == "keyframe"` when any of the
following holds:

- The snapshot scope changed (`scope` or root operation changed).
- `framesSinceKeyframe + 1 >= keyframeInterval` (or `keyframeInterval == 0`).
- The serialized hunk text exceeds 75% of the full printed IR size.

### Multi-Threading and `--split-input-file`

- **Single-threaded (`--mlir-disable-threading`)**: Every snapshot prints the
  full top-level module (`scope == ""`).
- **Multi-threaded**: Top-level module passes snapshot the full module; nested
  concurrent passes snapshot their thread-exclusive enclosing pass anchor
  (`scope == "@func_name"`). Because fingerprints are tracked per scope,
  interleaved no-op attempts across threads do not trigger spurious keyframes.
- **`--split-input-file`**: `mlir-opt` and `mlir-reduce` share a single recorder
  across chunks via `IRHistoryConfig::externalRecorder` and call
  `resetScopeState()` between chunks so all chunks are recorded cleanly in one
  `header .. footer` stream.

## Producing Event Logs

### Command-Line Options

Tools built on `MlirOptMain`, `MlirReduceMain`, or `tracing::DebugConfig` expose
these flags:

- `--record-ir-history-to=<filename>`: Write the IR history event log to
  `<filename>`, or `-` for stdout (pair with `-o /dev/null` when writing to
  stdout).
- `--ir-history-granularity=pass|iteration|pattern`: Select capture
  granularity (default: `pattern`).
- `--ir-history-keyframe-interval=<N>`: Force a keyframe at least every `N`
  mutating frames (default: `48`).
- `--ir-history-elide-elements=<N>`: Elide dense elements attributes with
  more than `N` elements (`-1` disables elision; default: `16`).

```sh
mlir-opt input.mlir \
  --mlir-disable-threading \
  --pass-pipeline="builtin.module(func.func(canonicalize,cse))" \
  --record-ir-history-to=history.mlir-history.jsonl \
  -o /dev/null
```

### Programmatic C++ API

Downstream compilers can configure recording through `tracing::DebugConfig` and
`tracing::InstallDebugHandler` (or attach `tracing::IRHistoryRecorder`
directly to an `ExecutionContext`):

```cpp
#include "mlir/Debug/CLOptionsSetup.h"
#include "mlir/Debug/Observers/IRHistoryRecorder.h"

mlir::tracing::DebugConfig debugConfig;
debugConfig.recordIRHistoryTo("history.mlir-history.jsonl");
debugConfig.getIRHistoryConfig().granularity =
    mlir::tracing::IRHistoryGranularity::Pattern;
debugConfig.getIRHistoryConfig().toolName = "my-compiler";

mlir::tracing::InstallDebugHandler debugHandler(context, debugConfig);
if (auto *recorder = debugHandler.getIRHistoryRecorder())
  recorder->setPlannedPipeline(pipelineStr);
```

Custom downstream `tracing::ActionImpl` subclasses integrate automatically by
overriding `getKind()`, `getDisplayName()`, and `printDetail(raw_ostream &)`:

```cpp
class FuseTileAction : public mlir::tracing::ActionImpl<FuseTileAction> {
public:
  using Base = mlir::tracing::ActionImpl<FuseTileAction>;
  FuseTileAction(llvm::ArrayRef<mlir::IRUnit> units, llvm::StringRef rule)
      : Base(units), rule(rule) {}
  static constexpr llvm::StringLiteral tag = "my-compiler.fuse-tile";
  llvm::StringRef getKind() const override { return "pattern"; }
  llvm::StringRef getDisplayName() const override { return rule; }
  void printDetail(llvm::raw_ostream &os) const override {
    os << "tile-and-fuse " << rule;
  }

private:
  llvm::StringRef rule;
};
```

## Complete Minimal Stream Example

Putting all record types together, a full `.mlir-history.jsonl` file for folding
`%arg0 + 0` and erasing the dead constant looks like:

```json
{"type":"header","version":1,"tool":"mlir-opt","input":"sample.mlir","pipeline":"builtin.module(func.func(canonicalize))","granularity":"pattern","keyframe_interval":48,"start_epoch_ms":1796336667664}
{"type":"initial","event_id":0,"ts_us":0,"root_op":"builtin.module","scope":"","num_lines":7,"num_ops":5,"ir":"module {\n  func.func @add_zero(%arg0: i32) -> i32 {\n    %c0 = arith.constant 0 : i32\n    %0 = arith.addi %arg0, %c0 : i32\n    return %0 : i32\n  }\n}\n"}
{"type":"pass_begin","event_id":1,"action_id":2,"parent_id":1,"tag_index":1,"depth":1,"tid":48192,"ts_us":42,"tag":"pass-execution","kind":"pass","name":"CanonicalizerPass","detail":"canonicalize","symbol":"@add_zero","op_name":"func.func","loc":{"file":"sample.mlir","line":2,"col":3},"focus_line":2}
{"type":"frame","event_id":2,"action_id":5,"parent_id":4,"tag_index":0,"depth":3,"tid":48192,"ts_us":95,"duration_us":12,"tag":"fold-operation","kind":"fold","name":"arith.addi","detail":"fold arith.addi","stack":["CanonicalizerPass","GreedyPatternRewriteIteration","arith.addi"],"symbol":"@add_zero","op_name":"arith.addi","loc":{"file":"sample.mlir","line":4,"col":10},"scope":"","mutated":true,"skipped_attempts":0,"focus":{"before_line":4,"after_line":4,"changed_start":4,"changed_end":5},"stats":{"num_lines":6,"line_delta":-1,"num_ops":4,"op_delta":-1},"encoding":"delta","hunks":[{"start":3,"del":2,"ins":["    return %arg0 : i32"]}]}
{"type":"frame","event_id":3,"action_id":6,"parent_id":4,"tag_index":0,"depth":3,"tid":48192,"ts_us":118,"duration_us":6,"tag":"erase-dead-op","kind":"dce","name":"arith.constant","detail":"erase trivially dead arith.constant","stack":["CanonicalizerPass","GreedyPatternRewriteIteration","arith.constant"],"symbol":"@add_zero","op_name":"arith.constant","loc":{"file":"sample.mlir","line":3,"col":11},"scope":"","mutated":true,"skipped_attempts":0,"focus":{"before_line":3,"after_line":3,"changed_start":3,"changed_end":3},"stats":{"num_lines":5,"line_delta":-1,"num_ops":3,"op_delta":-1},"encoding":"delta","hunks":[{"start":2,"del":1,"ins":[]}]}
{"type":"frame","event_id":4,"action_id":2,"parent_id":1,"tag_index":1,"depth":1,"tid":48192,"ts_us":140,"duration_us":98,"tag":"pass-execution","kind":"pass","name":"CanonicalizerPass","detail":"canonicalize","stack":["CanonicalizerPass"],"symbol":"@add_zero","op_name":"func.func","loc":{"file":"sample.mlir","line":2,"col":3},"mutated":false,"skipped_attempts":3,"stats":{"num_lines":5,"line_delta":0,"num_ops":3,"op_delta":0},"encoding":"none"}
{"type":"footer","succeeded":true,"total_events":5,"mutating_frames":2,"keyframes":1,"total_attempts":5,"duration_us":150}
```
