# MLIR Cinema (`mlir-cinema`)

[TOC]

`mlir-cinema` is a standalone, native C++ terminal visualizer that replays
[IR History Event Logs](../IRHistoryFormat.md) (`.mlir-history.jsonl`)
produced by `mlir-opt`, `mlir-reduce`, or downstream MLIR-based compilers. It
links only `LLVMSupport` and requires no external TUI or recording libraries.

Rather than printing static before/after IR dumps, `mlir-cinema` animates
compilation as a smooth terminal playback with a spring-damped virtual camera,
choreographed diff transitions, MLIR syntax highlighting, a live pass pipeline
timeline, telemetry sparklines, source provenance, `DebugCounter` bisection
hints, and a half-block code minimap. It also exports deterministic
[asciicast v2](https://docs.asciinema.org/manual/asciicast/v2/) (`.cast`)
recordings for sharing in web players or converting to GIFs.

## Quick Start

### 1. Record an IR history log

Run `mlir-opt` (or any tool wired with `tracing::DebugConfig`) with
`--record-ir-history-to`:

```sh
mlir-opt input.mlir \
  --mlir-disable-threading \
  --pass-pipeline="builtin.module(func.func(canonicalize,convert-linalg-to-loops,canonicalize,cse,convert-scf-to-cf,canonicalize,cse))" \
  --record-ir-history-to=history.mlir-history.jsonl \
  -o /dev/null
```

Using `--mlir-disable-threading` records full-module snapshots on a single
timeline. When multi-threading is enabled, concurrent passes are safely scoped
to their enclosing isolated operations.

### 2. Replay interactively in the terminal

```sh
mlir-cinema history.mlir-history.jsonl
```

### 3. Export a shareable `.cast` recording

```sh
mlir-cinema history.mlir-history.jsonl \
  --theme=tokyo-night \
  --cols=124 --rows=36 --fps=24 \
  --export-cast=history.cast
```

The exported `.cast` file is standard asciicast v2 with pass-boundary chapter
markers (`"m"`) and can be played with `asciinema play trace.cast`, embedded in
`asciinema-player`, or rendered to a GIF with `agg`:

```sh
agg --font-size 15 --line-height 1.15 --fps-cap 24 trace.cast trace.gif
```

## Interface Layout

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ ◈ MLIR CINEMA  ◆ PATTERN  LinalgRewrite · linalg.matmul   ▶ PLAY  1.00x 9/45 │
│ ConvertLinalgToLoopsPass › LinalgRewrite              @matmul filter:pattern │
│ ━━━━━━━━━━━━━━━━━━━━●─────────────────────────────────────────────────────── │
├──────────────────┬──────────────────────────────────────────────────┬────────┤
│ PIPELINE TIMELINE│  22   %4 = affine.apply #map(%arg5)  ▲ 21 above  │┃▄▄▄    │
│ ──────────────── │  23   %5 = memref.load %arg1[%3, %4]             │┃████   │
│ ✓ canonicalize +6│   · − %10 = affine.apply #map(%arg5)             │┃████   │
│ ▶ convert-lin +22│  28 + %10 = arith.mulf %2, %5 : f32              │┃███    │
│ ○ canonicalize   │  29 + %11 = arith.addf %8, %10 : f32             │┃▄▄     │
│ ○ cse            │  30 + memref.store %11, %arg3[%9, %arg5]         │┃       │
│ ──────────────── │                                                  │        │
│ TELEMETRY        │                                                  │        │
│ Ops: 43 (-1)     │                                                  │        │
│ Lines: 55 (-1)   │                                                  │        │
│ ◆2 ✦7 ✕3 · 3.3ms │                                                  │        │
│ ▃▂▂▃▃▅▅▆▆▅▄▅▆█▇▆ │                                                  │        │
├──────────────────┴──────────────────────────────────────────────────┴────────┤
│ Space Play/Pause  ←/→ Step  [/] Pass  +/- Speed  g Granularity  L22-53/55    │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Top Cinema Bar**: Displays the active action category badge (`PASS`,
  `PATTERN`, `FOLD`, `DCE`, `CONVERT`, `ITER`), cleaned display name and detail,
  enclosing action breadcrumb, target `@symbol`, active granularity filter,
  play/pause indicator, speed multiplier, step counter, and a continuous
  progress track.
- **Pipeline Timeline & Telemetry Sidebar** (auto-shown when width ≥ 94,
  toggleable with `p`): Lists completed (`✓`), active (`▶`), and upcoming (`○`)
  passes correlated with `header.pipeline`, per-pass rewrite counts, live op and
  line counts with deltas, pattern/fold/DCE tallies, elapsed compile timestamp,
  source provenance (`file:line:col`), `DebugCounter` dispatch index
  (`<tag>#<tag_index>`), and an IR-size sparkline across the full compilation.
- **Center MLIR Stage**: Syntax-highlighted MLIR IR with line numbers, animated
  change gutter (`┃`, `−`, `+`), scroll-context badges (`▲ N lines above` /
  `▼ N lines below`), floating action callout pills, and pass chapter banners on
  `pass_begin`.
- **Half-Block Code Minimap** (auto-shown when width ≥ 76, toggleable with `m`):
  Renders the full module's indentation silhouette using Unicode half-blocks
  (`▀`, `▄`, `█`) at 2× vertical resolution, highlighting active diff lines and
  framing the camera's current viewport.
- **Footer Bar**: In live interactive TTY mode, displays keyboard shortcut
  hints alongside the viewport line range and active theme. In non-interactive
  modes (`--export-cast` and `--render-frame`), interactive hints are omitted
  and replaced by a clean status strip (`tool · input · @symbol · N rewrites ·
  elapsed`).

## Camera, Choreography, and Pacing

- **Spring-Damped Virtual Camera**: Vertical and horizontal viewport positions
  are driven by an analytical critically-damped spring. Target line ranges are
  framed near the upper third (~30% from the top) using a comfort deadzone
  (`[18%, 74%]` of viewport height) so adjacent rewrites keep the camera calm
  while distant edits pan smoothly.
- **3-Beat Mutation Choreography**:
  1. **Focus**: Locks the camera onto the pre-action lines and illuminates the
     target region with a floating action badge.
  2. **Morph**: For small and medium edits, shows deleted lines inline with
     coral tint and strikethrough above emerald inserted lines wiping in from
     left to right. For large structural replacements (more than 10 deleted and
     10 inserted lines, such as loop or dialect lowering), cross-dissolves the
     old block out and cascade-reveals the new IR in place so newly generated
     code stays framed inside the viewport.
  3. **Settle**: Smoothly cools highlight glows back into full MLIR syntax
     highlighting.
- **Adaptive Burst Pacing**: Automatically accelerates consecutive bursts of
  small pattern/fold/DCE rewrites into a brisk montage cadence while giving
  major structural lowerings and pass transitions longer beats—all scaled by
  the `--speed` multiplier.
- **Live Granularity Filtering**: A single fine-grained (`pattern`) log can be
  replayed at `all` (pattern/fold/DCE), `iteration`, or `pass` granularity via
  `--granularity` or the `g` keybinding. When coarsened, pass-to-pass diffs are
  synthesized on the fly.

## Command-Line Options

| Option | Default | Description |
|---|---|---|
| `<input IR history log>` | *(required)* | Path to an IR History JSON Lines log, or `-` for stdin. |
| `--speed=<float>` | `1.0` | Initial playback speed multiplier (clamped to `[0.1, 32.0]`). |
| `--fps=<int>` | `30` | Target render framerate (clamped to `[5, 60]`). |
| `--theme=<name>` | `tokyo-night` | Color theme (see [Color Themes](#color-themes)). |
| `--granularity=all\|iteration\|pass` | `all` | Replay action granularity filter. |
| `--paused` | `false` | Start live playback paused at frame 0. |
| `--loop` | `false` | Loop live playback continuously. |
| `--exit-on-end` | `false` | Exit automatically shortly after live playback completes. |
| `--no-sidebar` | `false` | Hide the pipeline timeline and telemetry sidebar. |
| `--no-minimap` | `false` | Hide the half-block code minimap. |
| `--export-cast=<file.cast>` | *(none)* | Deterministically export the full playback to an asciicast v2 `.cast` file and exit. |
| `--cols=<int>` | terminal / `120` | Override viewport width in columns (minimum `40`). |
| `--rows=<int>` | terminal / `36` (`38` for cast) | Override viewport height in rows (minimum `14`). |
| `--render-frame=<int>` | `-1` (disabled) | Render a single 0-based track step non-interactively and exit. |
| `--render-beat=<float>` | `0.45` | Beat progress in `[0, 1)` used with `--render-frame` (`0.1` focus, `0.45` morph, `0.85` settle). |
| `--plain` | `false` | Omit ANSI escape sequences in `--render-frame` output. |
| `--summary` | `false` | Print event log statistics and pipeline stage summary without launching the TUI. |

## Interactive Controls

| Key | Action |
|---|---|
| `Space` | Play / pause |
| `→` / `l` | Pause and step forward one event |
| `←` / `h` | Pause and step backward one event |
| `]` / `[` | Jump to next / previous pass |
| `↑` / `k`, `↓` / `j` | Scroll camera up / down manually |
| `+` / `=` | Increase playback speed (`×1.25`) |
| `-` / `_` | Decrease playback speed (`÷1.25`) |
| `g` | Cycle replay granularity filter (`pattern` → `iter` → `pass`) |
| `t` | Cycle color theme |
| `p` | Toggle pipeline timeline sidebar |
| `m` | Toggle half-block code minimap |
| `r` | Restart playback from initial IR |
| `q` / `Ctrl-C` | Quit and restore terminal state |

## Color Themes

`mlir-cinema` ships six 24-bit truecolor palettes selectable via `--theme` or
live with `t`:

- `tokyo-night` *(default)* — deep midnight slate with cyan/amber/violet accents
- `catppuccin-mocha` — warm espresso dark background with soft pastels
- `dracula` — high-contrast midnight neon palette
- `nord` — cool arctic blue-grey palette
- `gruvbox` — warm retro charcoal and amber palette
- `solarized-light` — light paper palette suited for bright terminals and slides

## Exporting, Headless Modes, and Platform Support

- **Deterministic `.cast` Export (`--export-cast`)**: Runs the exact same
  double-buffered diff renderer at simulated timestamps (`1 / fps`), deriving
  the header `timestamp` from `header.start_epoch_ms` so repeated exports of the
  same log are byte-for-byte identical. Each `pass_begin` emits an asciicast v2
  marker (`[t, "m", "<pass>"]`), allowing `agg --select marker:<pass>..` or
  `asciinema-player` to jump directly between passes.
- **Single-Frame Inspection (`--render-frame`) & Log Summary (`--summary`)**:
  Useful in tests, CI, or scripts to inspect specific transformations or verify
  log statistics without an interactive TTY:
  ```sh
  mlir-cinema history.mlir-history.jsonl --summary
  mlir-cinema history.mlir-history.jsonl --render-frame=8 --render-beat=0.5 --plain --cols=120 --rows=32
  ```
- **Platform Support**: Live interactive TTY playback uses POSIX `termios`,
  alternate screen buffers, DEC 2026 synchronized output (for flicker-free
  frames), and `SIGWINCH` live resize handling. Non-interactive modes
  (`--export-cast`, `--render-frame`, `--summary`) work on all platforms
  including Windows.
