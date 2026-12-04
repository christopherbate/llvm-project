//===- IRHistoryRecorder.cpp - IR History Event Log Observer --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Debug/Observers/IRHistoryRecorder.h"
#include "mlir/IR/Action.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::tracing;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

static std::string sanitizeLine(llvm::StringRef raw) {
  if (!raw.empty() && raw.back() == '\r')
    raw = raw.drop_back();
  if (raw.find('\t') == llvm::StringRef::npos)
    return raw.str();
  std::string out;
  out.reserve(raw.size() + 8);
  size_t col = 0;
  for (char c : raw) {
    if (c == '\t') {
      size_t spaces = 4 - (col % 4);
      out.append(spaces, ' ');
      col += spaces;
    } else {
      out.push_back(c);
      ++col;
    }
  }
  return out;
}

static std::vector<std::string> splitLines(llvm::StringRef text) {
  std::vector<std::string> lines;
  if (text.empty())
    return lines;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t nl = text.find('\n', pos);
    if (nl == llvm::StringRef::npos) {
      lines.emplace_back(sanitizeLine(text.substr(pos)));
      break;
    }
    lines.emplace_back(sanitizeLine(text.substr(pos, nl - pos)));
    pos = nl + 1;
  }
  return lines;
}

static Operation *extractOperation(const IRUnit &unit) {
  if (auto *op = llvm::dyn_cast_if_present<Operation *>(unit))
    return op;
  if (auto *region = llvm::dyn_cast_if_present<Region *>(unit))
    return region->getParentOp();
  if (auto *block = llvm::dyn_cast_if_present<Block *>(unit))
    return block->getParentOp();
  if (auto val = llvm::dyn_cast_if_present<Value>(unit)) {
    if (Operation *def = val.getDefiningOp())
      return def;
    if (Block *blk = val.getParentBlock())
      return blk->getParentOp();
  }
  return nullptr;
}

static Operation *getTopLevelOp(Operation *op) {
  if (!op)
    return nullptr;
  while (Operation *parent = op->getParentOp())
    op = parent;
  return op;
}

/// Find an enclosing `IsIsolatedFromAbove` operation that is guaranteed to
/// survive the action. When `allowSelf` is false (for non-pass actions that
/// may erase `op` itself), start searching strictly at `op->getParentOp()`.
static Operation *getSurvivingIsolatedAnchor(Operation *op, bool allowSelf) {
  if (!op)
    return nullptr;
  Operation *cur = allowSelf ? op : op->getParentOp();
  if (!cur)
    return op;
  while (cur) {
    if (cur->hasTrait<OpTrait::IsIsolatedFromAbove>())
      return cur;
    if (!cur->getParentOp())
      return cur;
    cur = cur->getParentOp();
  }
  return op;
}

static std::string getEnclosingSymbolName(Operation *op) {
  for (Operation *cur = op; cur; cur = cur->getParentOp()) {
    if (auto symName =
            cur->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
      return ("@" + symName.getValue()).str();
  }
  return "";
}

static void extractSourceLoc(Location loc, std::string &file, unsigned &line,
                             unsigned &col, std::string &name) {
  if (isa<UnknownLoc>(loc))
    return;
  if (auto flc = dyn_cast<FileLineColLoc>(loc)) {
    if (file.empty()) {
      file = flc.getFilename().getValue().str();
      line = flc.getLine();
      col = flc.getColumn();
    }
    return;
  }
  if (auto nameLoc = dyn_cast<NameLoc>(loc)) {
    if (name.empty())
      name = nameLoc.getName().getValue().str();
    extractSourceLoc(nameLoc.getChildLoc(), file, line, col, name);
    return;
  }
  if (auto callSite = dyn_cast<CallSiteLoc>(loc)) {
    extractSourceLoc(callSite.getCallee(), file, line, col, name);
    if (file.empty())
      extractSourceLoc(callSite.getCaller(), file, line, col, name);
    return;
  }
  if (auto fused = dyn_cast<FusedLoc>(loc)) {
    for (Location sub : fused.getLocations()) {
      extractSourceLoc(sub, file, line, col, name);
      if (!file.empty())
        break;
    }
  }
}

static llvm::StringRef granularityToString(IRHistoryGranularity g) {
  switch (g) {
  case IRHistoryGranularity::Pass:
    return "pass";
  case IRHistoryGranularity::Iteration:
    return "iteration";
  case IRHistoryGranularity::Pattern:
    return "pattern";
  }
  return "pattern";
}

//===----------------------------------------------------------------------===//
// Line Diff (Prefix/Suffix Trim + Myers O((N+M)D))
//===----------------------------------------------------------------------===//

std::vector<IRHistoryDiffHunk>
mlir::tracing::computeIRHistoryLineDiff(llvm::ArrayRef<std::string> before,
                                          llvm::ArrayRef<std::string> after) {
  std::vector<IRHistoryDiffHunk> hunks;
  const size_t n = before.size();
  const size_t m = after.size();

  // Trim identical prefix and suffix.
  size_t prefix = 0;
  while (prefix < n && prefix < m && before[prefix] == after[prefix])
    ++prefix;

  size_t suffix = 0;
  while (suffix + prefix < n && suffix + prefix < m &&
         before[n - 1 - suffix] == after[m - 1 - suffix])
    ++suffix;

  const size_t aLen = n - prefix - suffix;
  const size_t bLen = m - prefix - suffix;
  if (aLen == 0 && bLen == 0)
    return hunks;

  if (aLen == 0 || bLen == 0) {
    IRHistoryDiffHunk h;
    h.start = prefix;
    h.delCount = aLen;
    h.insertedLines.assign(after.begin() + prefix,
                           after.begin() + prefix + bLen);
    hunks.push_back(std::move(h));
    return hunks;
  }

  // Run Myers diff on the trimmed middle slice with a bounded edit budget.
  // If the edit distance exceeds `maxD`, fall back to a single replacement
  // hunk (in which case the caller typically promotes the frame to a keyframe).
  const size_t maxD = std::min<size_t>(aLen + bLen, 256);
  const int offset = static_cast<int>(maxD);
  const size_t vSize = 2 * maxD + 1;

  std::vector<int> v(vSize, 0);
  std::vector<std::vector<int>> trace;
  trace.reserve(std::min<size_t>(maxD + 1, 64));

  int finalD = -1;
  for (int d = 0; d <= static_cast<int>(maxD); ++d) {
    trace.push_back(v);
    for (int k = -d; k <= d; k += 2) {
      int x = 0;
      if (k == -d || (k != d && v[k - 1 + offset] < v[k + 1 + offset]))
        x = v[k + 1 + offset];
      else
        x = v[k - 1 + offset] + 1;
      int y = x - k;
      while (x < static_cast<int>(aLen) && y < static_cast<int>(bLen) &&
             before[prefix + x] == after[prefix + y]) {
        ++x;
        ++y;
      }
      v[k + offset] = x;
      if (x >= static_cast<int>(aLen) && y >= static_cast<int>(bLen)) {
        finalD = d;
        break;
      }
    }
    if (finalD >= 0)
      break;
  }

  if (finalD < 0) {
    IRHistoryDiffHunk h;
    h.start = prefix;
    h.delCount = aLen;
    h.insertedLines.assign(after.begin() + prefix,
                           after.begin() + prefix + bLen);
    hunks.push_back(std::move(h));
    return hunks;
  }

  // Backtrack edit script from (aLen, bLen) to (0, 0).
  enum class EditOp : uint8_t { Equal, Delete, Insert };
  struct Step {
    EditOp op;
    size_t aIdx;
    size_t bIdx;
  };
  std::vector<Step> steps;
  steps.reserve(aLen + bLen);

  int x = static_cast<int>(aLen);
  int y = static_cast<int>(bLen);
  for (int d = finalD; d > 0; --d) {
    const std::vector<int> &prevV = trace[d];
    int k = x - y;
    int prevK = 0;
    if (k == -d || (k != d && prevV[k - 1 + offset] < prevV[k + 1 + offset]))
      prevK = k + 1;
    else
      prevK = k - 1;

    int prevX = prevV[prevK + offset];
    int prevY = prevX - prevK;

    while (x > prevX && y > prevY) {
      --x;
      --y;
      steps.push_back({EditOp::Equal, prefix + x, prefix + y});
    }
    if (x == prevX) {
      --y;
      steps.push_back({EditOp::Insert, prefix + x, prefix + y});
    } else {
      --x;
      steps.push_back({EditOp::Delete, prefix + x, prefix + y});
    }
  }
  while (x > 0 && y > 0) {
    --x;
    --y;
    steps.push_back({EditOp::Equal, prefix + x, prefix + y});
  }
  std::reverse(steps.begin(), steps.end());

  // Coalesce contiguous deletes and inserts into compact hunks anchored in
  // `before` coordinates.
  size_t i = 0;
  while (i < steps.size()) {
    if (steps[i].op == EditOp::Equal) {
      ++i;
      continue;
    }
    IRHistoryDiffHunk h;
    h.start = steps[i].aIdx;
    while (i < steps.size() && steps[i].op != EditOp::Equal) {
      if (steps[i].op == EditOp::Delete)
        ++h.delCount;
      else
        h.insertedLines.push_back(after[steps[i].bIdx]);
      ++i;
    }
    hunks.push_back(std::move(h));
  }
  return hunks;
}

void mlir::tracing::applyIRHistoryLineDiff(
    std::vector<std::string> &lines,
    llvm::ArrayRef<IRHistoryDiffHunk> hunks) {
  // Apply hunks in reverse order so earlier indices remain invariant.
  for (auto it = hunks.rbegin(), e = hunks.rend(); it != e; ++it) {
    const IRHistoryDiffHunk &h = *it;
    size_t start = std::min(h.start, lines.size());
    size_t end = std::min(start + h.delCount, lines.size());
    lines.erase(lines.begin() + start, lines.begin() + end);
    lines.insert(lines.begin() + start, h.insertedLines.begin(),
                 h.insertedLines.end());
  }
}

//===----------------------------------------------------------------------===//
// IRHistoryRecorder
//===----------------------------------------------------------------------===//

IRHistoryRecorder::IRHistoryRecorder(llvm::raw_ostream &os,
                                         IRHistoryConfig config)
    : os(os), config(std::move(config)),
      startTime(std::chrono::steady_clock::now()) {}

IRHistoryRecorder::~IRHistoryRecorder() { finalize(/*succeeded=*/true); }

void IRHistoryRecorder::setPlannedPipeline(llvm::StringRef pipeline) {
  std::lock_guard<std::mutex> guard(mutex);
  config.plannedPipeline = pipeline.str();
}

void IRHistoryRecorder::setInputName(llvm::StringRef inputName) {
  std::lock_guard<std::mutex> guard(mutex);
  config.inputName = inputName.str();
}

void IRHistoryRecorder::setToolName(llvm::StringRef toolName) {
  std::lock_guard<std::mutex> guard(mutex);
  config.toolName = toolName.str();
}

void IRHistoryRecorder::resetScopeState() {
  std::lock_guard<std::mutex> guard(mutex);
  lastSnapshotOp = nullptr;
  lastScopeSymbol.clear();
  scopeFingerprints.clear();
  lastLocationMap.clear();
  persistentNames.clear();
}

bool IRHistoryRecorder::shouldCaptureKind(llvm::StringRef kind) const {
  if (kind == "adaptor")
    return false;
  if (kind == "pass")
    return true;
  if (kind == "iteration" || kind == "conversion")
    return config.granularity != IRHistoryGranularity::Pass;
  // pattern, fold, dce, custom
  return config.granularity == IRHistoryGranularity::Pattern;
}

Operation *
IRHistoryRecorder::chooseSnapshotOpLocked(const ActiveFrame &frame,
                                            std::string &outScopeSymbol) {
  outScopeSymbol.clear();
  Operation *rootOp = frame.rootOp;
  if (!rootOp)
    return nullptr;

  if (!rootOp->getContext()->isMultithreadingEnabled())
    return rootOp;

  // When multi-threading is enabled, module-level passes (passAnchorOp ==
  // rootOp) execute sequentially on the full module, while nested passes run
  // concurrently on distinct isolated ops. Prefer the enclosing pass's anchor
  // op (which PassManager guarantees survives the pass), falling back to a
  // strictly-enclosing isolated ancestor for standalone non-pass actions.
  Operation *concurrentAnchor = nullptr;
  if (frame.passAnchorOp) {
    if (frame.passAnchorOp == rootOp)
      return rootOp;
    concurrentAnchor = frame.passAnchorOp;
  } else if (frame.isolatedAnchor && frame.isolatedAnchor != rootOp) {
    concurrentAnchor = frame.isolatedAnchor;
  }

  if (!concurrentAnchor)
    return rootOp;

  outScopeSymbol = getEnclosingSymbolName(concurrentAnchor);
  if (!warnedMultithreading) {
    warnedMultithreading = true;
    llvm::errs() << "mlir-ir-history: multi-threading is enabled; scoping "
                    "concurrent pass snapshots to isolated operations. Pass "
                    "--mlir-disable-threading for full-module IR history.\n";
  }
  return concurrentAnchor;
}

void IRHistoryRecorder::ensureHeaderWrittenLocked() {
  if (headerWritten)
    return;
  headerWritten = true;

  auto epochMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::system_clock::now().time_since_epoch())
                     .count();
  std::string buf;
  llvm::raw_string_ostream lineOS(buf);
  llvm::json::OStream j(lineOS);
  j.object([&] {
    j.attribute("type", "header");
    j.attribute("version", 1);
    j.attribute("tool", config.toolName);
    j.attribute("input", config.inputName);
    j.attribute("pipeline", config.plannedPipeline);
    j.attribute("granularity", granularityToString(config.granularity));
    j.attribute("keyframe_interval",
                static_cast<int64_t>(config.keyframeInterval));
    j.attribute("start_epoch_ms", static_cast<int64_t>(epochMs));
  });
  os << buf << '\n';
}

bool IRHistoryRecorder::captureSnapshotLocked(
    Operation *snapshotOp, std::string &outText,
    std::vector<std::string> &outLines,
    AsmState::LocationMap &outLocMap) {
  if (!snapshotOp)
    return false;
  OpPrintingFlags flags;
  if (config.elideElementsIfLarger)
    flags.elideLargeElementsAttrs(*config.elideElementsIfLarger);
  if (snapshotOp->getParentOp())
    flags.useLocalScope();

  outLocMap.clear();
  AsmState asmState(snapshotOp, flags, &outLocMap, /*map=*/nullptr,
                    config.stableSSANames ? &persistentNames : nullptr);
  outText.clear();
  llvm::raw_string_ostream textOS(outText);
  snapshotOp->print(textOS, asmState);
  textOS.flush();
  outLines = splitLines(outText);
  return true;
}

void IRHistoryRecorder::ensureInitialSnapshotLocked(
    Operation *snapshotOp, llvm::StringRef scopeSymbol) {
  if (initialWritten || !snapshotOp)
    return;
  ensureHeaderWrittenLocked();
  initialWritten = true;

  std::string text;
  std::vector<std::string> lines;
  AsmState::LocationMap locMap;
  if (!captureSnapshotLocked(snapshotOp, text, lines, locMap))
    return;

  lastSnapshotOp = snapshotOp;
  lastScopeSymbol = scopeSymbol.str();
  scopeFingerprints.insert_or_assign(snapshotOp,
                                     OperationFingerPrint(snapshotOp));
  lastLines = std::move(lines);
  lastOpCount = locMap.size();
  lastLocationMap = std::move(locMap);
  ++keyframes;
  framesSinceKeyframe = 0;

  uint64_t eventId = nextEventId++;
  std::string buf;
  llvm::raw_string_ostream lineOS(buf);
  llvm::json::OStream j(lineOS);
  j.object([&] {
    j.attribute("type", "initial");
    j.attribute("event_id", static_cast<int64_t>(eventId));
    j.attribute("ts_us", static_cast<int64_t>(0));
    j.attribute("root_op", snapshotOp->getName().getStringRef());
    j.attribute("scope", lastScopeSymbol);
    j.attribute("num_lines", static_cast<int64_t>(lastLines.size()));
    j.attribute("num_ops", static_cast<int64_t>(lastOpCount));
    j.attribute("ir", text);
  });
  os << buf << '\n';
}

static void emitSourceLocAttr(llvm::json::OStream &j, llvm::StringRef file,
                              unsigned line, unsigned col,
                              llvm::StringRef name) {
  if (file.empty() && name.empty())
    return;
  j.attributeObject("loc", [&] {
    if (!file.empty()) {
      j.attribute("file", file);
      j.attribute("line", static_cast<int64_t>(line));
      j.attribute("col", static_cast<int64_t>(col));
    }
    if (!name.empty())
      j.attribute("name", name);
  });
}

void IRHistoryRecorder::emitPassBeginLocked(const ActiveFrame &frame,
                                              uint64_t tid, int64_t tsUs) {
  ensureHeaderWrittenLocked();
  uint64_t eventId = nextEventId++;

  std::string buf;
  llvm::raw_string_ostream lineOS(buf);
  llvm::json::OStream j(lineOS);
  j.object([&] {
    j.attribute("type", "pass_begin");
    j.attribute("event_id", static_cast<int64_t>(eventId));
    j.attribute("action_id", static_cast<int64_t>(frame.actionId));
    j.attribute("parent_id", static_cast<int64_t>(frame.parentId));
    j.attribute("tag_index", static_cast<int64_t>(frame.tagIndex));
    j.attribute("depth", static_cast<int64_t>(frame.depth));
    j.attribute("tid", static_cast<int64_t>(tid));
    j.attribute("ts_us", tsUs);
    j.attribute("tag", frame.tag);
    j.attribute("kind", frame.kind);
    j.attribute("name", frame.displayName);
    j.attribute("detail", frame.detail);
    j.attribute("symbol", frame.symbol);
    j.attribute("op_name", frame.opName);
    emitSourceLocAttr(j, frame.sourceLoc.file, frame.sourceLoc.line,
                      frame.sourceLoc.col, frame.sourceLoc.name);
    if (!frame.anchorPath.empty()) {
      j.attributeArray("anchor_path", [&] {
        for (const AnchorPathEntry &entry : frame.anchorPath) {
          j.object([&] {
            j.attribute("op", entry.opName);
            if (!entry.symbol.empty())
              j.attribute("symbol", entry.symbol);
          });
        }
      });
    }
    j.attribute("focus_line", static_cast<int64_t>(frame.beforeLine));
  });
  os << buf << '\n';
}

void IRHistoryRecorder::beforeExecute(const ActionActiveStack *actionStack,
                                        Breakpoint *breakpoint,
                                        bool willExecute) {
  if (!actionStack)
    return;

  const Action &act = actionStack->getAction();
  llvm::StringRef tag = act.getTag();
  llvm::StringRef kind = act.getKind();
  bool isAdaptor = (kind == "adaptor");
  bool isPass = (kind == "pass");
  bool capture = shouldCaptureKind(kind);

  uint64_t tid = llvm::get_threadid();

  std::lock_guard<std::mutex> guard(mutex);
  if (finalized)
    return;

  // Increment per-tag dispatch counter unconditionally for every dispatched
  // action so `tag_index` matches DebugCounter's 0-based skip numbering
  // regardless of granularity or capture filtering.
  uint64_t tagIndex = tagDispatchCounts[tag]++;
  if (!willExecute)
    return;

  auto &threadStack = activeStacks[tid];

  // Fast path for uncaptured fine-grained actions (e.g. patterns/folds under
  // `--ir-history-granularity=pass` or `iteration`): avoid formatting
  // strings, walking symbols, or probing location maps.
  if (!capture && !isPass && !isAdaptor) {
    ActiveFrame light;
    light.shouldCapture = false;
    light.tagIndex = tagIndex;
    light.passAnchorOp =
        threadStack.empty() ? nullptr : threadStack.back().passAnchorOp;
    threadStack.push_back(std::move(light));
    return;
  }

  Operation *targetOp = nullptr;
  for (const IRUnit &unit : act.getContextIRUnits()) {
    targetOp = extractOperation(unit);
    if (targetOp)
      break;
  }

  Operation *rootOp = getTopLevelOp(targetOp);
  Operation *isolatedAnchor =
      getSurvivingIsolatedAnchor(targetOp, /*allowSelf=*/isPass || isAdaptor);
  Operation *parentPassAnchor =
      threadStack.empty() ? nullptr : threadStack.back().passAnchorOp;

  auto now = std::chrono::steady_clock::now();
  int64_t tsUs =
      std::chrono::duration_cast<std::chrono::microseconds>(now - startTime)
          .count();

  ActiveFrame frame;
  frame.actionId = nextActionId++;
  frame.parentId = threadStack.empty() ? 0 : threadStack.back().actionId;
  frame.tagIndex = tagIndex;
  frame.depth = actionStack->getDepth();
  frame.startTime = now;
  frame.rootOp = rootOp;
  frame.passAnchorOp = isPass ? targetOp : parentPassAnchor;
  frame.isolatedAnchor = isolatedAnchor;
  frame.tag = tag.str();
  frame.kind = kind.str();
  frame.displayName = act.getDisplayName().str();
  {
    llvm::raw_string_ostream detailOS(frame.detail);
    act.printDetail(detailOS);
  }
  frame.isPass = isPass;
  frame.isAdaptor = isAdaptor;
  frame.shouldCapture = capture;

  // DialectConversion defers op erasures until transaction commit, leaving the
  // IR temporarily unverified mid-conversion (which forces AsmPrinter into
  // generic op form). Defer snapshots for child actions inside an active
  // conversion and summarize them cleanly when the conversion commits.
  for (const ActiveFrame &ancestor : threadStack) {
    if (ancestor.kind == "conversion") {
      frame.deferredInsideConversion = true;
      break;
    }
  }

  if (targetOp) {
    frame.opName = targetOp->getName().getStringRef().str();
    frame.symbol = getEnclosingSymbolName(targetOp);
    extractSourceLoc(targetOp->getLoc(), frame.sourceLoc.file,
                     frame.sourceLoc.line, frame.sourceLoc.col,
                     frame.sourceLoc.name);
    if (isPass) {
      for (Operation *cur = targetOp; cur; cur = cur->getParentOp()) {
        AnchorPathEntry entry;
        entry.opName = cur->getName().getStringRef().str();
        if (auto symName = cur->getAttrOfType<StringAttr>(
                SymbolTable::getSymbolAttrName()))
          entry.symbol = ("@" + symName.getValue()).str();
        frame.anchorPath.push_back(std::move(entry));
      }
      std::reverse(frame.anchorPath.begin(), frame.anchorPath.end());
    }
  }

  for (const ActiveFrame &ancestor : threadStack) {
    if (!ancestor.isAdaptor && !ancestor.displayName.empty())
      frame.stackNames.push_back(ancestor.displayName);
  }
  if (!isAdaptor)
    frame.stackNames.push_back(frame.displayName);

  std::string scopeSymbol;
  Operation *snapshotOp = chooseSnapshotOpLocked(frame, scopeSymbol);

  if (snapshotOp && !initialWritten)
    ensureInitialSnapshotLocked(snapshotOp, scopeSymbol);

  // Seed per-scope baseline fingerprint when entering a new concurrent pass
  // scope so subsequent no-op attempts on that scope do not trigger spurious
  // keyframes.
  if (snapshotOp && isPass && !scopeFingerprints.contains(snapshotOp))
    scopeFingerprints.insert_or_assign(snapshotOp,
                                       OperationFingerPrint(snapshotOp));

  // Captured coarse actions (pass/iteration/conversion) outside active
  // DialectConversion check whether uninstrumented helper code (such as
  // OperationFolder constant CSE between iterations) modified the IR since the
  // last snapshot, attributing that delta to the enclosing pass rather than an
  // unrelated subsequent child action.
  if (frame.shouldCapture && !frame.deferredInsideConversion && snapshotOp &&
      initialWritten && (isPass || kind == "iteration" || kind == "conversion") &&
      snapshotOp == lastSnapshotOp && scopeSymbol == lastScopeSymbol) {
    auto fpIt = scopeFingerprints.find(snapshotOp);
    if (fpIt != scopeFingerprints.end()) {
      OperationFingerPrint curFP(snapshotOp);
      if (curFP != fpIt->second) {
        std::string midText;
        std::vector<std::string> midLines;
        AsmState::LocationMap midLocMap;
        if (captureSnapshotLocked(snapshotOp, midText, midLines, midLocMap)) {
          auto midHunks = computeIRHistoryLineDiff(lastLines, midLines);
          scopeFingerprints.insert_or_assign(snapshotOp, curFP);
          lastLocationMap = std::move(midLocMap);
          if (!midHunks.empty()) {
            size_t cStart = midHunks.front().start + 1;
            size_t cEnd = std::min<size_t>(
                cStart +
                    std::max<size_t>(1, midHunks.front().insertedLines.size()),
                std::max<size_t>(1, midLines.size()));
            int64_t lineDelta = static_cast<int64_t>(midLines.size()) -
                                static_cast<int64_t>(lastLines.size());
            int64_t opDelta = static_cast<int64_t>(lastLocationMap.size()) -
                              static_cast<int64_t>(lastOpCount);
            std::string ownerName =
                frame.stackNames.size() >= 2
                    ? frame.stackNames[frame.stackNames.size() - 2]
                    : frame.displayName;

            size_t hunkChars = 0;
            for (const IRHistoryDiffHunk &h : midHunks)
              for (const std::string &l : h.insertedLines)
                hunkChars += l.size() + 4;
            bool emitKeyframe =
                config.keyframeInterval == 0 ||
                (framesSinceKeyframe + 1 >= config.keyframeInterval) ||
                (hunkChars > midText.size() * 3 / 4);

            uint64_t midEventId = nextEventId++;
            ++mutatingFrames;
            if (emitKeyframe) {
              ++keyframes;
              framesSinceKeyframe = 0;
            } else {
              ++framesSinceKeyframe;
            }

            std::string buf;
            llvm::raw_string_ostream lineOS(buf);
            llvm::json::OStream j(lineOS);
            j.object([&] {
              j.attribute("type", "frame");
              j.attribute("event_id", static_cast<int64_t>(midEventId));
              j.attribute("action_id", static_cast<int64_t>(frame.parentId));
              j.attribute("parent_id", static_cast<int64_t>(frame.parentId));
              j.attribute("depth", static_cast<int64_t>(frame.depth));
              j.attribute("tid", static_cast<int64_t>(tid));
              j.attribute("ts_us", tsUs);
              j.attribute("duration_us", static_cast<int64_t>(0));
              j.attribute("tag", "ir-update");
              j.attribute("kind", "iteration");
              j.attribute("name", ownerName);
              j.attribute("detail", "constant CSE / worklist setup");
              j.attributeArray("stack", [&] {
                for (const std::string &s : frame.stackNames)
                  j.value(s);
              });
              j.attribute("symbol", frame.symbol);
              j.attribute("op_name", frame.opName);
              emitSourceLocAttr(j, frame.sourceLoc.file, frame.sourceLoc.line,
                                frame.sourceLoc.col, frame.sourceLoc.name);
              j.attribute("scope", scopeSymbol);
              j.attribute("mutated", true);
              j.attribute("skipped_attempts", static_cast<int64_t>(0));
              j.attributeObject("focus", [&] {
                j.attribute("before_line", static_cast<int64_t>(cStart));
                j.attribute("after_line", static_cast<int64_t>(cStart));
                j.attribute("changed_start", static_cast<int64_t>(cStart));
                j.attribute("changed_end", static_cast<int64_t>(cEnd));
              });
              j.attributeObject("stats", [&] {
                j.attribute("num_lines", static_cast<int64_t>(midLines.size()));
                j.attribute("line_delta", lineDelta);
                j.attribute("num_ops",
                            static_cast<int64_t>(lastLocationMap.size()));
                j.attribute("op_delta", opDelta);
              });
              if (emitKeyframe) {
                j.attribute("encoding", "keyframe");
                j.attribute("ir", midText);
              } else {
                j.attribute("encoding", "delta");
              }
              j.attributeArray("hunks", [&] {
                for (const IRHistoryDiffHunk &h : midHunks) {
                  j.object([&] {
                    j.attribute("start", static_cast<int64_t>(h.start));
                    j.attribute("del", static_cast<int64_t>(h.delCount));
                    j.attributeArray("ins", [&] {
                      for (const std::string &line : h.insertedLines)
                        j.value(line);
                    });
                  });
                }
              });
            });
            os << buf << '\n';
            lastLines = std::move(midLines);
            lastOpCount = lastLocationMap.size();
          }
        }
      }
    }
  }

  // Look up the target op's exact 1-based line in the last printed snapshot.
  if (targetOp) {
    auto locIt = lastLocationMap.find(targetOp);
    if (locIt != lastLocationMap.end()) {
      frame.beforeLine = locIt->second.first;
    } else if (isolatedAnchor) {
      auto anchorIt = lastLocationMap.find(isolatedAnchor);
      if (anchorIt != lastLocationMap.end())
        frame.beforeLine = anchorIt->second.first;
    }
  }

  if (isPass)
    emitPassBeginLocked(frame, tid, tsUs);

  threadStack.push_back(std::move(frame));
}

void IRHistoryRecorder::afterExecute(const ActionActiveStack *actionStack) {
  if (!actionStack)
    return;

  uint64_t tid = llvm::get_threadid();
  auto now = std::chrono::steady_clock::now();
  int64_t tsUs =
      std::chrono::duration_cast<std::chrono::microseconds>(now - startTime)
          .count();

  std::lock_guard<std::mutex> guard(mutex);
  if (finalized)
    return;

  auto stackIt = activeStacks.find(tid);
  if (stackIt == activeStacks.end() || stackIt->second.empty())
    return;

  ActiveFrame frame = std::move(stackIt->second.back());
  stackIt->second.pop_back();

  auto creditParentAttempt = [&](uint64_t count) {
    if (!stackIt->second.empty())
      stackIt->second.back().skippedAttempts += count;
  };

  if (!frame.shouldCapture) {
    creditParentAttempt(frame.skippedAttempts + (frame.isAdaptor ? 0 : 1));
    return;
  }

  if (frame.deferredInsideConversion) {
    // Credit pattern metadata to the enclosing conversion frame so its
    // committed snapshot reports what patterns ran.
    for (auto it = stackIt->second.rbegin(), e = stackIt->second.rend();
         it != e; ++it) {
      if (it->kind == "conversion") {
        ++it->childPatternCount;
        if (it->firstChildPattern.empty() && !frame.displayName.empty())
          it->firstChildPattern = frame.displayName;
        break;
      }
    }
    creditParentAttempt(frame.skippedAttempts + 1);
    return;
  }

  if (frame.kind == "conversion" && frame.childPatternCount > 0 &&
      frame.detail.empty()) {
    llvm::raw_string_ostream detOS(frame.detail);
    detOS << frame.childPatternCount << " pattern attempts";
    if (!frame.firstChildPattern.empty())
      detOS << " (" << frame.firstChildPattern << ")";
  }

  ++totalAttempts;

  std::string scopeSymbol;
  Operation *snapshotOp = chooseSnapshotOpLocked(frame, scopeSymbol);

  int64_t durationUs = std::chrono::duration_cast<std::chrono::microseconds>(
                           now - frame.startTime)
                           .count();

  bool scopeChanged =
      (snapshotOp != lastSnapshotOp || scopeSymbol != lastScopeSymbol);
  bool mutated = false;
  std::string afterText;
  std::vector<std::string> afterLines;
  AsmState::LocationMap afterLocMap;
  std::vector<IRHistoryDiffHunk> hunks;

  if (snapshotOp) {
    OperationFingerPrint afterFP(snapshotOp);
    auto fpIt = scopeFingerprints.find(snapshotOp);
    bool fpChanged =
        (fpIt == scopeFingerprints.end() || fpIt->second != afterFP);
    if (fpChanged) {
      if (captureSnapshotLocked(snapshotOp, afterText, afterLines,
                                afterLocMap)) {
        scopeFingerprints.insert_or_assign(snapshotOp, afterFP);
        if (scopeChanged) {
          mutated = true;
        } else {
          hunks = computeIRHistoryLineDiff(lastLines, afterLines);
          mutated = !hunks.empty();
        }
        if (!mutated && !scopeChanged) {
          // Refresh cached locations even when only unprinted metadata changed.
          lastLocationMap = std::move(afterLocMap);
        }
      }
    }
  }

  // Clear child scope fingerprints when a top-level module pass completes to
  // guard against pointer ABA reuse if the module pass erased child functions.
  if (frame.isPass && frame.passAnchorOp == frame.rootOp && frame.rootOp) {
    auto rootFP = scopeFingerprints.find(frame.rootOp);
    std::optional<OperationFingerPrint> savedRootFP;
    if (rootFP != scopeFingerprints.end())
      savedRootFP = rootFP->second;
    scopeFingerprints.clear();
    if (savedRootFP)
      scopeFingerprints.insert_or_assign(frame.rootOp, *savedRootFP);
  }

  if (!mutated) {
    // Fold unmutated pattern/fold attempts into parent counter.
    if (!frame.isPass) {
      creditParentAttempt(frame.skippedAttempts + 1);
      return;
    }
    if (!config.includeUnchangedPasses)
      return;

    ensureHeaderWrittenLocked();
    uint64_t eventId = nextEventId++;
    std::string buf;
    llvm::raw_string_ostream lineOS(buf);
    llvm::json::OStream j(lineOS);
    j.object([&] {
      j.attribute("type", "frame");
      j.attribute("event_id", static_cast<int64_t>(eventId));
      j.attribute("action_id", static_cast<int64_t>(frame.actionId));
      j.attribute("parent_id", static_cast<int64_t>(frame.parentId));
      j.attribute("tag_index", static_cast<int64_t>(frame.tagIndex));
      j.attribute("depth", static_cast<int64_t>(frame.depth));
      j.attribute("tid", static_cast<int64_t>(tid));
      j.attribute("ts_us", tsUs);
      j.attribute("duration_us", durationUs);
      j.attribute("tag", frame.tag);
      j.attribute("kind", frame.kind);
      j.attribute("name", frame.displayName);
      j.attribute("detail", frame.detail);
      j.attributeArray("stack", [&] {
        for (const std::string &s : frame.stackNames)
          j.value(s);
      });
      j.attribute("symbol", frame.symbol);
      j.attribute("op_name", frame.opName);
      emitSourceLocAttr(j, frame.sourceLoc.file, frame.sourceLoc.line,
                        frame.sourceLoc.col, frame.sourceLoc.name);
      j.attribute("mutated", false);
      j.attribute("skipped_attempts",
                  static_cast<int64_t>(frame.skippedAttempts));
      j.attributeObject("stats", [&] {
        j.attribute("num_lines", static_cast<int64_t>(lastLines.size()));
        j.attribute("line_delta", static_cast<int64_t>(0));
        j.attribute("num_ops", static_cast<int64_t>(lastOpCount));
        j.attribute("op_delta", static_cast<int64_t>(0));
      });
      j.attribute("encoding", "none");
    });
    os << buf << '\n';
    os.flush();
    return;
  }

  // Compute focus range (1-based line numbers) from hunks and AsmState.
  size_t changedStart = 1;
  size_t changedEnd = std::max<size_t>(1, afterLines.size());
  if (!hunks.empty()) {
    changedStart = hunks.front().start + 1;
    // Track cumulative line shift to compute exact end line in `afterLines`.
    int64_t shift = 0;
    size_t lastEnd = changedStart;
    for (const IRHistoryDiffHunk &h : hunks) {
      int64_t afterStart = static_cast<int64_t>(h.start) + shift;
      size_t span = std::max<size_t>(1, h.insertedLines.size());
      lastEnd = static_cast<size_t>(std::max<int64_t>(0, afterStart)) + span;
      shift += static_cast<int64_t>(h.insertedLines.size()) -
               static_cast<int64_t>(h.delCount);
    }
    changedEnd = std::min(lastEnd, std::max<size_t>(1, afterLines.size()));
  } else if (frame.beforeLine > 0) {
    changedStart = std::min<size_t>(frame.beforeLine,
                                    std::max<size_t>(1, afterLines.size()));
    changedEnd = changedStart;
  }

  unsigned afterLine = static_cast<unsigned>(changedStart);
  if (frame.isolatedAnchor) {
    auto it = afterLocMap.find(frame.isolatedAnchor);
    if (it != afterLocMap.end() && hunks.empty())
      afterLine = it->second.first;
  }

  int64_t lineDelta = scopeChanged
                          ? 0
                          : static_cast<int64_t>(afterLines.size()) -
                                static_cast<int64_t>(lastLines.size());
  int64_t opDelta = scopeChanged
                        ? 0
                        : static_cast<int64_t>(afterLocMap.size()) -
                              static_cast<int64_t>(lastOpCount);

  // Decide keyframe vs delta encoding.
  size_t hunkChars = 0;
  for (const IRHistoryDiffHunk &h : hunks)
    for (const std::string &l : h.insertedLines)
      hunkChars += l.size() + 4;
  bool emitKeyframe =
      scopeChanged || config.keyframeInterval == 0 ||
      (framesSinceKeyframe + 1 >= config.keyframeInterval) || hunks.empty() ||
      (hunkChars > afterText.size() * 3 / 4);

  ensureHeaderWrittenLocked();
  uint64_t eventId = nextEventId++;
  ++mutatingFrames;
  if (emitKeyframe) {
    ++keyframes;
    framesSinceKeyframe = 0;
  } else {
    ++framesSinceKeyframe;
  }

  std::string buf;
  llvm::raw_string_ostream lineOS(buf);
  llvm::json::OStream j(lineOS);
  j.object([&] {
    j.attribute("type", "frame");
    j.attribute("event_id", static_cast<int64_t>(eventId));
    j.attribute("action_id", static_cast<int64_t>(frame.actionId));
    j.attribute("parent_id", static_cast<int64_t>(frame.parentId));
    j.attribute("tag_index", static_cast<int64_t>(frame.tagIndex));
    j.attribute("depth", static_cast<int64_t>(frame.depth));
    j.attribute("tid", static_cast<int64_t>(tid));
    j.attribute("ts_us", tsUs);
    j.attribute("duration_us", durationUs);
    j.attribute("tag", frame.tag);
    j.attribute("kind", frame.kind);
    j.attribute("name", frame.displayName);
    j.attribute("detail", frame.detail);
    j.attributeArray("stack", [&] {
      for (const std::string &s : frame.stackNames)
        j.value(s);
    });
    j.attribute("symbol", frame.symbol);
    j.attribute("op_name", frame.opName);
    emitSourceLocAttr(j, frame.sourceLoc.file, frame.sourceLoc.line,
                      frame.sourceLoc.col, frame.sourceLoc.name);
    j.attribute("scope", scopeSymbol);
    j.attribute("mutated", true);
    j.attribute("skipped_attempts",
                static_cast<int64_t>(frame.skippedAttempts));
    j.attributeObject("focus", [&] {
      j.attribute("before_line", static_cast<int64_t>(frame.beforeLine));
      j.attribute("after_line", static_cast<int64_t>(afterLine));
      j.attribute("changed_start", static_cast<int64_t>(changedStart));
      j.attribute("changed_end", static_cast<int64_t>(changedEnd));
    });
    j.attributeObject("stats", [&] {
      j.attribute("num_lines", static_cast<int64_t>(afterLines.size()));
      j.attribute("line_delta", lineDelta);
      j.attribute("num_ops", static_cast<int64_t>(afterLocMap.size()));
      j.attribute("op_delta", opDelta);
    });
    if (emitKeyframe) {
      j.attribute("encoding", "keyframe");
      j.attribute("ir", afterText);
      // Also attach compact hunk coordinates when available so consumers can
      // animate exact diff lines even across a keyframe boundary.
      if (!hunks.empty()) {
        j.attributeArray("hunks", [&] {
          for (const IRHistoryDiffHunk &h : hunks) {
            j.object([&] {
              j.attribute("start", static_cast<int64_t>(h.start));
              j.attribute("del", static_cast<int64_t>(h.delCount));
              j.attributeArray("ins", [&] {
                for (const std::string &line : h.insertedLines)
                  j.value(line);
              });
            });
          }
        });
      }
    } else {
      j.attribute("encoding", "delta");
      j.attributeArray("hunks", [&] {
        for (const IRHistoryDiffHunk &h : hunks) {
          j.object([&] {
            j.attribute("start", static_cast<int64_t>(h.start));
            j.attribute("del", static_cast<int64_t>(h.delCount));
            j.attributeArray("ins", [&] {
              for (const std::string &line : h.insertedLines)
                j.value(line);
            });
          });
        }
      });
    }
  });
  os << buf << '\n';
  if (frame.isPass)
    os.flush();

  lastSnapshotOp = snapshotOp;
  lastScopeSymbol = std::move(scopeSymbol);
  lastLines = std::move(afterLines);
  lastOpCount = afterLocMap.size();
  lastLocationMap = std::move(afterLocMap);
}

void IRHistoryRecorder::finalize(bool succeeded) {
  std::lock_guard<std::mutex> guard(mutex);
  if (finalized)
    return;
  finalized = true;

  ensureHeaderWrittenLocked();
  auto now = std::chrono::steady_clock::now();
  int64_t durationUs =
      std::chrono::duration_cast<std::chrono::microseconds>(now - startTime)
          .count();

  std::string buf;
  llvm::raw_string_ostream lineOS(buf);
  llvm::json::OStream j(lineOS);
  j.object([&] {
    j.attribute("type", "footer");
    j.attribute("succeeded", succeeded);
    j.attribute("total_events", static_cast<int64_t>(nextEventId));
    j.attribute("mutating_frames", static_cast<int64_t>(mutatingFrames));
    j.attribute("keyframes", static_cast<int64_t>(keyframes));
    j.attribute("total_attempts", static_cast<int64_t>(totalAttempts));
    j.attribute("duration_us", durationUs);
  });
  os << buf << '\n';
  os.flush();
}
