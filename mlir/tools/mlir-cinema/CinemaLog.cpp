//===- CinemaLog.cpp - Event Log Loader & Frame Reconstructor -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CinemaLog.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include <algorithm>

using namespace mlir::cinema;

std::string SourceLoc::formatShort() const {
  if (empty())
    return "";
  std::string out;
  if (!file.empty()) {
    llvm::StringRef base = llvm::sys::path::filename(file);
    out = llvm::formatv("{0}:{1}:{2}", base.empty() ? llvm::StringRef(file) : base,
                        line, col)
              .str();
    if (!name.empty())
      out += " (" + name + ")";
  } else {
    out = name;
  }
  return out;
}

static std::string sanitizeTextLine(llvm::StringRef raw) {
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

static std::vector<std::string> splitTextLines(llvm::StringRef text) {
  std::vector<std::string> lines;
  if (text.empty())
    return lines;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t nl = text.find('\n', pos);
    if (nl == llvm::StringRef::npos) {
      lines.emplace_back(sanitizeTextLine(text.substr(pos)));
      break;
    }
    lines.emplace_back(sanitizeTextLine(text.substr(pos, nl - pos)));
    pos = nl + 1;
  }
  return lines;
}

static void applyHunks(std::vector<std::string> &lines,
                       llvm::ArrayRef<DiffHunk> hunks) {
  for (auto it = hunks.rbegin(), e = hunks.rend(); it != e; ++it) {
    const DiffHunk &h = *it;
    size_t start = std::min(h.start, lines.size());
    size_t end = std::min(start + h.delCount, lines.size());
    lines.erase(lines.begin() + start, lines.begin() + end);
    lines.insert(lines.begin() + start, h.insertedLines.begin(),
                 h.insertedLines.end());
  }
}

std::string mlir::cinema::prettifyActionName(llvm::StringRef raw) {
  std::string s = raw.str();
  auto eraseAll = [&](llvm::StringRef needle) {
    size_t pos = 0;
    while ((pos = s.find(needle.data(), pos, needle.size())) !=
           std::string::npos) {
      s.erase(pos, needle.size());
    }
  };
  eraseAll("(anonymous namespace)::");
  eraseAll("mlir::detail::");
  eraseAll("mlir::");

  // Trim noisy template parameter lists on long C++ pattern names while
  // keeping short readable ones.
  size_t lt = s.find('<');
  if (lt != std::string::npos && s.size() > 36) {
    size_t gt = s.rfind('>');
    if (gt != std::string::npos && gt > lt)
      s.erase(lt, gt - lt + 1);
  }
  return s;
}

std::vector<DiffHunk>
mlir::cinema::computeLineDiff(llvm::ArrayRef<std::string> before,
                              llvm::ArrayRef<std::string> after) {
  std::vector<DiffHunk> hunks;
  const size_t n = before.size();
  const size_t m = after.size();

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
    DiffHunk h;
    h.start = prefix;
    h.delCount = aLen;
    h.insertedLines.assign(after.begin() + prefix,
                           after.begin() + prefix + bLen);
    hunks.push_back(std::move(h));
    return hunks;
  }

  const size_t maxD = std::min<size_t>(aLen + bLen, 256);
  const int offset = static_cast<int>(maxD);
  std::vector<int> v(2 * maxD + 1, 0);
  std::vector<std::vector<int>> trace;

  int finalD = -1;
  for (int d = 0; d <= static_cast<int>(maxD); ++d) {
    trace.push_back(v);
    for (int k = -d; k <= d; k += 2) {
      int x = (k == -d || (k != d && v[k - 1 + offset] < v[k + 1 + offset]))
                  ? v[k + 1 + offset]
                  : v[k - 1 + offset] + 1;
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
    DiffHunk h;
    h.start = prefix;
    h.delCount = aLen;
    h.insertedLines.assign(after.begin() + prefix,
                           after.begin() + prefix + bLen);
    hunks.push_back(std::move(h));
    return hunks;
  }

  enum class EditOp : uint8_t { Equal, Delete, Insert };
  struct Step {
    EditOp op;
    size_t aIdx;
    size_t bIdx;
  };
  std::vector<Step> steps;
  int x = static_cast<int>(aLen);
  int y = static_cast<int>(bLen);
  for (int d = finalD; d > 0; --d) {
    const auto &prevV = trace[d];
    int k = x - y;
    int prevK =
        (k == -d || (k != d && prevV[k - 1 + offset] < prevV[k + 1 + offset]))
            ? k + 1
            : k - 1;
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

  size_t i = 0;
  while (i < steps.size()) {
    if (steps[i].op == EditOp::Equal) {
      ++i;
      continue;
    }
    DiffHunk h;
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

/// Extract leaf pass names from a textual pipeline string such as:
///   builtin.module(func.func(canonicalize{...},convert-linalg-to-loops,cse))
static std::vector<std::string> parsePlannedPasses(llvm::StringRef pipeline) {
  std::vector<std::string> passes;
  size_t i = 0;
  const size_t n = pipeline.size();

  auto skipSpaces = [&] {
    while (i < n && (pipeline[i] == ' ' || pipeline[i] == '\t' ||
                     pipeline[i] == '\n' || pipeline[i] == '\r'))
      ++i;
  };

  while (i < n) {
    skipSpaces();
    if (i >= n)
      break;
    if (pipeline[i] == ',' || pipeline[i] == ')') {
      ++i;
      continue;
    }
    size_t start = i;
    while (i < n && pipeline[i] != '(' && pipeline[i] != ')' &&
           pipeline[i] != ',' && pipeline[i] != '{')
      ++i;
    llvm::StringRef token = pipeline.substr(start, i - start).trim();
    if (i < n && pipeline[i] == '(') {
      // Nesting anchor (e.g. builtin.module or func.func) — descend.
      ++i;
      continue;
    }
    // Skip pass options `{...}` (handling nested braces).
    if (i < n && pipeline[i] == '{') {
      int depth = 0;
      do {
        if (pipeline[i] == '{')
          ++depth;
        else if (pipeline[i] == '}')
          --depth;
        ++i;
      } while (i < n && depth > 0);
    }
    if (!token.empty())
      passes.push_back(token.str());
  }
  return passes;
}

static std::string getStr(const llvm::json::Object &obj, llvm::StringRef key) {
  if (auto v = obj.getString(key))
    return v->str();
  return "";
}

static int64_t getInt(const llvm::json::Object &obj, llvm::StringRef key,
                      int64_t def = 0) {
  if (auto v = obj.getInteger(key))
    return *v;
  return def;
}

static bool getBool(const llvm::json::Object &obj, llvm::StringRef key,
                    bool def = false) {
  if (auto v = obj.getBoolean(key))
    return *v;
  return def;
}

static SourceLoc parseSourceLoc(const llvm::json::Object &obj) {
  SourceLoc loc;
  if (const auto *lo = obj.getObject("loc")) {
    loc.file = getStr(*lo, "file");
    loc.line = getInt(*lo, "line", 0);
    loc.col = getInt(*lo, "col", 0);
    loc.name = getStr(*lo, "name");
  }
  return loc;
}

llvm::Expected<CinemaLog> CinemaLog::loadFromFile(llvm::StringRef path) {
  auto bufOrErr = llvm::MemoryBuffer::getFileOrSTDIN(path);
  if (!bufOrErr)
    return llvm::createStringError(bufOrErr.getError(),
                                   "failed to open cinema log '%s'",
                                   path.str().c_str());

  CinemaLog log;
  llvm::StringRef content = (*bufOrErr)->getBuffer();
  size_t pos = 0;
  size_t lineNo = 0;

  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    llvm::StringRef line = (nl == llvm::StringRef::npos)
                               ? content.substr(pos)
                               : content.substr(pos, nl - pos);
    pos = (nl == llvm::StringRef::npos) ? content.size() : nl + 1;
    ++lineNo;
    line = line.trim();
    if (line.empty())
      continue;

    auto valOrErr = llvm::json::parse(line);
    if (!valOrErr) {
      // Stop cleanly if trailing non-JSON output (such as final IR written to
      // stdout when `--mlir-cinema-log=-` is used without `-o /dev/null`)
      // appears after the footer record.
      if (log.footer.present)
        break;
      return llvm::createStringError(
          llvm::inconvertibleErrorCode(),
          "invalid JSON at line %zu of cinema log: %s", lineNo,
          llvm::toString(valOrErr.takeError()).c_str());
    }

    const auto *obj = valOrErr->getAsObject();
    if (!obj)
      continue;

    std::string type = getStr(*obj, "type");
    if (type == "header") {
      log.header.version = static_cast<int>(getInt(*obj, "version", 1));
      log.header.tool = getStr(*obj, "tool");
      log.header.input = getStr(*obj, "input");
      log.header.pipeline = getStr(*obj, "pipeline");
      log.header.granularity = getStr(*obj, "granularity");
      log.header.keyframeInterval =
          static_cast<unsigned>(getInt(*obj, "keyframe_interval", 48));
      log.header.startEpochMs = getInt(*obj, "start_epoch_ms", 0);
      continue;
    }

    if (type == "footer") {
      log.footer.present = true;
      log.footer.succeeded = getBool(*obj, "succeeded", true);
      log.footer.totalEvents =
          static_cast<uint64_t>(getInt(*obj, "total_events", 0));
      log.footer.mutatingFrames =
          static_cast<uint64_t>(getInt(*obj, "mutating_frames", 0));
      log.footer.keyframes =
          static_cast<uint64_t>(getInt(*obj, "keyframes", 0));
      log.footer.totalAttempts =
          static_cast<uint64_t>(getInt(*obj, "total_attempts", 0));
      log.footer.durationUs = getInt(*obj, "duration_us", 0);
      continue;
    }

    if (type == "initial") {
      CinemaEvent ev;
      ev.type = EventType::Initial;
      ev.eventId = static_cast<uint64_t>(getInt(*obj, "event_id", 0));
      ev.tsUs = getInt(*obj, "ts_us", 0);
      ev.kind = "initial";
      ev.name = "Initial IR";
      ev.prettyName = "Initial IR";
      ev.opName = getStr(*obj, "root_op");
      ev.scope = getStr(*obj, "scope");
      ev.numLines = static_cast<size_t>(getInt(*obj, "num_lines", 0));
      ev.numOps = static_cast<size_t>(getInt(*obj, "num_ops", 0));
      ev.isKeyframe = true;
      ev.keyframeIR = getStr(*obj, "ir");
      log.events.push_back(std::move(ev));
      continue;
    }

    if (type == "pass_begin") {
      CinemaEvent ev;
      ev.type = EventType::PassBegin;
      ev.eventId = static_cast<uint64_t>(getInt(*obj, "event_id", 0));
      ev.actionId = static_cast<uint64_t>(getInt(*obj, "action_id", 0));
      ev.parentId = static_cast<uint64_t>(getInt(*obj, "parent_id", 0));
      if (auto ti = obj->getInteger("tag_index")) {
        ev.tagIndex = static_cast<uint64_t>(*ti);
        ev.hasTagIndex = true;
      }
      ev.depth = static_cast<int>(getInt(*obj, "depth", 0));
      ev.tsUs = getInt(*obj, "ts_us", 0);
      ev.tag = getStr(*obj, "tag");
      ev.kind = getStr(*obj, "kind");
      ev.name = getStr(*obj, "name");
      ev.prettyName = prettifyActionName(ev.name);
      ev.detail = prettifyActionName(getStr(*obj, "detail"));
      ev.symbol = getStr(*obj, "symbol");
      ev.opName = getStr(*obj, "op_name");
      ev.sourceLoc = parseSourceLoc(*obj);
      size_t fl = static_cast<size_t>(
          std::max<int64_t>(1, getInt(*obj, "focus_line", 1)));
      ev.focus = {fl, fl, fl, fl};
      log.events.push_back(std::move(ev));
      continue;
    }

    if (type == "frame") {
      CinemaEvent ev;
      ev.type = EventType::Frame;
      ev.eventId = static_cast<uint64_t>(getInt(*obj, "event_id", 0));
      ev.actionId = static_cast<uint64_t>(getInt(*obj, "action_id", 0));
      ev.parentId = static_cast<uint64_t>(getInt(*obj, "parent_id", 0));
      if (auto ti = obj->getInteger("tag_index")) {
        ev.tagIndex = static_cast<uint64_t>(*ti);
        ev.hasTagIndex = true;
      }
      ev.depth = static_cast<int>(getInt(*obj, "depth", 0));
      ev.tsUs = getInt(*obj, "ts_us", 0);
      ev.durationUs = getInt(*obj, "duration_us", 0);
      ev.tag = getStr(*obj, "tag");
      ev.kind = getStr(*obj, "kind");
      ev.name = getStr(*obj, "name");
      ev.prettyName = prettifyActionName(ev.name);
      ev.detail = prettifyActionName(getStr(*obj, "detail"));
      ev.symbol = getStr(*obj, "symbol");
      ev.opName = getStr(*obj, "op_name");
      ev.scope = getStr(*obj, "scope");
      ev.sourceLoc = parseSourceLoc(*obj);
      ev.mutated = getBool(*obj, "mutated", false);
      ev.skippedAttempts =
          static_cast<uint64_t>(getInt(*obj, "skipped_attempts", 0));

      if (const auto *arr = obj->getArray("stack")) {
        for (const llvm::json::Value &v : *arr) {
          if (auto s = v.getAsString())
            ev.stack.push_back(prettifyActionName(*s));
        }
      }
      if (const auto *foc = obj->getObject("focus")) {
        ev.focus.beforeLine = static_cast<size_t>(
            std::max<int64_t>(1, getInt(*foc, "before_line", 1)));
        ev.focus.afterLine = static_cast<size_t>(
            std::max<int64_t>(1, getInt(*foc, "after_line", 1)));
        ev.focus.changedStart = static_cast<size_t>(
            std::max<int64_t>(1, getInt(*foc, "changed_start", 1)));
        ev.focus.changedEnd = static_cast<size_t>(
            std::max<int64_t>(1, getInt(*foc, "changed_end", 1)));
      }
      if (const auto *st = obj->getObject("stats")) {
        ev.numLines = static_cast<size_t>(getInt(*st, "num_lines", 0));
        ev.lineDelta = getInt(*st, "line_delta", 0);
        ev.numOps = static_cast<size_t>(getInt(*st, "num_ops", 0));
        ev.opDelta = getInt(*st, "op_delta", 0);
      }
      std::string enc = getStr(*obj, "encoding");
      if (enc == "keyframe") {
        ev.isKeyframe = true;
        ev.keyframeIR = getStr(*obj, "ir");
      }
      if (const auto *hArr = obj->getArray("hunks")) {
        for (const llvm::json::Value &hv : *hArr) {
          const auto *ho = hv.getAsObject();
          if (!ho)
            continue;
          DiffHunk h;
          h.start = static_cast<size_t>(getInt(*ho, "start", 0));
          h.delCount = static_cast<size_t>(getInt(*ho, "del", 0));
          if (const auto *insArr = ho->getArray("ins")) {
            for (const llvm::json::Value &lv : *insArr) {
              if (auto s = lv.getAsString())
                h.insertedLines.push_back(sanitizeTextLine(*s));
            }
          }
          ev.hunks.push_back(std::move(h));
        }
      }
      log.events.push_back(std::move(ev));
    }
  }

  if (log.events.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cinema log '%s' contains no events",
                                   path.str().c_str());

  log.finalizeMetadata();
  return log;
}

void CinemaLog::finalizeMetadata() {
  // 1. Seed pipeline stages from observed pass_begin events, then append any
  // remaining planned passes that did not run (e.g. if compilation stopped
  // early due to a failure).
  std::vector<std::string> planned = parsePlannedPasses(header.pipeline);

  std::unordered_map<uint64_t, int> actionIdToStage;
  std::vector<int> stageStack;
  size_t lastStateIdx = 0;

  for (size_t i = 0; i < events.size(); ++i) {
    CinemaEvent &ev = events[i];
    if (ev.type == EventType::Initial || (ev.type == EventType::Frame && ev.mutated))
      lastStateIdx = i;
    ev.stateIndex = lastStateIdx;

    int currentStage = stageStack.empty() ? -1 : stageStack.back();

    if (ev.type == EventType::PassBegin) {
      PipelineStage st;
      st.label = ev.detail.empty() ? ev.prettyName : ev.detail;
      st.passName = ev.prettyName;
      st.symbol = ev.symbol;
      st.beginEventIdx = i;
      st.endEventIdx = i;
      st.observed = true;
      int idx = static_cast<int>(pipelineStages.size());
      pipelineStages.push_back(std::move(st));
      actionIdToStage[ev.actionId] = idx;
      stageStack.push_back(idx);
      ev.pipelineStageIndex = idx;
    } else if (ev.type == EventType::Frame && ev.kind == "pass") {
      auto it = actionIdToStage.find(ev.actionId);
      int idx = (it != actionIdToStage.end()) ? it->second : currentStage;
      if (idx >= 0 && idx < static_cast<int>(pipelineStages.size())) {
        pipelineStages[idx].endEventIdx = i;
        pipelineStages[idx].durationUs = ev.durationUs;
        if (ev.mutated)
          ++pipelineStages[idx].rewrites;
      }
      ev.pipelineStageIndex = idx;
      auto stackIt = std::find(stageStack.rbegin(), stageStack.rend(), idx);
      if (stackIt != stageStack.rend())
        stageStack.erase(std::next(stackIt).base());
    } else {
      ev.pipelineStageIndex = currentStage;
      if (currentStage >= 0 && ev.type == EventType::Frame && ev.mutated) {
        ++pipelineStages[currentStage].rewrites;
        pipelineStages[currentStage].endEventIdx = i;
      }
    }

    // Track op-count history for sparkline telemetry.
    if (ev.numOps > 0)
      opHistory.push_back(ev.numOps);
    else if (!opHistory.empty())
      opHistory.push_back(opHistory.back());
    else
      opHistory.push_back(0);
  }

  // Append any remaining unexecuted planned passes as upcoming stages.
  size_t matchedPlanned = 0;
  for (const PipelineStage &st : pipelineStages) {
    if (matchedPlanned < planned.size() && planned[matchedPlanned] == st.label)
      ++matchedPlanned;
  }
  for (size_t j = matchedPlanned; j < planned.size(); ++j) {
    PipelineStage upcoming;
    upcoming.label = planned[j];
    upcoming.passName = planned[j];
    upcoming.observed = false;
    pipelineStages.push_back(std::move(upcoming));
  }
}

const std::vector<std::string> &CinemaLog::getLinesAt(size_t eventIdx) const {
  static const std::vector<std::string> kEmpty;
  if (events.empty())
    return kEmpty;
  eventIdx = std::min(eventIdx, events.size() - 1);
  size_t targetState = events[eventIdx].stateIndex;

  auto hit = cache.find(targetState);
  if (hit != cache.end()) {
    auto ordIt = std::find(cacheOrder.begin(), cacheOrder.end(), targetState);
    if (ordIt != cacheOrder.end()) {
      cacheOrder.erase(ordIt);
      cacheOrder.push_back(targetState);
    }
    return hit->second;
  }

  // Walk backwards to the nearest keyframe state.
  size_t kfIdx = targetState;
  while (kfIdx > 0 && !events[kfIdx].isKeyframe)
    --kfIdx;

  std::vector<std::string> lines;
  size_t startApply = kfIdx;
  if (events[kfIdx].isKeyframe) {
    lines = splitTextLines(events[kfIdx].keyframeIR);
    startApply = kfIdx + 1;
  }
  for (size_t i = startApply; i <= targetState; ++i) {
    const CinemaEvent &ev = events[i];
    if (ev.type != EventType::Frame || !ev.mutated)
      continue;
    if (ev.isKeyframe)
      lines = splitTextLines(ev.keyframeIR);
    else
      applyHunks(lines, ev.hunks);
  }

  if (cache.size() >= kMaxCacheEntries && !cacheOrder.empty()) {
    cache.erase(cacheOrder.front());
    cacheOrder.pop_front();
  }
  cacheOrder.push_back(targetState);
  auto [it, _] = cache.emplace(targetState, std::move(lines));
  return it->second;
}

std::vector<size_t> CinemaLog::buildPlaybackTrack(ReplayFilter filter) const {
  std::vector<size_t> track;
  track.reserve(events.size());
  for (size_t i = 0; i < events.size(); ++i) {
    const CinemaEvent &ev = events[i];
    if (ev.type == EventType::Initial) {
      track.push_back(i);
      continue;
    }
    if (ev.type == EventType::PassBegin) {
      track.push_back(i);
      continue;
    }
    // Frame events:
    if (filter == ReplayFilter::Pass) {
      if (ev.kind == "pass")
        track.push_back(i);
    } else if (filter == ReplayFilter::Iteration) {
      if (ev.kind == "pass" || ev.kind == "iteration" ||
          ev.kind == "conversion")
        track.push_back(i);
    } else {
      // ReplayFilter::All: include all mutating frames + pass completions
      // (skip redundant pass completions if child frames already showed work
      // and the pass completion itself did not mutate).
      if (ev.mutated) {
        track.push_back(i);
      } else if (ev.kind == "pass") {
        // Keep unchanged pass completion only if no child mutated during this
        // pass, so no-op passes get a crisp quick tick on the timeline.
        bool passHadRewrites =
            ev.pipelineStageIndex >= 0 &&
            pipelineStages[ev.pipelineStageIndex].rewrites > 0;
        if (!passHadRewrites)
          track.push_back(i);
      }
    }
  }
  return track;
}
