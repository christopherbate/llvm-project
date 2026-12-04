//===- CLOptionsSetup.cpp - Helpers to setup debug CL options ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Debug/CLOptionsSetup.h"

#include "mlir/Debug/Counter.h"
#include "mlir/Debug/DebuggerExecutionContextHook.h"
#include "mlir/Debug/ExecutionContext.h"
#include "mlir/Debug/Observers/ActionLogging.h"
#include "mlir/Debug/Observers/ActionProfiler.h"
#include "mlir/Debug/Observers/IRHistoryRecorder.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace mlir;
using namespace mlir::tracing;
using namespace llvm;

namespace {
struct DebugConfigCLOptions : public DebugConfig {
  DebugConfigCLOptions() {
    static cl::opt<std::string, /*ExternalStorage=*/true> logActionsTo{
        "log-actions-to",
        cl::desc("Log action execution to a file, or stderr if "
                 " '-' is passed"),
        cl::location(logActionsToFlag)};

    static cl::opt<std::string, /*ExternalStorage=*/true> profileActionsTo{
        "profile-actions-to",
        cl::desc("Profile action execution to a file, or stderr if "
                 " '-' is passed"),
        cl::location(profileActionsToFlag)};

    static cl::list<std::string> logActionLocationFilter(
        "log-mlir-actions-filter",
        cl::desc(
            "Comma separated list of locations to filter actions from logging"),
        cl::CommaSeparated,
        cl::cb<void, std::string>([&](const std::string &location) {
          static bool registerOnce = [&] {
            addLogActionLocFilter(&locBreakpointManager);
            return true;
          }();
          (void)registerOnce;
          static std::vector<std::string> locations;
          locations.push_back(location);
          StringRef locStr = locations.back();

          // Parse the individual location filters and set the breakpoints.
          auto diag = [](Twine msg) { llvm::errs() << msg << "\n"; };
          auto locBreakpoint =
              tracing::FileLineColLocBreakpoint::parseFromString(locStr, diag);
          if (failed(locBreakpoint)) {
            llvm::errs() << "Invalid location filter: " << locStr << "\n";
            exit(1);
          }
          auto [file, line, col] = *locBreakpoint;
          locBreakpointManager.addBreakpoint(file, line, col);
        }));

    static cl::opt<bool, /*ExternalStorage=*/true> enableDebuggerHook(
        "mlir-enable-debugger-hook",
        cl::desc("Enable Debugger hook for debugging MLIR Actions"),
        cl::location(enableDebuggerActionHookFlag), cl::init(false));

    static cl::opt<std::string, /*ExternalStorage=*/true> recordIRHistoryTo{
        "record-ir-history-to",
        cl::desc("Record incremental MLIR IR history to a JSONL file "
                 "(or '-' for stdout; pair with '-o /dev/null' on stdout)"),
        cl::location(irHistoryConfig.outputPath)};

    static cl::opt<IRHistoryGranularity, /*ExternalStorage=*/true>
        irHistoryGranularity{
            "ir-history-granularity",
            cl::desc("Finest action granularity recorded in the IR history"),
            cl::values(clEnumValN(IRHistoryGranularity::Pass, "pass",
                                  "Record pass-level IR transitions"),
                       clEnumValN(IRHistoryGranularity::Iteration, "iteration",
                                  "Record pass, iteration, and conversion "
                                  "transitions"),
                       clEnumValN(IRHistoryGranularity::Pattern, "pattern",
                                  "Record passes, iterations, and mutating "
                                  "patterns/folds/DCE (default)")),
            cl::location(irHistoryConfig.granularity),
            cl::init(IRHistoryGranularity::Pattern)};

    static cl::opt<unsigned, /*ExternalStorage=*/true>
        irHistoryKeyframeInterval{
            "ir-history-keyframe-interval",
            cl::desc(
                "Emit a full IR keyframe every N mutating IR history events"),
            cl::location(irHistoryConfig.keyframeInterval), cl::init(48)};

    static cl::opt<int64_t, /*ExternalStorage=*/true> irHistoryElideElements{
        "ir-history-elide-elements",
        cl::desc("Elide dense element attributes larger than N elements in "
                 "IR history frames (-1 to disable)"),
        cl::location(irHistoryElideElementsValue), cl::init(16)};
  }
  int64_t irHistoryElideElementsValue = 16;
  tracing::FileLineColLocBreakpointManager locBreakpointManager;
};

} // namespace

static ManagedStatic<DebugConfigCLOptions> clOptionsConfig;
void DebugConfig::registerCLOptions() { *clOptionsConfig; }

DebugConfig DebugConfig::createFromCLOptions() {
  DebugConfig config = *clOptionsConfig;
  if (clOptionsConfig->irHistoryElideElementsValue < 0)
    config.getIRHistoryConfig().elideElementsIfLarger = std::nullopt;
  else
    config.getIRHistoryConfig().elideElementsIfLarger =
        clOptionsConfig->irHistoryElideElementsValue;
  return config;
}

class InstallDebugHandler::Impl {
public:
  Impl(MLIRContext &context, const DebugConfig &config) : context(context) {
    bool hasLegacyDebug = !config.getLogActionsTo().empty() ||
                          !config.getProfileActionsTo().empty() ||
                          config.isDebuggerActionHookEnabled();
    bool hasExternalHistory =
        config.getIRHistoryConfig().externalRecorder != nullptr;
    bool hasHistory =
        hasExternalHistory || !config.getRecordIRHistoryTo().empty();
    if (!hasLegacyDebug && !hasHistory) {
      if (tracing::DebugCounter::isActivated()) {
        context.registerActionHandler(tracing::DebugCounter());
        registeredHandler = true;
      }
      return;
    }
    if (hasLegacyDebug)
      errs() << "ExecutionContext registered on the context";
    if (tracing::DebugCounter::isActivated())
      emitError(UnknownLoc::get(&context),
                "Debug counters are incompatible with --log-actions-to, "
                "--record-ir-history-to, and --mlir-enable-debugger-hook "
                "options and are disabled");
    if (!config.getLogActionsTo().empty()) {
      std::string errorMessage;
      logActionsFile = openOutputFile(config.getLogActionsTo(), &errorMessage);
      if (!logActionsFile) {
        emitError(UnknownLoc::get(&context),
                  "Opening file for --log-actions-to failed: ")
            << errorMessage << "\n";
        return;
      }
      logActionsFile->keep();
      raw_fd_ostream &logActionsStream = logActionsFile->os();
      actionLogger = std::make_unique<tracing::ActionLogger>(logActionsStream);
      for (const auto *locationBreakpoint : config.getLogActionsLocFilters())
        actionLogger->addBreakpointManager(locationBreakpoint);
      executionContext.registerObserver(actionLogger.get());
    }

    if (!config.getProfileActionsTo().empty()) {
      std::string errorMessage;
      profileActionsFile =
          openOutputFile(config.getProfileActionsTo(), &errorMessage);
      if (!profileActionsFile) {
        emitError(UnknownLoc::get(&context),
                  "Opening file for --profile-actions-to failed: ")
            << errorMessage << "\n";
        return;
      }
      profileActionsFile->keep();
      raw_fd_ostream &profileActionsStream = profileActionsFile->os();
      actionProfiler =
          std::make_unique<tracing::ActionProfiler>(profileActionsStream);
      executionContext.registerObserver(actionProfiler.get());
    }

    if (hasExternalHistory) {
      activeIRHistoryRecorder = config.getIRHistoryConfig().externalRecorder;
      executionContext.registerObserver(activeIRHistoryRecorder);
    } else if (hasHistory) {
      std::string errorMessage;
      irHistoryFile =
          openOutputFile(config.getRecordIRHistoryTo(), &errorMessage);
      if (!irHistoryFile) {
        emitError(UnknownLoc::get(&context),
                  "Opening file for --record-ir-history-to failed: ")
            << errorMessage << "\n";
        return;
      }
      irHistoryFile->keep();
      irHistoryRecorder = std::make_unique<tracing::IRHistoryRecorder>(
          irHistoryFile->os(), config.getIRHistoryConfig());
      activeIRHistoryRecorder = irHistoryRecorder.get();
      executionContext.registerObserver(activeIRHistoryRecorder);
    }

    if (config.isDebuggerActionHookEnabled()) {
      errs() << " (with Debugger hook)";
      setupDebuggerExecutionContextHook(executionContext);
    }
    if (hasLegacyDebug)
      errs() << "\n";
    context.registerActionHandler(executionContext);
    registeredHandler = true;
  }

  ~Impl() {
    // Unregister before observers and output files are destroyed so the
    // context never retains dangling observer pointers.
    if (registeredHandler)
      context.registerActionHandler(nullptr);
  }

  IRHistoryRecorder *getIRHistoryRecorder() const {
    return activeIRHistoryRecorder;
  }

private:
  MLIRContext &context;
  bool registeredHandler = false;

  // Member declaration order ensures observers (and their destructors) run
  // before the ToolOutputFile streams they write into are closed.
  std::unique_ptr<ToolOutputFile> logActionsFile;
  tracing::ExecutionContext executionContext;
  std::unique_ptr<tracing::ActionLogger> actionLogger;
  std::vector<std::unique_ptr<tracing::FileLineColLocBreakpoint>>
      locationBreakpoints;
  std::unique_ptr<ToolOutputFile> profileActionsFile;
  std::unique_ptr<tracing::ActionProfiler> actionProfiler;
  std::unique_ptr<ToolOutputFile> irHistoryFile;
  std::unique_ptr<tracing::IRHistoryRecorder> irHistoryRecorder;
  tracing::IRHistoryRecorder *activeIRHistoryRecorder = nullptr;
};

InstallDebugHandler::InstallDebugHandler(MLIRContext &context,
                                         const DebugConfig &config)
    : impl(std::make_unique<Impl>(context, config)) {}

InstallDebugHandler::~InstallDebugHandler() = default;

IRHistoryRecorder *InstallDebugHandler::getIRHistoryRecorder() const {
  return impl ? impl->getIRHistoryRecorder() : nullptr;
}
