add_mlir_unittest(MLIRDebugTests
  ActionMetadataTest.cpp
  DebugCounterTest.cpp
  ExecutionContextTest.cpp
  FileLineColLocBreakpointManagerTest.cpp
  IRHistoryRecorderTest.cpp
)

mlir_target_link_libraries(MLIRDebugTests
  PRIVATE
  MLIRDebug
  MLIRPass
  MLIRRewrite)
