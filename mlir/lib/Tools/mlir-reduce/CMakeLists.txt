add_mlir_library(MLIRReduceLib
  MlirReduceMain.cpp

  LINK_LIBS PUBLIC
  MLIRDebug
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRReduce
  MLIRSupport
  )
