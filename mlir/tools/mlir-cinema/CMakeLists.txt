set(LLVM_LINK_COMPONENTS
  Support
)

add_mlir_tool(mlir-cinema
  Camera.cpp
  CastExporter.cpp
  CinemaLog.cpp
  Director.cpp
  Renderer.cpp
  SyntaxHighlighter.cpp
  Terminal.cpp
  Theme.cpp
  mlir-cinema.cpp
)

llvm_update_compile_flags(mlir-cinema)
mlir_check_all_link_libraries(mlir-cinema)
