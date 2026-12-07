cmake_minimum_required(VERSION 3.25)

# Embed the Loom text and route each export to its module and root symbol.
set(content "#pragma once\n#include <string_view>\n\nnamespace mlx::core::hrx::detail {\n")
set(routes "")
set(exports "")
foreach(source IN LISTS SOURCES)
  get_filename_component(module "${source}" NAME_WE)
  string(MAKE_C_IDENTIFIER "${module}" symbol)
  file(READ "${source}" loom)
  string(FIND "${loom}" ")mlx_hrx_loom\"" end_delimiter)
  if(NOT end_delimiter EQUAL -1)
    message(FATAL_ERROR "Loom source contains its C++ raw string delimiter: ${source}")
  endif()
  string(APPEND content "inline constexpr char ${symbol}[] = R\"mlx_hrx_loom(${loom})mlx_hrx_loom\";\n")
  string(REGEX MATCHALL "(^|\n)[ \t]*kernel\\.def[ \t]+export\\(\"[A-Za-z0-9_.]+\"\\)[ \t]+@[A-Za-z0-9_.]+" roots "${loom}")
  foreach(entry IN LISTS roots)
    string(REGEX MATCH "export\\(\"([A-Za-z0-9_.]+)\"\\)[ \t]+@([A-Za-z0-9_.]+)" unused "${entry}")
    set(export "${CMAKE_MATCH_1}")
    if(export IN_LIST exports)
      message(FATAL_ERROR "Duplicate HRX Loom export ${export}")
    endif()
    list(APPEND exports "${export}")
    string(APPEND routes "  {\"${export}\", \"${module}\", \"${CMAKE_MATCH_2}\", ${symbol}},\n")
  endforeach()
endforeach()

string(APPEND content [=[
struct LoomSource {
  std::string_view name, module, root, source;
};

inline constexpr LoomSource authored_sources[] = {
]=])
string(APPEND content "${routes}};\n\n} // namespace mlx::core::hrx::detail\n")
file(WRITE "${OUTPUT}" "${content}")
