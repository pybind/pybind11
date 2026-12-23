if(NOT PYBIND11_BUILD_FUZZERS)
  return()
endif()

possibly_uninitialized(PYTHON_MODULE_EXTENSION Python_INTERPRETER_ID)

if("${PYTHON_MODULE_EXTENSION}" MATCHES "pypy"
   OR "${Python_INTERPRETER_ID}" STREQUAL "PyPy"
   OR "${PYTHON_MODULE_EXTENSION}" MATCHES "graalpy")
  message(STATUS "Skipping fuzz harness on PyPy or GraalPy")
  return()
endif()

if(TARGET Python::Module AND NOT TARGET Python::Python)
  message(STATUS "Skipping fuzz harness since no embed libs found")
  return()
endif()

if(NOT PYBIND11_FUZZER_INCLUDE_DIR)
  find_program(_pybind11_fuzz_clang NAMES clang)
  if(_pybind11_fuzz_clang)
    execute_process(
      COMMAND "${_pybind11_fuzz_clang}" -print-resource-dir
      OUTPUT_VARIABLE _pybind11_fuzz_resource_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
endif()
find_path(
  PYBIND11_FUZZER_INCLUDE_DIR fuzzer/FuzzedDataProvider.h
  HINTS "${_pybind11_fuzz_resource_dir}/include"
  DOC "Directory containing fuzzer/FuzzedDataProvider.h")
if(NOT EXISTS "${PYBIND11_FUZZER_INCLUDE_DIR}/fuzzer/FuzzedDataProvider.h")
  message(
    FATAL_ERROR
      "FuzzedDataProvider.h not found. Install Clang's development headers or set "
      "PYBIND11_FUZZER_INCLUDE_DIR to the directory containing fuzzer/FuzzedDataProvider.h")
endif()

# Copy only this portable header: Clang's full resource include directory also
# contains compiler-specific standard headers that cannot be used with GCC.
configure_file("${PYBIND11_FUZZER_INCLUDE_DIR}/fuzzer/FuzzedDataProvider.h"
               "${CMAKE_CURRENT_BINARY_DIR}/include/fuzzer/FuzzedDataProvider.h" COPYONLY)

# OSS-Fuzz exports LIB_FUZZING_ENGINE to the object that provides main().
# Locally, link a small file-replay driver instead.
set(_pybind11_fuzz_engine "$ENV{LIB_FUZZING_ENGINE}")

add_executable(test_fuzz_input test_fuzz_input.cpp)
pybind11_enable_warnings(test_fuzz_input)
target_include_directories(test_fuzz_input SYSTEM PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include")

add_custom_target(
  fuzz_replay
  COMMAND "$<TARGET_FILE:test_fuzz_input>" "${CMAKE_CURRENT_SOURCE_DIR}/corpus/exec_success"
  DEPENDS test_fuzz_input
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  USES_TERMINAL VERBATIM)

function(pybind11_add_fuzzer target corpus_dir)
  add_executable(${target} ${target}.cpp)
  pybind11_enable_warnings(${target})
  target_include_directories(${target} SYSTEM PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include")
  target_link_libraries(${target} PRIVATE pybind11::embed)
  if(_pybind11_fuzz_engine)
    target_link_libraries(${target} PRIVATE ${_pybind11_fuzz_engine})
  else()
    target_sources(${target} PRIVATE fuzz_replay.cpp)
  endif()

  file(
    GLOB corpus
    LIST_DIRECTORIES FALSE
    CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${corpus_dir}/*")
  if(NOT corpus)
    message(FATAL_ERROR "No replay inputs found for ${target} in ${corpus_dir}")
  endif()
  add_dependencies(fuzz_replay ${target})
  add_custom_command(
    TARGET fuzz_replay
    POST_BUILD
    COMMAND "$<TARGET_FILE:${target}>" ${corpus}
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Replaying the checked-in corpus for ${target}"
    VERBATIM)
endfunction()

pybind11_add_fuzzer(pybind_fuzzer corpus)
pybind11_add_fuzzer(cast_fuzzer corpus_cast_fuzzer)
pybind11_add_fuzzer(stl_bind_fuzzer corpus_stl_bind_fuzzer)
pybind11_add_fuzzer(classes_fuzzer corpus_classes_fuzzer)
pybind11_add_fuzzer(interp_gil_fuzzer corpus_interp_gil_fuzzer)

# cast_fuzzer uses std::optional/std::variant/std::string_view: declare its
# C++17 requirement explicitly.
target_compile_features(cast_fuzzer PRIVATE cxx_std_17)
