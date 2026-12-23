cmake_minimum_required(VERSION 3.15...4.2)

project(test_compat_variables CXX)

# Nested, since the variables must be visible everywhere, like in classic mode
add_subdirectory(extern)

if(DEFINED EXPECTED_EXECUTABLE AND NOT PYTHON_EXECUTABLE STREQUAL EXPECTED_EXECUTABLE)
  message(FATAL_ERROR "PYTHON_EXECUTABLE is '${PYTHON_EXECUTABLE}', not '${EXPECTED_EXECUTABLE}'")
endif()

if(DEFINED EXPECTED_DIR)
  get_filename_component(python_dir "${PYTHON_EXECUTABLE}" DIRECTORY)
  get_filename_component(python_dir "${python_dir}" REALPATH)
  get_filename_component(expected_dir "${EXPECTED_DIR}" REALPATH)
  if(NOT python_dir STREQUAL expected_dir)
    message(FATAL_ERROR "PYTHON_EXECUTABLE is '${PYTHON_EXECUTABLE}', not in '${EXPECTED_DIR}'")
  endif()
endif()

foreach(var IN ITEMS PYTHON_EXECUTABLE PYTHON_INCLUDE_DIRS PYTHON_VERSION PYTHON_VERSION_MAJOR
                     PYTHON_VERSION_MINOR PYTHON_MODULE_EXTENSION)
  if("${${var}}" STREQUAL "")
    message(FATAL_ERROR "${var} is not set")
  endif()
endforeach()

if(NOT EXISTS "${PYTHON_INCLUDE_DIRS}/Python.h")
  message(FATAL_ERROR "PYTHON_INCLUDE_DIRS does not have Python.h: ${PYTHON_INCLUDE_DIRS}")
endif()

# pybind11 must have used the same interpreter that it reports
if(NOT PYBIND11_PYTHON_EXECUTABLE_LAST STREQUAL PYTHON_EXECUTABLE)
  message(FATAL_ERROR "pybind11 used '${PYBIND11_PYTHON_EXECUTABLE_LAST}', "
                      "but PYTHON_EXECUTABLE is '${PYTHON_EXECUTABLE}'")
endif()

if(DEFINED EXPECTED_VERSION AND NOT "${PYTHON_VERSION_MAJOR}.${PYTHON_VERSION_MINOR}" STREQUAL
                                EXPECTED_VERSION)
  message(FATAL_ERROR "Found Python ${PYTHON_VERSION}, expected ${EXPECTED_VERSION}")
endif()

# With add_subdirectory, the targets must be global
if(DEFINED pybind11_SOURCE_DIR AND NOT TARGET Python::Interpreter)
  message(FATAL_ERROR "Python::Interpreter is not visible in the parent project")
endif()
