# tools/pybind11CompatTools.cmake -- FindPython with the classic PYTHON_* variables
#
# All rights reserved. Use of this source code is governed by a
# BSD-style license that can be found in the LICENSE file.

message(
  "Using compatibility mode for Python, set PYBIND11_FINDPYTHON to ON/OFF to silence this message")

# --------------------- Inputs -------------------------

# FindPython caches the artifacts that it finds (Python_ARTIFACTS_INTERACTIVE), and does not search
# again if they are set. If the requested version changes, remove the values that are the result of
# a search (also a failed one), but keep the values from the user.
set(_pybind11_compat_artifacts PYTHON_EXECUTABLE Python_EXECUTABLE Python_LIBRARY
                               Python_SABI_LIBRARY Python_INCLUDE_DIR)
if(NOT "${PYBIND11_PYTHON_VERSION}" STREQUAL "${_PYBIND11_COMPAT_VERSION_LAST}")
  foreach(_pybind11_var IN LISTS _pybind11_compat_artifacts)
    if("$CACHE{${_pybind11_var}}" STREQUAL "${_PYBIND11_COMPAT_FOUND_${_pybind11_var}}"
       OR "$CACHE{${_pybind11_var}}" MATCHES "-NOTFOUND$")
      unset(${_pybind11_var} CACHE)
    endif()
  endforeach()
  # FindPython also has internal copies, and accepts a copy from a newer version than the
  # interpreter. It makes the copies again from the values above if they are set.
  foreach(_pybind11_var IN ITEMS LIBRARY SABI_LIBRARY)
    foreach(_pybind11_config IN ITEMS RELEASE DEBUG)
      unset(_Python_${_pybind11_var}_${_pybind11_config} CACHE)
      unset(_Python_RUNTIME_${_pybind11_var}_${_pybind11_config} CACHE)
    endforeach()
  endforeach()
  unset(_Python_INCLUDE_DIR CACHE)
endif()
set(_PYBIND11_COMPAT_VERSION_LAST
    "${PYBIND11_PYTHON_VERSION}"
    CACHE INTERNAL "PYBIND11_PYTHON_VERSION during the last CMake run")

# The value exported by the previous run (the interpreter that pybind11NewTools.cmake recorded)
# is an output, not a request from the user.
set(_pybind11_compat_input "")
if(PYTHON_EXECUTABLE
   AND NOT _PYBIND11_CROSSCOMPILING
   AND NOT "${PYTHON_EXECUTABLE}" STREQUAL "${PYBIND11_PYTHON_EXECUTABLE_LAST}")
  set(_pybind11_compat_input "${PYTHON_EXECUTABLE}")

  # FindPython ignores a relative path or a bare name
  if(NOT IS_ABSOLUTE "${_pybind11_compat_input}")
    set(_pybind11_compat_type "")
    if(DEFINED CACHE{PYTHON_EXECUTABLE})
      get_property(
        _pybind11_compat_type
        CACHE PYTHON_EXECUTABLE
        PROPERTY TYPE)
    endif()
    if(_pybind11_compat_type
       AND NOT _pybind11_compat_type STREQUAL "INTERNAL"
       AND _pybind11_compat_input MATCHES "[/\\]"
       AND "$CACHE{PYTHON_EXECUTABLE}" STREQUAL "${_pybind11_compat_input}")
      # As in classic mode, a path from the command line is relative to the working directory.
      # CMake converts it when a cache entry without a type gets one.
      set_property(CACHE PYTHON_EXECUTABLE PROPERTY TYPE UNINITIALIZED)
      set(PYTHON_EXECUTABLE
          "${_pybind11_compat_input}"
          CACHE FILEPATH "Python interpreter")
      if(EXISTS "$CACHE{PYTHON_EXECUTABLE}")
        set(_pybind11_compat_input "$CACHE{PYTHON_EXECUTABLE}")
      endif()
    else()
      find_program(_pybind11_compat_program NAMES "${_pybind11_compat_input}")
      if(_pybind11_compat_program)
        set(_pybind11_compat_input "${_pybind11_compat_program}")
      endif()
      unset(_pybind11_compat_program CACHE)
    endif()
    if(NOT IS_ABSOLUTE "${_pybind11_compat_input}" AND NOT Python_EXECUTABLE)
      message(FATAL_ERROR "PYTHON_EXECUTABLE not found: ${_pybind11_compat_input}")
    endif()
  endif()

  if(NOT Python_EXECUTABLE)
    set(Python_EXECUTABLE "${_pybind11_compat_input}")
    set(_PYBIND11_COMPAT_EXECUTABLE_REQUESTED
        ON
        CACHE INTERNAL "PYTHON_EXECUTABLE is a request from the user")
  endif()
elseif(
  PYTHON_EXECUTABLE
  AND _PYBIND11_COMPAT_EXECUTABLE_REQUESTED
  AND NOT _PYBIND11_CROSSCOMPILING
  AND NOT Python_EXECUTABLE
  AND EXISTS "${PYTHON_EXECUTABLE}")
  # Keep the interpreter that the user requested in a previous run. A new search can reject it
  # (for example, if it is free-threaded) and select a different one. An interpreter that a
  # search found is not kept, so that a change to the search (such as Python_ROOT_DIR) is used.
  set(Python_EXECUTABLE "${PYTHON_EXECUTABLE}")
elseif(NOT PYTHON_EXECUTABLE)
  # The user removed the request
  unset(_PYBIND11_COMPAT_EXECUTABLE_REQUESTED CACHE)
endif()

# Artifacts that are not set, or that a previous search found
set(_pybind11_compat_searched "")
foreach(_pybind11_var IN LISTS _pybind11_compat_artifacts)
  if(NOT ${_pybind11_var} OR "${${_pybind11_var}}" STREQUAL
                             "${_PYBIND11_COMPAT_FOUND_${_pybind11_var}}")
    list(APPEND _pybind11_compat_searched ${_pybind11_var})
  endif()
endforeach()

# Classic mode prefers this version, but also accepts a newer one
set(_pybind11_preferred_version "${PYBIND11_PYTHON_VERSION}")
# FindPython before CMake 3.17.3 only reads the major and minor version of the interpreter, so a
# request with a patch version never matches. Search without it; the check is below.
if(CMAKE_VERSION VERSION_LESS 3.17.3 AND _pybind11_preferred_version MATCHES
                                         "^([0-9]+\\.[0-9]+)\\.")
  set(_pybind11_preferred_version "${CMAKE_MATCH_1}")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/pybind11NewTools.cmake")
unset(_pybind11_preferred_version)

if(PYBIND11_PYTHON_VERSION
   AND Python_VERSION
   AND Python_VERSION VERSION_LESS PYBIND11_PYTHON_VERSION)
  message(FATAL_ERROR "Python ${Python_VERSION} (${Python_EXECUTABLE}) is older than "
                      "PYBIND11_PYTHON_VERSION (${PYBIND11_PYTHON_VERSION}).")
endif()

# --------------------- Outputs -------------------------

# Virtual environments can be symlinks to the same interpreter, so include the environment.
function(_pybind11_compat_python_id out_var executable)
  get_filename_component(id "${executable}" REALPATH)
  get_filename_component(prefix "${executable}" DIRECTORY)
  get_filename_component(prefix "${prefix}" DIRECTORY)
  if(EXISTS "${prefix}/pyvenv.cfg")
    get_filename_component(prefix "${prefix}" REALPATH)
    set(id "${id} (${prefix})")
  endif()
  set(${out_var}
      "${id}"
      PARENT_SCOPE)
endfunction()

if(_pybind11_compat_input)
  _pybind11_compat_python_id(_pybind11_compat_requested "${_pybind11_compat_input}")
  _pybind11_compat_python_id(_pybind11_compat_used "${Python_EXECUTABLE}")
  if(NOT _pybind11_compat_requested STREQUAL _pybind11_compat_used)
    message(WARNING "PYTHON_EXECUTABLE (${PYTHON_EXECUTABLE}) is ignored, since Python_EXECUTABLE "
                    "is already set to ${Python_EXECUTABLE}. Use a new build directory to change "
                    "the Python interpreter.")
  endif()
endif()

# These are cached in classic mode too, so that the whole project can use them. Without FORCE, an
# untyped value from the command line is kept. This is not a macro, since a macro would parse the
# backslashes in Windows paths as escapes.
function(_pybind11_compat_export NAME VALUE)
  unset(${NAME} PARENT_SCOPE)
  set(${NAME}
      "${VALUE}"
      CACHE INTERNAL "" FORCE)
endfunction()

_pybind11_compat_export(PYTHON_INCLUDE_DIRS "${Python_INCLUDE_DIRS}")
_pybind11_compat_export(PYTHON_LIBRARIES "${Python_LIBRARIES}")
_pybind11_compat_export(PYTHON_VERSION "${Python_VERSION}")
_pybind11_compat_export(PYTHON_VERSION_MAJOR "${Python_VERSION_MAJOR}")
_pybind11_compat_export(PYTHON_VERSION_MINOR "${Python_VERSION_MINOR}")

# A normal variable can hide the cached value, so check both
if(Python_EXECUTABLE AND NOT ("${PYTHON_EXECUTABLE}" STREQUAL "${Python_EXECUTABLE}"
                              AND "$CACHE{PYTHON_EXECUTABLE}" STREQUAL "${Python_EXECUTABLE}"))
  _pybind11_compat_export(PYTHON_EXECUTABLE "${Python_EXECUTABLE}")
endif()

# Record the search results for the next run
foreach(_pybind11_var IN LISTS _pybind11_compat_artifacts)
  if(_pybind11_var IN_LIST _pybind11_compat_searched)
    set(_PYBIND11_COMPAT_FOUND_${_pybind11_var}
        "$CACHE{${_pybind11_var}}"
        CACHE INTERNAL "Result of the last Python search")
  else()
    unset(_PYBIND11_COMPAT_FOUND_${_pybind11_var} CACHE)
  endif()
endforeach()

set(PYTHON_INCLUDE_DIR "${Python_INCLUDE_DIR}")
set(PYTHON_LIBRARY "${Python_LIBRARY}")
set(PYTHON_VERSION_STRING "${Python_VERSION}")
set(PYTHON_VERSION_PATCH "${Python_VERSION_PATCH}")
set(PYTHON_SITE_PACKAGES "${Python_SITEARCH}")
set(PYTHONINTERP_FOUND "${Python_Interpreter_FOUND}")
set(PYTHONLIBS_FOUND TRUE)
