# Check the classic PYTHON_* variables with PYBIND11_FINDPYTHON=COMPAT (configure only).
# Usage: cmake -DSOURCE_DIR=... -DWORK_DIR=... -DPYTHON=... -DGENERATOR=... -DCXX_COMPILER=...
#        [-DINSTALL_DIR=...] [-DMAKE_PROGRAM=...] [-DGENERATOR_PLATFORM=...]
#        [-DGENERATOR_TOOLSET=...] [-DTOOLCHAIN_FILE=...] -P compat_variables.cmake

set(configure_args -G "${GENERATOR}" "-DCMAKE_CXX_COMPILER=${CXX_COMPILER}"
                   -DPYBIND11_FINDPYTHON=COMPAT)
if(MAKE_PROGRAM)
  list(APPEND configure_args "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}")
endif()
if(GENERATOR_PLATFORM)
  list(APPEND configure_args -A "${GENERATOR_PLATFORM}")
endif()
if(GENERATOR_TOOLSET)
  list(APPEND configure_args -T "${GENERATOR_TOOLSET}")
endif()
if(TOOLCHAIN_FILE)
  list(APPEND configure_args "-DCMAKE_TOOLCHAIN_FILE=${TOOLCHAIN_FILE}")
endif()

file(REMOVE_RECURSE "${WORK_DIR}")

function(run_configure label name)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}/compat_variables" -B
            "${WORK_DIR}/${name}" ${configure_args} ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE output)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "${label} failed:\n${output}")
  endif()
  if(expect_warning AND NOT output MATCHES "is[ \r\n]+ignored")
    message(FATAL_ERROR "${label} did not warn:\n${output}")
  elseif(NOT expect_warning AND output MATCHES "is[ \r\n]+ignored")
    message(FATAL_ERROR "${label} has an unexpected warning:\n${output}")
  endif()
  message(STATUS "${label}: OK")
endfunction()

# FindPython does not find an inactive virtual environment unless it gets the path.
foreach(name IN ITEMS venv other_venv)
  execute_process(COMMAND "${PYTHON}" -m venv --without-pip "${WORK_DIR}/${name}"
                  RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "Could not make a virtual environment")
  endif()
  file(GLOB ${name}_python "${WORK_DIR}/${name}/bin/python"
       "${WORK_DIR}/${name}/Scripts/python.exe")
endforeach()

execute_process(
  COMMAND
    "${PYTHON}" -c
    "import sys; print('%d.%d' % sys.version_info[:2]); print(sys.implementation.name + getattr(sys, 'abiflags', ''))"
  OUTPUT_VARIABLE python_info
  OUTPUT_STRIP_TRAILING_WHITESPACE)
string(REGEX REPLACE "[\r\n]+" ";" python_info "${python_info}")
list(GET python_info 0 version)
list(GET python_info 1 implementation)

set(modes subdirectory)
if(INSTALL_DIR)
  list(APPEND modes installed)
endif()

foreach(mode IN LISTS modes)
  if(mode STREQUAL "installed")
    set(mode_args "-DCMAKE_PREFIX_PATH=${INSTALL_DIR}")
  else()
    set(mode_args "-Dpybind11_SOURCE_DIR=${SOURCE_DIR}")
  endif()

  set(exe_args "-DPYTHON_EXECUTABLE=${venv_python}" "-DEXPECTED_EXECUTABLE=${venv_python}")
  run_configure("${mode} PYTHON_EXECUTABLE" ${mode}_exe ${mode_args} ${exe_args})
  run_configure("${mode} PYTHON_EXECUTABLE (reconfigure)" ${mode}_exe)

  # The outputs of the first run must not be used as inputs for the next run.
  run_configure("${mode} Python_EXECUTABLE" ${mode}_new ${mode_args}
                "-DPython_EXECUTABLE=${PYTHON}")
  run_configure("${mode} Python_EXECUTABLE (changed)" ${mode}_new
                "-DPython_EXECUTABLE=${venv_python}" "-DEXPECTED_EXECUTABLE=${venv_python}")

  # Python_EXECUTABLE has priority, and PYTHON_EXECUTABLE must report it. The environments can
  # be symlinks to the same interpreter.
  set(both_args "-DPython_EXECUTABLE=${venv_python}" "-DEXPECTED_EXECUTABLE=${venv_python}")
  set(expect_warning ON)
  run_configure("${mode} both executables" ${mode}_both ${mode_args} ${both_args}
                "-DPYTHON_EXECUTABLE=${other_venv_python}")
  run_configure("${mode} missing PYTHON_EXECUTABLE" ${mode}_both ${both_args}
                -DPYTHON_EXECUTABLE=python-does-not-exist)
  set(expect_warning OFF)

  # The search by version only looks for the default ABI of CPython.
  if(implementation STREQUAL "cpython")
    get_filename_component(python_dir "${PYTHON}" DIRECTORY)
    if(WIN32)
      set(ENV{PATH} "${python_dir};$ENV{PATH}")
    else()
      set(ENV{PATH} "${python_dir}:$ENV{PATH}")
    endif()
    run_configure("${mode} PYBIND11_PYTHON_VERSION" ${mode}_version ${mode_args}
                  "-DPYBIND11_PYTHON_VERSION=${version}" "-DEXPECTED_VERSION=${version}")
    # As in classic mode, this is a minimum if there is no exact match. An unsupported version
    # must not be selected, even if it is installed.
    if(NOT WIN32)
      file(WRITE "${WORK_DIR}/old/old.py" "import sys\nsys.version_info = (3, 6, 0, 'final', 0)\n"
                                          "sys.argv = sys.argv[1:]\nexec(sys.argv[1])\n")
      file(WRITE "${WORK_DIR}/old/python3.6"
           "#!/bin/sh\nexec '${PYTHON}' '${WORK_DIR}/old/old.py' \"$@\"\n")
      execute_process(COMMAND chmod +x "${WORK_DIR}/old/python3.6")
      set(ENV{PATH} "${WORK_DIR}/old:$ENV{PATH}")
    endif()
    run_configure("${mode} PYBIND11_PYTHON_VERSION (minimum)" ${mode}_minimum ${mode_args}
                  "-DPYBIND11_PYTHON_VERSION=3.6")
  endif()
endforeach()
