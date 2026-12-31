# Check the classic PYTHON_* variables with PYBIND11_FINDPYTHON=COMPAT (configure only).
# Usage: cmake -DMODE=subdirectory|installed -DSOURCE_DIR=... -DWORK_DIR=... -DINSTALL_DIR=...
#        -DPYTHON=... -DGENERATOR=... -DCXX_COMPILER=... [-DMAKE_PROGRAM=...]
#        [-DGENERATOR_PLATFORM=...] [-DGENERATOR_TOOLSET=...] [-DTOOLCHAIN_FILE=...]
#        -P compat_variables.cmake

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
  # GraalPy has no libpython. On a reconfigure, FindPython can find the library of a different
  # Python and then fail (in all modes, not only COMPAT).
  if(implementation MATCHES "^graalpy" AND EXISTS "${WORK_DIR}/${name}/CMakeCache.txt")
    message(STATUS "${label}: skipped on GraalPy")
    return()
  endif()
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}/compat_variables" -B
            "${WORK_DIR}/${name}" ${configure_args} ${ARGN}
    WORKING_DIRECTORY "${WORK_DIR}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE output)
  if(expect_error)
    if(result EQUAL 0 OR NOT output MATCHES "${expect_error}")
      message(FATAL_ERROR "${label} did not fail with '${expect_error}':\n${output}")
    endif()
    message(STATUS "${label}: OK")
    return()
  endif()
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
  # MSYS2 uses bin/python.exe
  file(GLOB ${name}_python "${WORK_DIR}/${name}/bin/python" "${WORK_DIR}/${name}/bin/python.exe"
       "${WORK_DIR}/${name}/Scripts/python.exe")
  if(NOT ${name}_python)
    message(FATAL_ERROR "No Python in the virtual environment ${WORK_DIR}/${name}")
  endif()
endforeach()

# Windows does not always have sys.abiflags, so also check for a free-threaded build.
execute_process(
  COMMAND
    "${PYTHON}" -c
    "import sys, sysconfig; print('%d.%d' % sys.version_info[:2]); print('%d.%d.%d' % sys.version_info[:3]); print(sys.implementation.name + (getattr(sys, 'abiflags', '') or ('t' if sysconfig.get_config_var('Py_GIL_DISABLED') else '')))"
  OUTPUT_VARIABLE python_info
  OUTPUT_STRIP_TRAILING_WHITESPACE)
string(REGEX REPLACE "[\r\n]+" ";" python_info "${python_info}")
list(GET python_info 0 version)
list(GET python_info 1 full_version)
list(GET python_info 2 implementation)

if(MODE STREQUAL "installed")
  set(mode_args "-DCMAKE_PREFIX_PATH=${INSTALL_DIR}")
else()
  set(mode_args "-Dpybind11_SOURCE_DIR=${SOURCE_DIR}")
endif()

set(exe_args "-DPYTHON_EXECUTABLE=${venv_python}" "-DEXPECTED_EXECUTABLE=${venv_python}")
run_configure("${MODE} PYTHON_EXECUTABLE" ${MODE}_exe ${mode_args} ${exe_args})
run_configure("${MODE} PYTHON_EXECUTABLE (reconfigure)" ${MODE}_exe)

# As in classic mode, a relative path from the command line is relative to the working directory
file(RELATIVE_PATH relative_python "${WORK_DIR}" "${venv_python}")
get_filename_component(venv_dir "${venv_python}" DIRECTORY)
run_configure("${MODE} relative PYTHON_EXECUTABLE" ${MODE}_relative ${mode_args}
              "-DPYTHON_EXECUTABLE=${relative_python}" "-DEXPECTED_DIR=${venv_dir}")
run_configure("${MODE} relative PYTHON_EXECUTABLE:FILEPATH" ${MODE}_relative_type ${mode_args}
              "-DPYTHON_EXECUTABLE:FILEPATH=${relative_python}" "-DEXPECTED_DIR=${venv_dir}")

# A normal variable in a subdirectory must also be visible in the parent project
run_configure("${MODE} nested PYTHON_EXECUTABLE" ${MODE}_nested ${mode_args}
              "-DNESTED_EXECUTABLE=${venv_python}" "-DEXPECTED_EXECUTABLE=${venv_python}")

# The outputs of the first run must not be used as inputs for the next run.
run_configure("${MODE} Python_EXECUTABLE" ${MODE}_new ${mode_args} "-DPython_EXECUTABLE=${PYTHON}")
run_configure("${MODE} Python_EXECUTABLE (changed)" ${MODE}_new
              "-DPython_EXECUTABLE=${venv_python}" "-DEXPECTED_EXECUTABLE=${venv_python}")

# Python_EXECUTABLE has priority, and PYTHON_EXECUTABLE must report it. The environments can
# be symlinks to the same interpreter.
set(both_args "-DPython_EXECUTABLE=${venv_python}" "-DEXPECTED_EXECUTABLE=${venv_python}")
set(expect_warning ON)
run_configure("${MODE} both executables" ${MODE}_both ${mode_args} ${both_args}
              "-DPYTHON_EXECUTABLE=${other_venv_python}")
run_configure("${MODE} missing PYTHON_EXECUTABLE" ${MODE}_both ${both_args}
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
  run_configure("${MODE} PYBIND11_PYTHON_VERSION" ${MODE}_version ${mode_args}
                "-DPYBIND11_PYTHON_VERSION=${version}" "-DEXPECTED_VERSION=${version}")
  # An interpreter from the user is kept if the version changes
  run_configure("${MODE} PYTHON_EXECUTABLE (version changed)" ${MODE}_exe
                "-DPYBIND11_PYTHON_VERSION=${version}")
  # Old versions of FindPython cannot match a patch version, so pybind11 searches without it.
  # The patch version is still a minimum.
  if(CMAKE_VERSION VERSION_LESS 3.17.3)
    set(expect_error "is[ \r\n]+older[ \r\n]+than[ \r\n]+PYBIND11_PYTHON_VERSION")
    run_configure("${MODE} PYBIND11_PYTHON_VERSION (patch too new)" ${MODE}_patch ${mode_args}
                  "-DPYBIND11_PYTHON_VERSION=${version}.999")
    set(expect_error "")
  endif()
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
  run_configure("${MODE} PYBIND11_PYTHON_VERSION (minimum)" ${MODE}_minimum ${mode_args}
                "-DPYBIND11_PYTHON_VERSION=3.6")

  # A different version starts a new search. The variables from setup-python have priority over
  # the virtual environment, so remove them.
  foreach(var IN ITEMS pythonLocation Python_ROOT_DIR Python3_ROOT_DIR)
    unset(ENV{${var}})
  endforeach()

  # Change to an older minor version. The headers of the newer version must not be used. Use a
  # fake newer version, since only one version is always available.
  if(NOT WIN32)
    set(new_dir "${WORK_DIR}/new")
    file(WRITE "${new_dir}/include/Python.h" "")
    file(WRITE "${new_dir}/include/pyconfig.h" "")
    file(WRITE "${new_dir}/include/patchlevel.h" "#define PY_VERSION \"3.99.0\"\n")
    # FindPython only keeps the old headers if it also found a library
    file(WRITE "${new_dir}/lib/libpython3.99.so" "")
    file(WRITE "${new_dir}/lib/libpython3.99.dylib" "")
    file(
      WRITE "${new_dir}/new.py"
      "import sys, sysconfig\n"
      "sys.version_info = (3, 99, 0, 'final', 0)\n"
      "sys.modules['distutils'] = None  # used by old versions of FindPython\n"
      "sysconfig.get_path = lambda *args, **kwargs: '${new_dir}/include'\n"
      "config_var = sysconfig.get_config_var\n"
      "names = {'base': '${new_dir}', 'installed_base': '${new_dir}'}\n"
      "sysconfig.get_config_var = (\n"
      "    lambda name: config_var(name) if name == 'EXT_SUFFIX' else names.get(name, ''))\n"
      "sys.argv = sys.argv[1:]\n"
      "exec(sys.argv[1])\n")
    file(WRITE "${new_dir}/python3.99" "#!/bin/sh\nexec '${PYTHON}' '${new_dir}/new.py' \"$@\"\n")
    execute_process(COMMAND chmod +x "${new_dir}/python3.99")
    set(ENV{PATH} "${new_dir}:$ENV{PATH}")
    run_configure(
      "${MODE} PYBIND11_PYTHON_VERSION (newer)" ${MODE}_older ${mode_args}
      -DPYBIND11_PYTHON_VERSION=3.99 -DEXPECTED_VERSION=3.99 "-DPython_ROOT_DIR=${new_dir}")
    run_configure(
      "${MODE} PYBIND11_PYTHON_VERSION (older)" ${MODE}_older
      "-DPYBIND11_PYTHON_VERSION=${version}" "-DEXPECTED_VERSION=${version}" -UPython_ROOT_DIR)
  endif()

  # An interpreter that a search found must not stop a new search. With add_subdirectory,
  # FindPython keeps Python_EXECUTABLE in the cache (in all modes). FindPython from CMake 3.15
  # does not search again.
  if(NOT WIN32
     AND MODE STREQUAL "installed"
     AND NOT CMAKE_VERSION VERSION_LESS 3.16)
    file(WRITE "${WORK_DIR}/root/bin/python3"
         "#!/bin/sh\nexec '${PYTHON}' '${new_dir}/new.py' \"$@\"\n")
    execute_process(COMMAND chmod +x "${WORK_DIR}/root/bin/python3")
    run_configure("${MODE} Python_ROOT_DIR" ${MODE}_root ${mode_args}
                  -DPython_FIND_VIRTUALENV=STANDARD)
    run_configure("${MODE} Python_ROOT_DIR (changed)" ${MODE}_root
                  "-DPython_ROOT_DIR=${WORK_DIR}/root" -DEXPECTED_VERSION=3.99)

    # This is also true after the user removes a request for an interpreter
    run_configure("${MODE} PYTHON_EXECUTABLE (to remove)" ${MODE}_removed ${mode_args}
                  "-DPYTHON_EXECUTABLE=${venv_python}" -DPython_FIND_VIRTUALENV=STANDARD)
    run_configure("${MODE} PYTHON_EXECUTABLE (removed)" ${MODE}_removed -UPYTHON_EXECUTABLE)
    run_configure("${MODE} PYTHON_EXECUTABLE (removed, Python_ROOT_DIR)" ${MODE}_removed
                  "-DPython_ROOT_DIR=${WORK_DIR}/root" -DEXPECTED_VERSION=3.99)
  endif()

  set(ENV{VIRTUAL_ENV} "${WORK_DIR}/venv")
  run_configure(
    "${MODE} PYBIND11_PYTHON_VERSION (changed)" ${MODE}_version
    "-DPYBIND11_PYTHON_VERSION=${full_version}" -DPython_FIND_VIRTUALENV=ONLY
    "-DEXPECTED_DIR=${venv_dir}")
endif()
