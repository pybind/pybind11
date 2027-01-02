add_custom_target(test_cmake_build)

function(pybind11_add_build_test name)
  cmake_parse_arguments(ARG "INSTALL" "" "" ${ARGN})

  set(build_options "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")

  list(APPEND build_options "-DPYBIND11_FINDPYTHON=${PYBIND11_FINDPYTHON}")
  if(PYBIND11_FINDPYTHON)
    if(DEFINED Python_ROOT_DIR)
      list(APPEND build_options "-DPython_ROOT_DIR=${Python_ROOT_DIR}")
    endif()

    list(APPEND build_options "-DPython_EXECUTABLE=${Python_EXECUTABLE}")
  else()
    list(APPEND build_options "-DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}")
  endif()

  if(DEFINED CMAKE_CXX_STANDARD)
    list(APPEND build_options "-DCMAKE_CXX_STANDARD=${CMAKE_CXX_STANDARD}")
  endif()

  # Forward option-driven defines so the nested projects can verify they propagate
  # through the pybind11_headers usage requirements.
  foreach(opt IN ITEMS PYBIND11_DISABLE_HANDLE_TYPE_NAME_DEFAULT_IMPLEMENTATION
                       PYBIND11_SIMPLE_GIL_MANAGEMENT PYBIND11_STABLE_ABI PYBIND11_ABI3T)
    if(${opt})
      list(APPEND build_options "-D${opt}=ON")
    endif()
  endforeach()

  if(NOT ARG_INSTALL)
    list(APPEND build_options "-Dpybind11_SOURCE_DIR=${pybind11_SOURCE_DIR}")
  else()
    list(APPEND build_options "-DCMAKE_PREFIX_PATH=${pybind11_BINARY_DIR}/mock_install")
  endif()

  add_custom_target(
    test_build_${name}
    ${CMAKE_CTEST_COMMAND}
    --build-and-test
    "${CMAKE_CURRENT_SOURCE_DIR}/${name}"
    "${CMAKE_CURRENT_BINARY_DIR}/${name}"
    --build-config
    Release
    --build-noclean
    --build-generator
    ${CMAKE_GENERATOR}
    $<$<BOOL:${CMAKE_GENERATOR_PLATFORM}>:--build-generator-platform>
    ${CMAKE_GENERATOR_PLATFORM}
    --build-makeprogram
    ${CMAKE_MAKE_PROGRAM}
    --build-target
    check_${name}
    --build-options
    ${build_options})
  if(ARG_INSTALL)
    add_dependencies(test_build_${name} mock_install)
  endif()
  add_dependencies(test_cmake_build test_build_${name})
endfunction()

possibly_uninitialized(PYTHON_MODULE_EXTENSION Python_INTERPRETER_ID)

pybind11_add_build_test(subdirectory_function)
pybind11_add_build_test(subdirectory_system_headers)
pybind11_add_build_test(subdirectory_target)
pybind11_add_build_test(subdirectory_precompile)
if("${PYTHON_MODULE_EXTENSION}" MATCHES "pypy"
   OR "${Python_INTERPRETER_ID}" STREQUAL "PyPy"
   OR "${PYTHON_MODULE_EXTENSION}" MATCHES "graalpy"
   OR PYBIND11_STABLE_ABI)
  message(STATUS "Skipping embed test on PyPy, GraalPy, or under the stable ABI")
else()
  pybind11_add_build_test(subdirectory_embed)
endif()
if(PYBIND11_STABLE_ABI
   AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.26
   AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "Win32")
  pybind11_add_build_test(subdirectory_stable_abi)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    pybind11_add_build_test(subdirectory_stable_abi_android)
  endif()
endif()

if(PYBIND11_INSTALL)
  add_custom_target(
    mock_install ${CMAKE_COMMAND} "-DCMAKE_INSTALL_PREFIX=${pybind11_BINARY_DIR}/mock_install" -P
                 "${pybind11_BINARY_DIR}/cmake_install.cmake")

  if(NOT "${PYTHON_MODULE_EXTENSION}" MATCHES "graalpy")
    pybind11_add_build_test(installed_function INSTALL)
  endif()
  pybind11_add_build_test(installed_target INSTALL)
  pybind11_add_build_test(installed_precompile INSTALL)
  if(NOT
     ("${PYTHON_MODULE_EXTENSION}" MATCHES "pypy"
      OR "${Python_INTERPRETER_ID}" STREQUAL "PyPy"
      OR "${PYTHON_MODULE_EXTENSION}" MATCHES "graalpy"
      OR PYBIND11_STABLE_ABI))
    pybind11_add_build_test(installed_embed INSTALL)
  endif()

  add_custom_target(
    test_build_pkgconfig_prefix
    ${CMAKE_COMMAND}
    "-DSOURCE_DIR=${pybind11_SOURCE_DIR}"
    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/pkgconfig_prefix"
    "-DGENERATOR=${CMAKE_GENERATOR}"
    "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
    "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    "-DGENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
    "-DGENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
    "-DTOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}"
    -P
    "${CMAKE_CURRENT_SOURCE_DIR}/pkgconfig_prefix.cmake"
    VERBATIM)
  add_dependencies(test_cmake_build test_build_pkgconfig_prefix)
endif()

set(_compat_modes subdirectory)
if(PYBIND11_INSTALL)
  list(APPEND _compat_modes installed)
endif()
foreach(_mode IN LISTS _compat_modes)
  add_custom_target(
    test_build_compat_variables_${_mode}
    ${CMAKE_COMMAND}
    "-DMODE=${_mode}"
    "-DSOURCE_DIR=${pybind11_SOURCE_DIR}"
    "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/compat_variables_${_mode}"
    "-DINSTALL_DIR=${pybind11_BINARY_DIR}/mock_install"
    "-DPYTHON=${PYTHON_EXECUTABLE}"
    "-DGENERATOR=${CMAKE_GENERATOR}"
    "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
    "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    "-DGENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
    "-DGENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
    "-DTOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}"
    -P
    "${CMAKE_CURRENT_SOURCE_DIR}/compat_variables.cmake"
    VERBATIM)
  add_dependencies(test_cmake_build test_build_compat_variables_${_mode})
endforeach()
if(PYBIND11_INSTALL)
  add_dependencies(test_build_compat_variables_installed mock_install)
endif()

add_dependencies(check test_cmake_build)

add_subdirectory(subdirectory_target EXCLUDE_FROM_ALL)
add_subdirectory(subdirectory_embed EXCLUDE_FROM_ALL)
