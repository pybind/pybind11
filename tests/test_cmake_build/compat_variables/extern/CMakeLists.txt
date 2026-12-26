if(DEFINED NESTED_EXECUTABLE)
  set(PYTHON_EXECUTABLE "${NESTED_EXECUTABLE}")
endif()

if(DEFINED pybind11_SOURCE_DIR)
  add_subdirectory("${pybind11_SOURCE_DIR}" pybind11)
else()
  find_package(pybind11 CONFIG REQUIRED)
endif()
