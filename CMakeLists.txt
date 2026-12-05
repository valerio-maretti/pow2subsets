cmake_minimum_required(VERSION 3.18...3.31)
project(pow2subsets LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---- core: plain C++ library, no Python
add_library(pow2subsets_core STATIC cpp/src/core.cpp)
target_include_directories(pow2subsets_core PUBLIC cpp/include)
set_target_properties(pow2subsets_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(pow2subsets_core PRIVATE /W4)
else()
  target_compile_options(pow2subsets_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

# ---- Python extension (built by scikit-build-core, or with -DPOW2SUBSETS_PYTHON=ON)
if(SKBUILD)
  set(_python_default ON)
else()
  set(_python_default OFF)
endif()
option(POW2SUBSETS_PYTHON "Build the Python extension" ${_python_default})
if(POW2SUBSETS_PYTHON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_core NB_STATIC cpp/src/bindings.cpp)
  target_link_libraries(_core PRIVATE pow2subsets_core)
  install(TARGETS _core LIBRARY DESTINATION pow2subsets)
endif()
