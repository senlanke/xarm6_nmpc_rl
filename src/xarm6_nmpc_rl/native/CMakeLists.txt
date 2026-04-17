cmake_minimum_required(VERSION 3.16)
project(xarm6_nmpc_rl_cpp_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

execute_process(
    COMMAND python -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_CMAKE_RESULT
)
if (NOT PYBIND11_CMAKE_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to query pybind11 cmake dir from python environment")
endif()
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")

set(PYBIND11_FINDPYTHON OFF)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(xarm6_nmpc_rl_cpp_core xarm6_nmpc_rl_cpp_core.cpp)
target_compile_options(xarm6_nmpc_rl_cpp_core PRIVATE -O3 -DNDEBUG)
