cmake_minimum_required(VERSION 3.15)
project(dim_nn)

# Training is many times slower without optimization, so make that the default
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    # Without this, MSVC's older lambda handling rejects the lambdas in dim_nn.cpp
    add_compile_options(/permissive-)
endif()

add_executable(dim_nn dim_nn.cpp mm.h cifar10.h cifar10.cpp)

# GCC's standard library uses Intel's TBB for std::execution::par. Without it everything runs on one thread.
if(NOT MSVC)
    find_package(TBB QUIET)
    if(TBB_FOUND)
        target_link_libraries(dim_nn PRIVATE TBB::tbb)
    endif()
endif()
