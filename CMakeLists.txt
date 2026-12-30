cmake_minimum_required(VERSION 3.15)
project(dim_nn)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    # Without this, MSVC's older lambda handling rejects the lambdas in dim_nn.cpp
    add_compile_options(/permissive-)
endif()

add_executable(dim_nn dim_nn.cpp mm.h cifar10.h cifar10.cpp)
