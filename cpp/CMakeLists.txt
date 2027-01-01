cmake_minimum_required(VERSION 3.22)
project(ia_local_bench)

add_library(bench SHARED bench.cpp)

target_compile_features(bench PRIVATE cxx_std_17)
target_compile_options(bench PRIVATE -O3 -Wall -Wextra)

# log : journal Android. dl : dlopen("libOpenCL.so") a l'execution
# (aucun lien direct a OpenCL, absent du NDK).
target_link_libraries(bench log dl)
