cmake_minimum_required(VERSION 3.22)
project(ia_local_bench)

add_library(bench SHARED bench.cpp)

target_compile_features(bench PRIVATE cxx_std_17)
target_compile_options(bench PRIVATE -O3 -Wall -Wextra)

# log : journal Android. dl : dlopen("libvulkan.so"/"libOpenCL.so")
# a l'execution (aucun lien direct, SPIR-V precompile embarque
# dans shaders_spv.h : aucun outil shader requis au build).
target_link_libraries(bench log dl)
