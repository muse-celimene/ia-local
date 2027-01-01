cmake_minimum_required(VERSION 3.22)
project(ia_local_v1)

# Moteur ia-local v1 : pack Q4 mmap, kernel SDOT NEON (dotprod
# detecte au runtime par HWCAP, jamais suppose a la compilation),
# tokenizer BPE maison. Aucune dependance, aucun reseau.
add_library(ialocal SHARED
    jni.cpp
    model.cpp
    tokenizer.cpp)

target_compile_features(ialocal PRIVATE cxx_std_17)
# -O3 sans -march : le chemin dotprod est garde par HWCAP et
# l'attribut target("+dotprod") de la seule fonction concernee.
target_compile_options(ialocal PRIVATE -O3 -Wall -Wextra)

target_link_libraries(ialocal log)
