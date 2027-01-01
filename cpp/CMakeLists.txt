cmake_minimum_required(VERSION 3.22)
project(ia_local_bench)

add_library(bench SHARED bench.cpp)

target_compile_features(bench PRIVATE cxx_std_17)
target_compile_options(bench PRIVATE -O3 -Wall -Wextra)

# ------------------------------------------------------------------
# Shaders : compiles au build par le glslc du NDK Android.
#
# La v0.2.1 embarquait du SPIR-V assemble a la main ; ses OpPhi de
# boucle etaient mal encodes et le pilote Adreno plantait dans
# vkCreateComputePipelines au lieu de renvoyer une erreur. On ne
# refait plus ca : les sources .comp sont compilees par glslc
# (shader-tools du NDK, deja l'outil du build, aucun domaine nouveau)
# en SPIR-V Vulkan 1.0, converties en header genere.
#
# Fallback lisible : -DIA_LOCAL_USE_EMBEDDED_SPV=ON utilise le
# SPIR-V embarque corrige de shaders_spv.h. Par defaut, si glslc est
# introuvable, le build echoue proprement avec le chemin attendu,
# plutot que de retomber silencieusement sur l'embarque.
# ------------------------------------------------------------------
option(IA_LOCAL_USE_EMBEDDED_SPV
       "Utiliser le SPIR-V embarque corrige au lieu de glslc" OFF)

if(IA_LOCAL_USE_EMBEDDED_SPV)
    message(WARNING
        "ia-local : SPIR-V embarque (fallback) au lieu de glslc")
else()
    # Chemin standard documente du NDK :
    #   $NDK/shader-tools/<host-tag>/glslc
    # (host-tag : linux-x86_64, darwin-x86_64, windows-x86_64...).
    set(_glslc_candidates "")
    foreach(_root IN ITEMS
            "${CMAKE_ANDROID_NDK}" "${ANDROID_NDK}"
            "$ENV{ANDROID_NDK_HOME}" "$ENV{ANDROID_NDK_ROOT}"
            "$ENV{ANDROID_NDK}")
        if(_root)
            file(GLOB _found "${_root}/shader-tools/*/glslc"
                             "${_root}/shader-tools/*/glslc.exe")
            list(APPEND _glslc_candidates ${_found})
        endif()
    endforeach()
    # Derive aussi du compilateur : $NDK/toolchains/llvm/prebuilt/
    # <host-tag>/bin/clang++ -> remonter a la racine du NDK.
    get_filename_component(_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    file(GLOB _found
         "${_compiler_dir}/../../../../shader-tools/*/glslc"
         "${_compiler_dir}/../../../../shader-tools/*/glslc.exe")
    list(APPEND _glslc_candidates ${_found})

    find_program(IA_LOCAL_GLSLC NAMES glslc
                 HINTS ${_glslc_candidates} NO_DEFAULT_PATH)
    if(NOT IA_LOCAL_GLSLC AND _glslc_candidates)
        list(GET _glslc_candidates 0 IA_LOCAL_GLSLC)
    endif()
    if(NOT IA_LOCAL_GLSLC)
        # Dernier recours : un glslc systeme (build hote), jamais un
        # telechargement.
        find_program(IA_LOCAL_GLSLC NAMES glslc)
    endif()
    if(NOT IA_LOCAL_GLSLC)
        message(FATAL_ERROR
            "glslc introuvable. Attendu dans le NDK Android : "
            "<NDK>/shader-tools/<host-tag>/glslc "
            "(CMAKE_ANDROID_NDK='${CMAKE_ANDROID_NDK}'). "
            "Fallback explicite possible : "
            "-DIA_LOCAL_USE_EMBEDDED_SPV=ON")
    endif()
    message(STATUS "ia-local : glslc = ${IA_LOCAL_GLSLC}")

    set(_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/spv")
    set(_spv_outputs "")
    foreach(_shader IN ITEMS matvec matmul trivial matvec_coal matvec_coal4 matvec_q4
                             matvec_coal4_split matvec_q4_split matvec_reduce)
        add_custom_command(
            OUTPUT "${_spv_dir}/${_shader}.spv"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_spv_dir}"
            COMMAND "${IA_LOCAL_GLSLC}" --target-env=vulkan1.0 -O
                    -fshader-stage=compute
                    "${CMAKE_CURRENT_SOURCE_DIR}/${_shader}.comp"
                    -o "${_spv_dir}/${_shader}.spv"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${_shader}.comp"
            COMMENT "glslc ${_shader}.comp -> SPIR-V Vulkan 1.0"
            VERBATIM)
        list(APPEND _spv_outputs "${_spv_dir}/${_shader}.spv")
    endforeach()

    set(_spv_header "${_spv_dir}/shaders_spv_generated.h")
    add_custom_command(
        OUTPUT "${_spv_header}"
        COMMAND "${CMAKE_COMMAND}"
                "-DOUTPUT=${_spv_header}"
                "-DMATVEC=${_spv_dir}/matvec.spv"
                "-DMATMUL=${_spv_dir}/matmul.spv"
                "-DTRIVIAL=${_spv_dir}/trivial.spv"
                "-DMATVEC_COAL=${_spv_dir}/matvec_coal.spv"
                "-DMATVEC_COAL4=${_spv_dir}/matvec_coal4.spv"
                "-DMATVEC_Q4=${_spv_dir}/matvec_q4.spv"
                "-DMATVEC_COAL4_SPLIT=${_spv_dir}/matvec_coal4_split.spv"
                "-DMATVEC_Q4_SPLIT=${_spv_dir}/matvec_q4_split.spv"
                "-DMATVEC_REDUCE=${_spv_dir}/matvec_reduce.spv"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        DEPENDS ${_spv_outputs}
                "${CMAKE_CURRENT_SOURCE_DIR}/spv_to_header.cmake"
        COMMENT "SPIR-V -> shaders_spv_generated.h"
        VERBATIM)
    add_custom_target(ia_local_shaders DEPENDS "${_spv_header}")
    add_dependencies(bench ia_local_shaders)
    target_include_directories(bench PRIVATE "${_spv_dir}")
    target_compile_definitions(bench PRIVATE IA_LOCAL_GENERATED_SPV=1)
endif()

# log : journal Android. dl : dlopen("libvulkan.so"/"libOpenCL.so")
# a l'execution (aucun lien direct).
target_link_libraries(bench log dl)
