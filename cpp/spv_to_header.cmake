# Convertit des binaires SPIR-V (.spv, produits par glslc) en header C++.
# Usage : cmake -DOUTPUT=... -DMATVEC=... -DMATMUL=... -DTRIVIAL=...
#         -DMATVEC_COAL=... -DMATVEC_COAL4=... -DMATVEC_Q4=...
#         -DMATVEC_COAL4_SPLIT=... -DMATVEC_Q4_SPLIT=...
#         -DMATVEC_REDUCE=... -P spv_to_header.cmake
# Echec propre si un fichier est absent, tronque ou n'a pas le magic
# SPIR-V : mieux vaut un build rouge qu'un shader invalide sur l'appareil.

function(spv_array input array_name out_var)
    if(NOT EXISTS "${input}")
        message(FATAL_ERROR "SPIR-V introuvable : ${input}")
    endif()
    file(READ "${input}" hex HEX)
    string(LENGTH "${hex}" hex_len)
    math(EXPR byte_len "${hex_len} / 2")
    math(EXPR rem "${byte_len} % 4")
    if(byte_len LESS 20 OR rem)
        message(FATAL_ERROR "SPIR-V tronque (${byte_len} o) : ${input}")
    endif()
    # Magic 0x07230203 en little-endian.
    string(SUBSTRING "${hex}" 0 8 magic)
    if(NOT magic STREQUAL "03022307")
        message(FATAL_ERROR "Magic SPIR-V absent (${magic}) : ${input}")
    endif()
    set(text "static const uint32_t ${array_name}[] = {\n")
    set(col 0)
    math(EXPR last "${byte_len} - 4")
    foreach(off RANGE 0 ${last} 4)
        math(EXPR h "${off} * 2")
        string(SUBSTRING "${hex}" ${h} 8 w)
        string(SUBSTRING "${w}" 0 2 b0)
        string(SUBSTRING "${w}" 2 2 b1)
        string(SUBSTRING "${w}" 4 2 b2)
        string(SUBSTRING "${w}" 6 2 b3)
        if(col EQUAL 0)
            string(APPEND text "    ")
        endif()
        string(APPEND text "0x${b3}${b2}${b1}${b0}u, ")
        math(EXPR col "${col} + 1")
        if(col EQUAL 6)
            string(APPEND text "\n")
            set(col 0)
        endif()
    endforeach()
    string(APPEND text "\n};\n")
    string(APPEND text
        "static const size_t ${array_name}Size = sizeof(${array_name});\n")
    set(${out_var} "${text}" PARENT_SCOPE)
endfunction()

spv_array("${MATVEC}" kMatvecSpv matvec_text)
spv_array("${MATMUL}" kMatmulSpv matmul_text)
spv_array("${TRIVIAL}" kTrivialSpv trivial_text)
spv_array("${MATVEC_COAL}" kMatvecCoalSpv matvec_coal_text)
spv_array("${MATVEC_COAL4}" kMatvecCoal4Spv matvec_coal4_text)
spv_array("${MATVEC_Q4}" kMatvecQ4Spv matvec_q4_text)
spv_array("${MATVEC_COAL4_SPLIT}" kMatvecCoal4SplitSpv matvec_coal4_split_text)
spv_array("${MATVEC_Q4_SPLIT}" kMatvecQ4SplitSpv matvec_q4_split_text)
spv_array("${MATVEC_REDUCE}" kMatvecReduceSpv matvec_reduce_text)

file(WRITE "${OUTPUT}"
"// GENERE AU BUILD par glslc (NDK Android) depuis matvec.comp,\n"
"// matmul.comp, trivial.comp. Ne pas editer : voir CMakeLists.txt.\n"
"#pragma once\n#include <cstdint>\n#include <cstddef>\n"
"${matvec_text}${matmul_text}${trivial_text}"
"${matvec_coal_text}${matvec_coal4_text}${matvec_q4_text}"
"${matvec_coal4_split_text}${matvec_q4_split_text}${matvec_reduce_text}")
