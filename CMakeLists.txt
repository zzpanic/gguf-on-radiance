cmake_minimum_required(VERSION 3.21)
project(coder_gguf_plugins LANGUAGES CXX)
set(CMAKE_HIP_STANDARD 17)
enable_language(HIP)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(radiance REQUIRED)
# The old -DQ4G_* switch names, from before the rename to g4r, still work (plugins/g4r_flags.h).
add_compile_options(-include ${CMAKE_CURRENT_SOURCE_DIR}/plugins/g4r_flags.h)

# See exports.map. Every plugin here goes through this.
function(g4r_local_symbols target)
  target_link_options(${target} PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
endfunction()

rad_add_plugin(ggufimport quantizers
  SOURCES
    plugins/ggufimport/ggufimport.cpp
    vendor/libquant/lq_ggml_planes.cpp
    vendor/libquant/lq_ggml_tables.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libquant ${CMAKE_CURRENT_SOURCE_DIR}/plugins/ggufimport
)

# P2: Radiance 2.9.0's qwen4exp_fp8, serving a GGUF's own blocks. The local arch/ directory comes
# first, so <arch/rad_block_{gdn,moe}_q.h> are the changed copies; their quoted siblings come from
# the SDK's include/radiance/arch.
rad_add_plugin(qwen4exp_gguf architectures
  SOURCES
    plugins/qwen4exp_gguf/qwen4exp_gguf.cpp
    vendor/libquant/lq_ggml_planes.cpp
    vendor/libquant/lq_ggml_tables.cpp
  INCLUDES
    vendor/libquant)
target_compile_definitions(qwen4exp_gguf PRIVATE RAD_ARCH_HAVE_GGML=1)
target_include_directories(qwen4exp_gguf BEFORE PRIVATE
  plugins/qwen4exp_gguf
  ${RADIANCE_INCLUDE_DIR}/arch)

# NemoChonk-Nano: Radiance 2.11.0's mistrallarge5 with the trunk's routed experts as GGUF blocks. The shared blocks (arch/common) are
# the SDK's own.
rad_add_plugin(nemochonk_gguf architectures
  SOURCES
    plugins/nemochonk_gguf/nemochonk_gguf.cpp
    vendor/libquant/lq_ggml_planes.cpp
    vendor/libquant/lq_ggml_tables.cpp
  INCLUDES
    vendor/libquant)
target_compile_definitions(nemochonk_gguf PRIVATE RAD_ARCH_HAVE_GGML=1)
target_include_directories(nemochonk_gguf BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/plugins/nemochonk_gguf)
g4r_local_symbols(nemochonk_gguf)

# Hy4.1-flash: Radiance 2.13.0's hyv4flash with GGUF blocks in its dense layers, experts and output layer. The shared blocks are the SDK's own.
rad_add_plugin(hyv4flash_gguf architectures
  SOURCES
    plugins/hyv4flash_gguf/hyv4flash_gguf.cpp
    vendor/libquant/lq_ggml_planes.cpp
    vendor/libquant/lq_ggml_tables.cpp
  INCLUDES
    vendor/libquant)
target_compile_definitions(hyv4flash_gguf PRIVATE RAD_ARCH_HAVE_GGML=1)
target_include_directories(hyv4flash_gguf BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/plugins/hyv4flash_gguf)
g4r_local_symbols(hyv4flash_gguf)

g4r_local_symbols(ggufimport)
g4r_local_symbols(qwen4exp_gguf)

set(G4R_LIBQUANT ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libquant)
rad_add_plugin(g4r_kernels kernels
  SOURCES plugins/g4r_kernels/g4r_plugin.cpp plugins/g4r_kernels/g4r_layout.cpp
          ${G4R_LIBQUANT}/lq_ggml_planes.cpp ${G4R_LIBQUANT}/lq_ggml_tables.cpp
  HIP_SOURCES plugins/g4r_kernels/g4r_kernels.hip plugins/g4r_kernels/g4r_wmma.hip
              plugins/g4r_kernels/g4r_hc.hip plugins/g4r_kernels/g4r_ple_conv.hip
              plugins/g4r_kernels/g4r_inject.hip plugins/g4r_kernels/g4r_gdn_ru.hip
  INCLUDES ${G4R_LIBQUANT} ${CMAKE_CURRENT_SOURCE_DIR}/plugins/g4r_kernels
  GPU_TARGETS gfx1201)
# -DG4R_FMA in the flags builds the kernels with fused multiply-add (-ffp-contract=fast) to size what
# the exact (unfused, llama.cpp-rounded) arithmetic costs. NOT the same bits; a sizing build only.
if(CMAKE_HIP_FLAGS MATCHES "(G4R|Q4G)_FMA")
  target_compile_options(g4r_kernels PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=fast>)
else()
  target_compile_options(g4r_kernels PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>)
endif()
g4r_local_symbols(g4r_kernels)

# Test only: not for a server's RADIANCE_HOME.
rad_add_plugin(g4r_ref kernels
  SOURCES plugins/g4r_ref/g4r_ref.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/plugins/g4r_kernels)
g4r_local_symbols(g4r_ref)
target_link_options(g4r_kernels PRIVATE -Wl,--no-undefined)
set_target_properties(g4r_ref PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/ref_home/kernels)
find_package(OpenMP REQUIRED)
target_link_libraries(g4r_ref PRIVATE OpenMP::OpenMP_CXX)
