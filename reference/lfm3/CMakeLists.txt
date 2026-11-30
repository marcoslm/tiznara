cmake_minimum_required(VERSION 3.14)
project(TiznaraLfm3 C CXX)

# Misma ruta CPU x64 de referencia que Stories15M: sin recodificar pesos,
# sin SIMD opcional y sin backends auxiliares.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(option IN ITEMS GGML_NATIVE GGML_SSE42 GGML_AVX GGML_AVX2 GGML_FMA
        GGML_F16C GGML_BMI2 GGML_CPU_REPACK GGML_LLAMAFILE GGML_BLAS GGML_OPENMP)
    set(${option} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_IS_DEV OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_SOURCE}" llama.cpp EXCLUDE_FROM_ALL)
add_executable(lfm3_reference export.cpp)
target_link_libraries(lfm3_reference PRIVATE llama ggml)
target_compile_features(lfm3_reference PRIVATE cxx_std_17)
