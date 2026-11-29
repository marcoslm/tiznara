cmake_minimum_required(VERSION 3.14)
project(TiznaraStories15M C CXX)

# Una sola ruta CPU para regenerar los fixtures sin depender de la GPU ni de
# las extensiones detectadas al compilar. Se preservan los tipos del GGUF.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(option IN ITEMS GGML_NATIVE GGML_SSE42 GGML_AVX GGML_AVX2 GGML_FMA
        GGML_F16C GGML_BMI2 GGML_CPU_REPACK GGML_LLAMAFILE GGML_BLAS GGML_OPENMP)
    set(${option} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_IS_DEV OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_SOURCE}" llama.cpp EXCLUDE_FROM_ALL)
add_executable(stories15m_reference export.c)
target_link_libraries(stories15m_reference PRIVATE llama ggml)
set_target_properties(stories15m_reference PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
