# Use the libraries of the Python environment that will load this extension.
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import pathlib, torch; print(pathlib.Path(torch.__file__).parent.as_posix()); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
    OUTPUT_VARIABLE torch_info OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" torch_info "${torch_info}")
list(GET torch_info 0 torch_dir)
list(GET torch_info 1 torch_abi)

add_library(ilu_w4a16 SHARED csrc/binding.cpp)
target_compile_features(ilu_w4a16 PRIVATE cxx_std_17)
target_include_directories(ilu_w4a16 SYSTEM PRIVATE "${torch_dir}/include")
if(MSVC)
    target_compile_options(ilu_w4a16 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
else()
    target_compile_definitions(ilu_w4a16 PRIVATE _GLIBCXX_USE_CXX11_ABI=${torch_abi})
endif()
foreach(lib IN ITEMS torch_cpu torch_cuda c10_cuda c10)
    find_library(ilu_${lib} NAMES ${lib} PATHS "${torch_dir}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)
    target_link_libraries(ilu_w4a16 PRIVATE "${ilu_${lib}}")
endforeach()

if(ILU_BACKEND STREQUAL "corex")
    set(kernel "${CMAKE_CURRENT_SOURCE_DIR}/csrc/w4a16_gemm.cu")
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/w4a16_gemm.o")
    add_custom_command(OUTPUT "${obj}"
        COMMAND "${corex_compiler}" -x ivcore "--cuda-path=${COREX_HOME}"
                "--cuda-gpu-arch=${COREX_ARCH}" "-I${COREX_HOME}/include"
                -std=c++17 -O3 -fPIC -c "${kernel}" -o "${obj}"
        DEPENDS "${kernel}" csrc/launch.h VERBATIM)
    target_sources(ilu_w4a16 PRIVATE "${obj}")
    target_include_directories(ilu_w4a16 SYSTEM PRIVATE "${COREX_HOME}/include")
    target_link_libraries(ilu_w4a16 PRIVATE "${corex_runtime}")
else()
    target_sources(ilu_w4a16 PRIVATE csrc/w4a16_gemm.cu)
    target_include_directories(ilu_w4a16 SYSTEM PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_compile_definitions(ilu_w4a16 PRIVATE ILU_USE_WMMA)
    set_target_properties(ilu_w4a16 PROPERTIES CUDA_STANDARD 17 CUDA_RUNTIME_LIBRARY Shared)
endif()

if(BUILD_TESTING)
    add_test(NAME w4a16_${ILU_BACKEND}
        COMMAND "${Python3_EXECUTABLE}" -m tests.test_correctness --library "$<TARGET_FILE:ilu_w4a16>"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
