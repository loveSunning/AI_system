set(kernel "${CMAKE_CURRENT_SOURCE_DIR}/csrc/add_rms.cu")
if(ILU_BACKEND STREQUAL "corex")
    set(library "${CMAKE_CURRENT_BINARY_DIR}/libilu_add_rms.so")
    get_filename_component(runtime_dir "${corex_runtime}" DIRECTORY)
    add_custom_command(OUTPUT "${library}"
        COMMAND "${corex_compiler}" -x ivcore "--cuda-path=${COREX_HOME}"
                "--cuda-gpu-arch=${COREX_ARCH}" "-I${COREX_HOME}/include"
                -std=c++17 -O3 -fPIC -shared "${kernel}" -x none
                "${corex_runtime}" "-Wl,-rpath,${runtime_dir}" -o "${library}"
        DEPENDS "${kernel}" VERBATIM)
    add_custom_target(ilu_add_rms ALL DEPENDS "${library}")
else()
    add_library(ilu_add_rms SHARED "${kernel}")
    set_target_properties(ilu_add_rms PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(MSVC)
        set_property(TARGET ilu_add_rms PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
    set(library "$<TARGET_FILE:ilu_add_rms>")
endif()

if(BUILD_TESTING)
    add_test(NAME add_rms_${ILU_BACKEND}
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check.py"
                --library "${library}")
endif()
