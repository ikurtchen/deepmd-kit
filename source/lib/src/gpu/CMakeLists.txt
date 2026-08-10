if(USE_CUDA_TOOLKIT)
  # required cmake version 3.25: CMAKE_CUDA_ARCHITECTURES all,
  # RUN_OUTPUT_STDOUT_VARIABLE
  cmake_minimum_required(VERSION 3.25.2)
  # project name
  project(deepmd_op_cuda)
  set(GPU_LIB_NAME deepmd_op_cuda)

  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # CUDA 12.9 and 13.x CCCL fail to compile CUB/Thrust with -arch=all.
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9" AND CUDAToolkit_VERSION
                                                            VERSION_LESS "14.0")
      set(CMAKE_CUDA_ARCHITECTURES all-major)
    else()
      set(CMAKE_CUDA_ARCHITECTURES all)
    endif()
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 11)

  # take dynamic open cudart library replace of static one so it's not required
  # when using CPUs
  add_subdirectory(cudart)

  # nvcc -o libdeepmd_op_cuda.so -I/usr/local/cub-1.8.0 -rdc=true
  # -DHIGH_PREC=true -gencode arch=compute_61,code=sm_61 -shared -Xcompiler
  # -fPIC deepmd_op.cu -L/usr/local/cuda/lib64 -lcudadevrt very important here!
  # Include path to cub. for searching device compute capability,
  # https://developer.nvidia.com/cuda-gpus

  # cub has been included in CUDA Toolkit 11, we do not need to include it any
  # more see https://github.com/NVIDIA/cub
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "11")
    include(FetchContent)
    FetchContent_Declare(
      cub_download
      GIT_REPOSITORY https://github.com/NVIDIA/cub
      GIT_TAG b229817e3963fc942c7cc2c61715a6b2b2c49bed)
    FetchContent_GetProperties(cub_download)
    if(NOT cub_download_POPULATED)
      FetchContent_Populate(cub_download)
      set(CUB_SOURCE_ROOT ${cub_download_SOURCE_DIR})
    endif()
    include_directories(${CUB_SOURCE_ROOT})
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "9")
    message(FATAL_ERROR "CUDA version must be >= 9.0")
  endif()

  # NVCC compilation errors with gcc-14 and c++11 Cases in other repos:
  # https://gitlab.archlinux.org/archlinux/packaging/packages/cuda/-/issues/12
  if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "14")
    set_if_higher(CMAKE_CUDA_STANDARD 14)
  endif()

  # CUDA 13.0+ requires C++17
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
    set_if_higher(CMAKE_CUDA_STANDARD 17)
    message(
      STATUS
        "CUDA ${CMAKE_CUDA_COMPILER_VERSION} detected, setting C++ standard to 17"
    )
  endif()

  message(STATUS "NVCC version is " ${CMAKE_CUDA_COMPILER_VERSION})

  # arch will be configured by CMAKE_CUDA_ARCHITECTURES
  set(CMAKE_CUDA_FLAGS
      "${CMAKE_CUDA_FLAGS} -DCUB_IGNORE_DEPRECATED_CPP_DIALECT -DCUB_IGNORE_DEPRECATED_CPP_DIALECT"
  )

  file(GLOB SOURCE_FILES "*.cu")

elseif(USE_ROCM_TOOLKIT)

  # required cmake version
  cmake_minimum_required(VERSION 3.25.2)
  # project name
  project(deepmd_op_rocm)
  enable_language(HIP)
  set(GPU_LIB_NAME deepmd_op_rocm)
  set(CMAKE_LINK_WHAT_YOU_USE TRUE)

  # set c++ version c++11
  set(CMAKE_CXX_STANDARD 14)
  set(CMAKE_HIP_STANDARD 14)
  add_definitions("-DCUB_IGNORE_DEPRECATED_CPP_DIALECT")

  message(STATUS "HIP major version is " ${hip_VERSION_MAJOR})

  set(CMAKE_HIP_FLAGS "-fno-gpu-rdc ${CMAKE_HIP_FLAGS}"
  )# --amdgpu-target=gfx906
  if(hip_VERSION VERSION_LESS 3.5.1)
    set(CMAKE_HIP_FLAGS "-hc ${CMAKE_HIP_FLAGS}")
  endif()

  file(GLOB SOURCE_FILES "*.cu")

  set_source_files_properties(${SOURCE_FILES} PROPERTIES LANGUAGE HIP)
endif()

function(create_gpu_lib _suffix)
  set(GPU_LIB_NAME_SUFFIX ${GPU_LIB_NAME}${_suffix})
  add_library(${GPU_LIB_NAME_SUFFIX} SHARED ${SOURCE_FILES})

  if(USE_CUDA_TOOLKIT)
    target_link_libraries(${GPU_LIB_NAME_SUFFIX} PRIVATE deepmd_dyn_cudart)

  elseif(USE_ROCM_TOOLKIT)
    # -fpic
    set_property(TARGET ${GPU_LIB_NAME_SUFFIX}
                 PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(${GPU_LIB_NAME_SUFFIX} PRIVATE hip::hipcub)
  endif()

  target_include_directories(
    ${GPU_LIB_NAME_SUFFIX}
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include/>
           $<INSTALL_INTERFACE:include>)
  target_precompile_headers(${GPU_LIB_NAME_SUFFIX} PUBLIC [["device.h"]])
  if(APPLE)
    set_target_properties(${GPU_LIB_NAME_SUFFIX} PROPERTIES INSTALL_RPATH
                                                            @loader_path)
  else()
    set_target_properties(${GPU_LIB_NAME_SUFFIX} PROPERTIES INSTALL_RPATH
                                                            "$ORIGIN")
  endif()

  if(BUILD_CPP_IF AND NOT BUILD_PY_IF)
    install(
      TARGETS ${GPU_LIB_NAME_SUFFIX}
      EXPORT ${CMAKE_PROJECT_NAME}Targets
      DESTINATION lib/)
  endif(BUILD_CPP_IF AND NOT BUILD_PY_IF)
  if(BUILD_PY_IF)
    install(TARGETS ${GPU_LIB_NAME_SUFFIX} DESTINATION deepmd/lib/)
  endif(BUILD_PY_IF)
endfunction()

remove_definitions(-D_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI})
if(NOT DEEPMD_USE_SYCL)
  create_gpu_lib("")
  target_compile_definitions(
    ${GPU_LIB_NAME}
    PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}>"
           "$<$<COMPILE_LANGUAGE:CUDA>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}>"
           "$<$<COMPILE_LANGUAGE:HIP>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}>")
  if(DEEPMD_BUILD_COMPAT_CXXABI)
    create_gpu_lib("_compat_cxxabi")
    target_compile_definitions(
      ${GPU_LIB_NAME}_compat_cxxabi
      PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI_COMPAT}>"
        "$<$<COMPILE_LANGUAGE:CUDA>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI_COMPAT}>"
        "$<$<COMPILE_LANGUAGE:HIP>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI_COMPAT}>")
  endif()
endif()

if(DEEPMD_USE_SYCL)
  cmake_minimum_required(VERSION 3.25.1)
  project(deepmd_op_sycl LANGUAGES CXX)
  set(GPU_LIB_NAME deepmd_op_sycl)
  file(GLOB SYCL_SOURCE_FILES "*.cpp" "*.sycl.cpp")
  # Also collect SYCL sources from op/pt (PyTorch CUDA backend replacement)
  file(GLOB OP_PT_SYCL_FILES
       "${CMAKE_CURRENT_SOURCE_DIR}/../../../op/pt/*.cpp")
  # Only include files that are NOT test files
  list(FILTER OP_PT_SYCL_FILES EXCLUDE REGEX ".*test_.*")
  # Only include files that are NOT CUDA .cu
  list(FILTER SYCL_SOURCE_FILES EXCLUDE REGEX ".*\\.cu$")
  list(APPEND SYCL_SOURCE_FILES ${OP_PT_SYCL_FILES})
  add_library(${GPU_LIB_NAME} SHARED ${SYCL_SOURCE_FILES})
  set_target_properties(${GPU_LIB_NAME} PROPERTIES LINKER_LANGUAGE CXX)
  target_compile_options(${GPU_LIB_NAME} PRIVATE -fsycl -O3)
  target_link_options(${GPU_LIB_NAME} PRIVATE -fsycl)
  target_compile_definitions(${GPU_LIB_NAME} PRIVATE DEEPMD_USE_SYCL _GLIBCXX_USE_CXX11_ABI=0)
  # Disable PCH for SYCL -- icpx/icx doesn't handle GCC PCH well
  set_target_properties(${GPU_LIB_NAME} PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
  target_include_directories(
    ${GPU_LIB_NAME}
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include/>
           $<INSTALL_INTERFACE:include>)
  if(NOT DEEPMD_USE_SYCL)
    target_precompile_headers(${GPU_LIB_NAME} PUBLIC [["device.h"]])
  endif()
  if(APPLE)
    set_target_properties(${GPU_LIB_NAME} PROPERTIES INSTALL_RPATH
                                                       @loader_path)
  else()
    set_target_properties(${GPU_LIB_NAME} PROPERTIES INSTALL_RPATH
                                                       "$ORIGIN")
  endif()
  target_compile_definitions(
    ${GPU_LIB_NAME}
    PUBLIC "_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}")
  if(BUILD_CPP_IF AND NOT BUILD_PY_IF)
    install(
      TARGETS ${GPU_LIB_NAME}
      EXPORT ${CMAKE_PROJECT_NAME}Targets
      DESTINATION lib/)
  endif()
  if(BUILD_PY_IF)
    install(TARGETS ${GPU_LIB_NAME} DESTINATION deepmd/lib/)
  endif()
endif()

# ---- SYCL unit tests ----
if(DEEPMD_USE_SYCL AND BUILD_CPP_IF)
  set(SYCL_TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../tests)
  file(GLOB SYCL_TEST_FILES "${SYCL_TEST_DIR}/*_sycl_test.cpp")
  foreach(TEST_FILE ${SYCL_TEST_FILES})
    get_filename_component(TEST_NAME ${TEST_FILE} NAME_WE)
    add_executable(${TEST_NAME} ${TEST_FILE})
    set_target_properties(${TEST_NAME} PROPERTIES LINKER_LANGUAGE CXX DISABLE_PRECOMPILE_HEADERS ON)
    target_compile_options(${TEST_NAME} PRIVATE -fsycl -O2)
    target_link_options(${TEST_NAME} PRIVATE -fsycl)
    target_compile_definitions(${TEST_NAME} PRIVATE DEEPMD_USE_SYCL _GLIBCXX_USE_CXX11_ABI=0)
    target_link_libraries(${TEST_NAME} PRIVATE ${GPU_LIB_NAME})
    target_include_directories(
      ${TEST_NAME}
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include/
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../op/pt/)
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    install(TARGETS ${TEST_NAME} DESTINATION bin/)
  endforeach()

  # ---- SYCL kernel benchmarks (JIT build, for profiling/optimization) ----
  file(GLOB SYCL_BENCH_FILES "${SYCL_TEST_DIR}/bench_*.cpp")
  foreach(BENCH_FILE ${SYCL_BENCH_FILES})
    get_filename_component(BENCH_NAME ${BENCH_FILE} NAME_WE)
    get_filename_component(BENCH_DIR ${BENCH_FILE} DIRECTORY)
    add_executable(${BENCH_NAME} ${BENCH_FILE})
    set_target_properties(${BENCH_NAME} PROPERTIES LINKER_LANGUAGE CXX DISABLE_PRECOMPILE_HEADERS ON)
    target_compile_options(${BENCH_NAME} PRIVATE -fsycl -O3)
    target_link_options(${BENCH_NAME} PRIVATE -fsycl)
    target_compile_definitions(${BENCH_NAME} PRIVATE DEEPMD_USE_SYCL _GLIBCXX_USE_CXX11_ABI=0)
    target_link_libraries(${BENCH_NAME} PRIVATE ${GPU_LIB_NAME})
    target_include_directories(
      ${BENCH_NAME}
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include/
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../op/pt/)
    install(TARGETS ${BENCH_NAME} DESTINATION bin/)
  endforeach()
endif()
