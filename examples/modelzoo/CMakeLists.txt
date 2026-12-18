cmake_minimum_required(VERSION 3.16)
project(aifly_modelzoo_examples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

if(DEFINED ENV{NPU_INCLUDE_PATH} AND EXISTS "$ENV{NPU_INCLUDE_PATH}/svp_acl.h")
    set(SVP_NPU_INCLUDE_DIR "$ENV{NPU_INCLUDE_PATH}")
else()
    set(SVP_NPU_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/svp_npu/include")
endif()

if(DEFINED ENV{NPU_LIB_PATH} AND EXISTS "$ENV{NPU_LIB_PATH}")
    set(SVP_NPU_LIB_DIR "$ENV{NPU_LIB_PATH}")
else()
    set(SVP_NPU_LIB_DIR "/usr/lib/svp_npu")
endif()

message(STATUS "SVP NPU include dir: ${SVP_NPU_INCLUDE_DIR}")
message(STATUS "SVP NPU lib dir    : ${SVP_NPU_LIB_DIR}")
message(STATUS "OpenCV version     : ${OpenCV_VERSION}")

# Hi3403/SS928V100 community Linux 6.6.86 user-space-sunk SVP_NNN link set.
# NOTE: Pure svp_acl runtime (NO libot_vo.so, NO SDK_init) — runs natively
# alongside aifly-desktop-vo without stopping lightdm/Xorg or needing LD_PRELOAD.
set(AIFLY_SVP_LIBS
    svp_acl
    protobuf-c
    ss_mpi
    ss_voice_engine
    ss_upvqe
    ss_dnvqe
    ot_sys
    ot_base
    ot_osal
    ot_irq
    securec
    pthread
    dl
    m
)

add_library(modelzoo_common STATIC
    common/infer/platform/svp_nnn/svp_acl_infer_mdl.cpp
    common/infer/infer_utils.cpp
    common/infer/model.cpp
    common/infer/preprocess/fastspeech2_preprocess.cpp
    common/infer/preprocess/minicpm_preprocess.cpp
    common/infer/post_process/fastspeech2_postprocess.cpp
    common/infer/post_process/minicpm_postprocess.cpp
    common/log/log.cpp
    common/utils/utils.cpp
)

target_compile_definitions(modelzoo_common PUBLIC SVP_ACL_PLATFORM)
target_compile_options(modelzoo_common PRIVATE -O2 -fPIC -Wall)

target_include_directories(modelzoo_common PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/common/include
    ${CMAKE_CURRENT_SOURCE_DIR}/common/infer/platform
    ${CMAKE_CURRENT_SOURCE_DIR}/common/infer/platform/svp_nnn
    ${CMAKE_CURRENT_SOURCE_DIR}/common/infer/preprocess
    ${CMAKE_CURRENT_SOURCE_DIR}/common/infer/post_process
    ${SVP_NPU_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_directories(modelzoo_common PUBLIC ${SVP_NPU_LIB_DIR} /usr/lib)
target_link_options(modelzoo_common PUBLIC
    -Wl,--allow-shlib-undefined
    -Wl,-rpath,${SVP_NPU_LIB_DIR}
)
target_link_libraries(modelzoo_common PUBLIC
    -Wl,--no-as-needed
    ${AIFLY_SVP_LIBS}
    ${OpenCV_LIBS}
)

# 1. FastSpeech2 TTS example (outputs to fastspeech2/out/main)
add_executable(fastspeech2_demo
    fastspeech2/src/main.cpp
)
set_target_properties(fastspeech2_demo PROPERTIES
    OUTPUT_NAME "main"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/fastspeech2/out"
)
target_link_libraries(fastspeech2_demo PRIVATE modelzoo_common)

# 2. MiniCPM-V 0.5B Multimodal VLM example (outputs to minicpm_v_0_5b/out/main)
add_executable(minicpm_v_0_5b_demo
    minicpm_v_0_5b/src/main.cpp
    minicpm_v_0_5b/src/MiniCpmInfer.cpp
)
set_target_properties(minicpm_v_0_5b_demo PROPERTIES
    OUTPUT_NAME "main"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/minicpm_v_0_5b/out"
)
target_include_directories(minicpm_v_0_5b_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/minicpm_v_0_5b/src
)
target_link_libraries(minicpm_v_0_5b_demo PRIVATE modelzoo_common)
