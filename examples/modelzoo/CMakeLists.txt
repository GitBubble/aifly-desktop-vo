# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.16)
project(aifly_modelzoo_examples LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenCV REQUIRED)
find_package(nlohmann_json REQUIRED)

set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set(SVP_NPU_INC_DIR "${THIRD_PARTY_DIR}/svp_npu/include")
set(NNN_NPU_INC_DIR "${THIRD_PARTY_DIR}/nnn/include")
set(PILLOW_RESIZE_DIR "${THIRD_PARTY_DIR}/pillow-resize")
set(PILLOW_RESIZE_SRC "${PILLOW_RESIZE_DIR}/src/PillowResize/PillowResize.cc")

set(NPU_LIB_DIR "/usr/lib" CACHE PATH "System library dir containing MPP/SVP libs")
set(SVP_NPU_LIB_DIR "/usr/lib/svp_npu" CACHE PATH "SVP NPU (DPICO) runtime library dir")
set(NNN_LIB_DIR "" CACHE PATH "DLite (NNN) runtime library dir containing libascendcl.so")
set(AIFLY_ENGINE "AUTO" CACHE STRING "Target NPU engine(s): AUTO, SVP_NNN, NNN, or ALL")
option(ENABLE_SVP_ACCELERATE "Use cached MMZ buffers (svp_acl_rt_malloc_cached + flush) for SVP_NNN (DPICO)" ON)

# Auto-detect DLite (NNN) user-space library directory if not explicitly passed
if(NOT NNN_LIB_DIR)
    foreach(_cand
        "/opt/orangepi-dlite/eulerpi_lib_npu"
        "/opt/lib/npu"
        "/usr/lib/npu"
        "/usr/lib/ascend"
    )
        if(EXISTS "${_cand}/libascendcl.so")
            set(NNN_LIB_DIR "${_cand}")
            break()
        endif()
    endforeach()
endif()

string(TOUPPER "${AIFLY_ENGINE}" _AIFLY_ENGINE_UP)
if(_AIFLY_ENGINE_UP STREQUAL "AUTO")
    if(NNN_LIB_DIR AND EXISTS "${NNN_LIB_DIR}/libascendcl.so")
        set(_AIFLY_ENGINE_UP "ALL")
    else()
        set(_AIFLY_ENGINE_UP "SVP_NNN")
    endif()
endif()

set(BUILD_SVP_NNN OFF)
set(BUILD_NNN OFF)
if(_AIFLY_ENGINE_UP STREQUAL "SVP_NNN")
    set(BUILD_SVP_NNN ON)
elseif(_AIFLY_ENGINE_UP STREQUAL "NNN")
    set(BUILD_NNN ON)
elseif(_AIFLY_ENGINE_UP STREQUAL "ALL")
    set(BUILD_SVP_NNN ON)
    set(BUILD_NNN ON)
else()
    message(FATAL_ERROR "Invalid AIFLY_ENGINE='${AIFLY_ENGINE}'. Expected AUTO, SVP_NNN, NNN, or ALL.")
endif()

message(STATUS "AIFLY_ENGINE=${_AIFLY_ENGINE_UP} (BUILD_SVP_NNN=${BUILD_SVP_NNN}, BUILD_NNN=${BUILD_NNN}, ENABLE_SVP_ACCELERATE=${ENABLE_SVP_ACCELERATE})")

# ===========================================================================
# Engine 1: DPICO (SVP_NNN, 5.6 TOPS, PICO .om, libsvp_acl.so)
# ===========================================================================
if(BUILD_SVP_NNN)
    set(AIFLY_SVP_LINK_LIBS
        -Wl,--no-as-needed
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

    set(AIFLY_SVP_LINK_OPTS
        -Wl,--allow-shlib-undefined
        -Wl,-rpath,${SVP_NPU_LIB_DIR}
    )

    function(add_modelzoo_common_lib LIB_NAME COMMON_DIR)
        file(GLOB PLATFORM_SRCS "${COMMON_DIR}/infer/platform/svp_nnn/*.cpp")
        file(GLOB INFER_SRCS "${COMMON_DIR}/infer/*.cpp")
        file(GLOB PREPROCESS_SRCS "${COMMON_DIR}/infer/preprocess/*.cpp")
        file(GLOB POSTPROCESS_SRCS "${COMMON_DIR}/infer/post_process/*.cpp")
        file(GLOB UTILS_SRCS "${COMMON_DIR}/utils/*.cpp")

        add_library(${LIB_NAME} STATIC
            ${PLATFORM_SRCS}
            ${INFER_SRCS}
            ${PREPROCESS_SRCS}
            ${POSTPROCESS_SRCS}
            ${UTILS_SRCS}
            ${COMMON_DIR}/log/log.cpp
            ${PILLOW_RESIZE_SRC}
        )

        target_compile_definitions(${LIB_NAME} PUBLIC
            SVP_ACL_PLATFORM
            $<$<BOOL:${ENABLE_SVP_ACCELERATE}>:ENABLE_SVP_ACCELERATE>
        )
        target_compile_options(${LIB_NAME} PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable -Wno-unused-function)
        target_include_directories(${LIB_NAME} PUBLIC
            ${SVP_NPU_INC_DIR}
            ${PILLOW_RESIZE_DIR}/include
            ${COMMON_DIR}/include
            ${COMMON_DIR}/infer/platform
            ${COMMON_DIR}/infer/platform/svp_nnn
            ${COMMON_DIR}/infer/preprocess
            ${COMMON_DIR}/infer/post_process
            ${OpenCV_INCLUDE_DIRS}
        )
        target_link_directories(${LIB_NAME} PUBLIC ${NPU_LIB_DIR} ${SVP_NPU_LIB_DIR})
        target_link_libraries(${LIB_NAME} PUBLIC
            nlohmann_json::nlohmann_json
            ${OpenCV_LIBS}
            ${AIFLY_SVP_LINK_LIBS}
        )
    endfunction()

    add_modelzoo_common_lib(modelzoo_common "${CMAKE_CURRENT_SOURCE_DIR}/samples/common")
    add_modelzoo_common_lib(modelzoo_gpl_common "${CMAKE_CURRENT_SOURCE_DIR}/samples/samples_GPL/common")

    function(add_modelzoo_sample TARGET_NAME SAMPLE_REL_DIR COMMON_LIB)
        set(SAMPLE_ABS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/${SAMPLE_REL_DIR}")
        file(GLOB SRC_FILES "${SAMPLE_ABS_DIR}/src/*.cpp")
        file(GLOB PROC_FILES "${SAMPLE_ABS_DIR}/process/*.cpp")

        add_executable(${TARGET_NAME} ${SRC_FILES} ${PROC_FILES})
        target_compile_options(${TARGET_NAME} PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable -Wno-unused-function)
        target_include_directories(${TARGET_NAME} PRIVATE
            ${SAMPLE_ABS_DIR}/src
            ${SAMPLE_ABS_DIR}/process
        )
        target_link_libraries(${TARGET_NAME} PRIVATE ${COMMON_LIB})
        target_link_options(${TARGET_NAME} PRIVATE ${AIFLY_SVP_LINK_OPTS})
        set_target_properties(${TARGET_NAME} PROPERTIES
            OUTPUT_NAME "main"
            RUNTIME_OUTPUT_DIRECTORY "${SAMPLE_ABS_DIR}/out"
        )
    endfunction()

    # 1.1 Apache-2.0 Built-in Samples (30 standard + TinySam = 31 models)
    add_modelzoo_sample(mz_fastspeech2        "built-in/audio/FastSpeech2"                    modelzoo_common)
    add_modelzoo_sample(mz_chinese_clip       "built-in/classification/Chinese-CLIP"          modelzoo_common)
    add_modelzoo_sample(mz_densenet121        "built-in/classification/DenseNet121"           modelzoo_common)
    add_modelzoo_sample(mz_efficientnetv2     "built-in/classification/EfficientNetV2"        modelzoo_common)
    add_modelzoo_sample(mz_inceptionv3        "built-in/classification/InceptionV3"           modelzoo_common)
    add_modelzoo_sample(mz_mobilenetv2        "built-in/classification/MobileNetV2"           modelzoo_common)
    add_modelzoo_sample(mz_resnet101          "built-in/classification/ResNet101"             modelzoo_common)
    add_modelzoo_sample(mz_resnet18           "built-in/classification/ResNet18"              modelzoo_common)
    add_modelzoo_sample(mz_resnet50           "built-in/classification/ResNet50"              modelzoo_common)
    add_modelzoo_sample(mz_seresnet50         "built-in/classification/SEResNet50"            modelzoo_common)
    add_modelzoo_sample(mz_shufflenetv2       "built-in/classification/ShuffleNetV2"          modelzoo_common)
    add_modelzoo_sample(mz_squeezenet1_1      "built-in/classification/SqueezeNet1_1"         modelzoo_common)
    add_modelzoo_sample(mz_swin_transformer   "built-in/classification/Swin-Transformer"      modelzoo_common)
    add_modelzoo_sample(mz_vgg16              "built-in/classification/VGG16"                 modelzoo_common)
    add_modelzoo_sample(mz_vit_b_16           "built-in/classification/Vit-B-16"              modelzoo_common)
    add_modelzoo_sample(mz_crowdcount         "built-in/count/CrowdCount"                     modelzoo_common)
    add_modelzoo_sample(mz_depth_anything_v2  "built-in/depth/Depth-Anything-v2"              modelzoo_common)
    add_modelzoo_sample(mz_lrstereo_b         "built-in/depth/LRStereo-B"                     modelzoo_common)
    add_modelzoo_sample(mz_pfld_ghostone      "built-in/detection/PFLD_GhostOne"              modelzoo_common)
    add_modelzoo_sample(mz_yolov4             "built-in/detection/yolov4"                     modelzoo_common)
    add_modelzoo_sample(mz_crnn               "built-in/ocr/CRNN"                             modelzoo_common)
    add_modelzoo_sample(mz_paddleocrv4_det    "built-in/ocr/PaddleOCRv4-det"                  modelzoo_common)
    add_modelzoo_sample(mz_paddleocrv4_rec    "built-in/ocr/PaddleOCRv4-rec"                  modelzoo_common)
    add_modelzoo_sample(mz_superpoint         "built-in/point/SuperPoint"                     modelzoo_common)
    add_modelzoo_sample(mz_hrnet              "built-in/pose/HRNet"                           modelzoo_common)
    add_modelzoo_sample(mz_facenet            "built-in/recognition/FaceNet"                  modelzoo_common)
    add_modelzoo_sample(mz_siamese_network    "built-in/recognition/SiameseNetwork"           modelzoo_common)
    add_modelzoo_sample(mz_vdsr               "built-in/super_resolution/VDSR"                modelzoo_common)
    add_modelzoo_sample(mz_deepsort           "built-in/tracking/deepsort"                    modelzoo_common)
    target_compile_definitions(mz_deepsort PRIVATE MODEL_CUST_CONIFG)
    add_modelzoo_sample(mz_minicpm            "built-in/vlm/MiniCPM"                          modelzoo_common)

    set(TINYSAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/built-in/segmentation/TinySam")
    add_executable(mz_tinysam
        ${TINYSAM_DIR}/src/main.cpp
        ${TINYSAM_DIR}/src/SAMBoxPredictor.cpp
    )
    target_compile_options(mz_tinysam PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable)
    target_include_directories(mz_tinysam PRIVATE ${TINYSAM_DIR}/src)
    target_link_libraries(mz_tinysam PRIVATE modelzoo_common)
    target_link_options(mz_tinysam PRIVATE ${AIFLY_SVP_LINK_OPTS})
    set_target_properties(mz_tinysam PROPERTIES
        OUTPUT_NAME "main"
        RUNTIME_OUTPUT_DIRECTORY "${TINYSAM_DIR}/out"
    )

    add_executable(mz_tinysam_perf_test ${TINYSAM_DIR}/src/perf_test.cpp)
    target_compile_options(mz_tinysam_perf_test PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable)
    target_include_directories(mz_tinysam_perf_test PRIVATE ${TINYSAM_DIR}/src)
    target_link_libraries(mz_tinysam_perf_test PRIVATE modelzoo_common)
    target_link_options(mz_tinysam_perf_test PRIVATE ${AIFLY_SVP_LINK_OPTS})
    set_target_properties(mz_tinysam_perf_test PROPERTIES
        OUTPUT_NAME "perf_test"
        RUNTIME_OUTPUT_DIRECTORY "${TINYSAM_DIR}/out"
    )

    # 1.2 GPL-3.0 Built-in Samples (16 models)
    add_modelzoo_sample(mz_unet               "samples_GPL/built-in/UNet"                     modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolo11s            "samples_GPL/built-in/yolo11s"                  modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolo11s_pose       "samples_GPL/built-in/yolo11s-pose"             modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolo11s_seg        "samples_GPL/built-in/yolo11s-seg"              modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolo26s            "samples_GPL/built-in/yolo26s"                  modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov10s           "samples_GPL/built-in/yolov10s"                 modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov3             "samples_GPL/built-in/yolov3"                   modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov5             "samples_GPL/built-in/yolov5"                   modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov6s            "samples_GPL/built-in/yolov6s"                  modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov7             "samples_GPL/built-in/yolov7"                   modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov8l            "samples_GPL/built-in/yolov8l"                  modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov8s            "samples_GPL/built-in/yolov8s"                  modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov8s_obb        "samples_GPL/built-in/yolov8s-obb"              modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov8s_seg        "samples_GPL/built-in/yolov8s-seg"              modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov8s_world      "samples_GPL/built-in/yolov8s-world"            modelzoo_gpl_common)
    add_modelzoo_sample(mz_yolov9s            "samples_GPL/built-in/yolov9s"                  modelzoo_gpl_common)

    # 1.3 Contribute Samples: ACT (standalone SVP_NNN binary protocol worker)
    set(ACT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/contribute/ACT/SVP_NNN")
    add_executable(mz_act
        ${ACT_DIR}/src/main.cpp
        ${ACT_DIR}/src/model_process.cpp
        ${ACT_DIR}/src/protocol.cpp
        ${ACT_DIR}/src/sample_process.cpp
        ${ACT_DIR}/src/utils.cpp
    )
    target_compile_options(mz_act PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable)
    target_include_directories(mz_act PRIVATE
        ${ACT_DIR}/inc
        ${SVP_NPU_INC_DIR}
    )
    target_link_directories(mz_act PRIVATE ${NPU_LIB_DIR} ${SVP_NPU_LIB_DIR})
    target_link_libraries(mz_act PRIVATE ${AIFLY_SVP_LINK_LIBS})
    target_link_options(mz_act PRIVATE ${AIFLY_SVP_LINK_OPTS})
    set_target_properties(mz_act PROPERTIES
        OUTPUT_NAME "main"
        RUNTIME_OUTPUT_DIRECTORY "${ACT_DIR}/out"
    )
endif()

# ===========================================================================
# Engine 2: DLite (NNN, 4.8 TOPS, IMOD .om, libascendcl.so)
# ===========================================================================
if(BUILD_NNN)
    if(NOT NNN_LIB_DIR OR NOT EXISTS "${NNN_LIB_DIR}/libascendcl.so")
        message(FATAL_ERROR
            "BUILD_NNN enabled, but libascendcl.so not found in NNN_LIB_DIR='${NNN_LIB_DIR}'.\n"
            "Pass -DNNN_LIB_DIR=/path/to/lib/npu (see examples/modelzoo/dlite_compat/README.md)."
        )
    endif()
    message(STATUS "NNN_LIB_DIR=${NNN_LIB_DIR}")

    # Userspace MMZ ioctl compat shim (0xC0786D14/15/16 -> 0xC0786D0F/10/11).
    # Linked ahead of libascendcl.so so *_nnn binaries need NO LD_PRELOAD.
    add_library(aifly_dlite_mmz_compat SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/dlite_compat/userspace/aifly_dlite_mmz_compat.c"
    )
    target_compile_definitions(aifly_dlite_mmz_compat PRIVATE
        AIFLY_DEFAULT_NNN_LIB_DIR="${NNN_LIB_DIR}"
    )
    target_compile_options(aifly_dlite_mmz_compat PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(aifly_dlite_mmz_compat PRIVATE dl pthread)
    set_target_properties(aifly_dlite_mmz_compat PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    set(AIFLY_NNN_LINK_LIBS
        -Wl,--no-as-needed
        aifly_dlite_mmz_compat
        ascendcl
        pthread
        dl
        m
    )

    set(AIFLY_NNN_LINK_OPTS
        -Wl,--allow-shlib-undefined
        -Wl,--disable-new-dtags
        -Wl,-rpath,${CMAKE_BINARY_DIR}:${NNN_LIB_DIR}
    )

    function(add_modelzoo_common_lib_nnn LIB_NAME COMMON_DIR)
        file(GLOB PLATFORM_SRCS "${COMMON_DIR}/infer/platform/nnn/*.cpp")
        file(GLOB INFER_SRCS "${COMMON_DIR}/infer/*.cpp")
        file(GLOB PREPROCESS_SRCS "${COMMON_DIR}/infer/preprocess/*.cpp")
        file(GLOB POSTPROCESS_SRCS "${COMMON_DIR}/infer/post_process/*.cpp")
        file(GLOB UTILS_SRCS "${COMMON_DIR}/utils/*.cpp")

        add_library(${LIB_NAME} STATIC
            ${PLATFORM_SRCS}
            ${INFER_SRCS}
            ${PREPROCESS_SRCS}
            ${POSTPROCESS_SRCS}
            ${UTILS_SRCS}
            ${COMMON_DIR}/log/log.cpp
            ${PILLOW_RESIZE_SRC}
        )

        # Intentionally do NOT define SVP_ACL_PLATFORM (PlatformType::NNN)
        target_compile_options(${LIB_NAME} PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable -Wno-unused-function)
        target_include_directories(${LIB_NAME} PUBLIC
            ${NNN_NPU_INC_DIR}
            ${PILLOW_RESIZE_DIR}/include
            ${COMMON_DIR}/include
            ${COMMON_DIR}/infer/platform
            ${COMMON_DIR}/infer/platform/nnn
            ${COMMON_DIR}/infer/preprocess
            ${COMMON_DIR}/infer/post_process
            ${OpenCV_INCLUDE_DIRS}
        )
        target_link_directories(${LIB_NAME} PUBLIC ${NNN_LIB_DIR})
        target_link_libraries(${LIB_NAME} PUBLIC
            nlohmann_json::nlohmann_json
            ${OpenCV_LIBS}
            ${AIFLY_NNN_LINK_LIBS}
        )
    endfunction()

    add_modelzoo_common_lib_nnn(modelzoo_common_nnn "${CMAKE_CURRENT_SOURCE_DIR}/samples/common")
    add_modelzoo_common_lib_nnn(modelzoo_gpl_common_nnn "${CMAKE_CURRENT_SOURCE_DIR}/samples/samples_GPL/common")

    function(add_modelzoo_sample_nnn TARGET_NAME SAMPLE_REL_DIR COMMON_LIB)
        set(SAMPLE_ABS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/${SAMPLE_REL_DIR}")
        file(GLOB SRC_FILES "${SAMPLE_ABS_DIR}/src/*.cpp")
        file(GLOB PROC_FILES "${SAMPLE_ABS_DIR}/process/*.cpp")

        add_executable(${TARGET_NAME} ${SRC_FILES} ${PROC_FILES})
        target_compile_options(${TARGET_NAME} PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable -Wno-unused-function)
        target_include_directories(${TARGET_NAME} PRIVATE
            ${SAMPLE_ABS_DIR}/src
            ${SAMPLE_ABS_DIR}/process
        )
        target_link_libraries(${TARGET_NAME} PRIVATE ${COMMON_LIB})
        target_link_options(${TARGET_NAME} PRIVATE ${AIFLY_NNN_LINK_OPTS})
        set_target_properties(${TARGET_NAME} PROPERTIES
            OUTPUT_NAME "main_nnn"
            RUNTIME_OUTPUT_DIRECTORY "${SAMPLE_ABS_DIR}/out"
        )
    endfunction()

    # 2.1 Apache-2.0 Built-in Samples (27 standard + TinySam = 28 NNN models)
    add_modelzoo_sample_nnn(mz_fastspeech2_nnn        "built-in/audio/FastSpeech2"                    modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_chinese_clip_nnn       "built-in/classification/Chinese-CLIP"          modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_densenet121_nnn        "built-in/classification/DenseNet121"           modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_efficientnetv2_nnn     "built-in/classification/EfficientNetV2"        modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_inceptionv3_nnn        "built-in/classification/InceptionV3"           modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_mobilenetv2_nnn        "built-in/classification/MobileNetV2"           modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_resnet101_nnn          "built-in/classification/ResNet101"             modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_resnet50_nnn           "built-in/classification/ResNet50"              modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_seresnet50_nnn         "built-in/classification/SEResNet50"            modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_shufflenetv2_nnn       "built-in/classification/ShuffleNetV2"          modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_squeezenet1_1_nnn      "built-in/classification/SqueezeNet1_1"         modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_swin_transformer_nnn   "built-in/classification/Swin-Transformer"      modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_vgg16_nnn              "built-in/classification/VGG16"                 modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_vit_b_16_nnn           "built-in/classification/Vit-B-16"              modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_crowdcount_nnn         "built-in/count/CrowdCount"                     modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_depth_anything_v2_nnn  "built-in/depth/Depth-Anything-v2"              modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_pfld_ghostone_nnn      "built-in/detection/PFLD_GhostOne"              modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov4_nnn             "built-in/detection/yolov4"                     modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_crnn_nnn               "built-in/ocr/CRNN"                             modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_paddleocrv4_det_nnn    "built-in/ocr/PaddleOCRv4-det"                  modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_paddleocrv4_rec_nnn    "built-in/ocr/PaddleOCRv4-rec"                  modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_superpoint_nnn         "built-in/point/SuperPoint"                     modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_hrnet_nnn              "built-in/pose/HRNet"                           modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_facenet_nnn            "built-in/recognition/FaceNet"                  modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_siamese_network_nnn    "built-in/recognition/SiameseNetwork"           modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_vdsr_nnn               "built-in/super_resolution/VDSR"                modelzoo_common_nnn)
    add_modelzoo_sample_nnn(mz_deepsort_nnn           "built-in/tracking/deepsort"                    modelzoo_common_nnn)

    set(TINYSAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/samples/built-in/segmentation/TinySam")
    add_executable(mz_tinysam_nnn
        ${TINYSAM_DIR}/src/main.cpp
        ${TINYSAM_DIR}/src/SAMBoxPredictor.cpp
    )
    target_compile_options(mz_tinysam_nnn PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable)
    target_include_directories(mz_tinysam_nnn PRIVATE ${TINYSAM_DIR}/src)
    target_link_libraries(mz_tinysam_nnn PRIVATE modelzoo_common_nnn)
    target_link_options(mz_tinysam_nnn PRIVATE ${AIFLY_NNN_LINK_OPTS})
    set_target_properties(mz_tinysam_nnn PROPERTIES
        OUTPUT_NAME "main_nnn"
        RUNTIME_OUTPUT_DIRECTORY "${TINYSAM_DIR}/out"
    )

    add_executable(mz_tinysam_perf_test_nnn ${TINYSAM_DIR}/src/perf_test.cpp)
    target_compile_options(mz_tinysam_perf_test_nnn PRIVATE -O2 -Wall -Wno-sign-compare -Wno-unused-variable)
    target_include_directories(mz_tinysam_perf_test_nnn PRIVATE ${TINYSAM_DIR}/src)
    target_link_libraries(mz_tinysam_perf_test_nnn PRIVATE modelzoo_common_nnn)
    target_link_options(mz_tinysam_perf_test_nnn PRIVATE ${AIFLY_NNN_LINK_OPTS})
    set_target_properties(mz_tinysam_perf_test_nnn PROPERTIES
        OUTPUT_NAME "perf_test_nnn"
        RUNTIME_OUTPUT_DIRECTORY "${TINYSAM_DIR}/out"
    )

    # 2.2 GPL-3.0 Built-in Samples (15 NNN models; yolov8l has SVP_NNN OM only)
    add_modelzoo_sample_nnn(mz_unet_nnn               "samples_GPL/built-in/UNet"                     modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolo11s_nnn            "samples_GPL/built-in/yolo11s"                  modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolo11s_pose_nnn       "samples_GPL/built-in/yolo11s-pose"             modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolo11s_seg_nnn        "samples_GPL/built-in/yolo11s-seg"              modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolo26s_nnn            "samples_GPL/built-in/yolo26s"                  modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov10s_nnn           "samples_GPL/built-in/yolov10s"                 modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov3_nnn             "samples_GPL/built-in/yolov3"                   modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov5_nnn             "samples_GPL/built-in/yolov5"                   modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov6s_nnn            "samples_GPL/built-in/yolov6s"                  modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov7_nnn             "samples_GPL/built-in/yolov7"                   modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov8s_nnn            "samples_GPL/built-in/yolov8s"                  modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov8s_obb_nnn        "samples_GPL/built-in/yolov8s-obb"              modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov8s_seg_nnn        "samples_GPL/built-in/yolov8s-seg"              modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov8s_world_nnn      "samples_GPL/built-in/yolov8s-world"            modelzoo_gpl_common_nnn)
    add_modelzoo_sample_nnn(mz_yolov9s_nnn            "samples_GPL/built-in/yolov9s"                  modelzoo_gpl_common_nnn)
endif()
