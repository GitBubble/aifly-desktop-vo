cmake_minimum_required(VERSION 3.16)
project(aifly_modelzoo_examples LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenCV REQUIRED)
find_package(nlohmann_json REQUIRED)

set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set(SVP_NPU_INC_DIR "${THIRD_PARTY_DIR}/svp_npu/include")
set(PILLOW_RESIZE_DIR "${THIRD_PARTY_DIR}/pillow-resize")
set(PILLOW_RESIZE_SRC "${PILLOW_RESIZE_DIR}/src/PillowResize/PillowResize.cc")

set(NPU_LIB_DIR "/usr/lib" CACHE PATH "System library dir containing MPP/SVP libs")
set(SVP_NPU_LIB_DIR "/usr/lib/svp_npu" CACHE PATH "SVP NPU runtime library dir")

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

# ---------------------------------------------------------------------------
# Helper: build a ModelZoo common static library (Apache-2.0 or GPL-3.0)
# ---------------------------------------------------------------------------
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

    target_compile_definitions(${LIB_NAME} PUBLIC SVP_ACL_PLATFORM)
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

# ---------------------------------------------------------------------------
# Helper: register a standard ModelZoo sample target (outputs <sample>/out/main)
# ---------------------------------------------------------------------------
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

# ===========================================================================
# 1. Apache-2.0 Built-in Samples (30 standard + TinySam special = 31 models)
# ===========================================================================
# Audio
add_modelzoo_sample(mz_fastspeech2        "built-in/audio/FastSpeech2"                    modelzoo_common)

# Classification (14)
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

# Count
add_modelzoo_sample(mz_crowdcount         "built-in/count/CrowdCount"                     modelzoo_common)

# Depth (2)
add_modelzoo_sample(mz_depth_anything_v2  "built-in/depth/Depth-Anything-v2"              modelzoo_common)
add_modelzoo_sample(mz_lrstereo_b         "built-in/depth/LRStereo-B"                     modelzoo_common)

# Detection (2)
add_modelzoo_sample(mz_pfld_ghostone      "built-in/detection/PFLD_GhostOne"              modelzoo_common)
add_modelzoo_sample(mz_yolov4             "built-in/detection/yolov4"                     modelzoo_common)

# OCR (3)
add_modelzoo_sample(mz_crnn               "built-in/ocr/CRNN"                             modelzoo_common)
add_modelzoo_sample(mz_paddleocrv4_det    "built-in/ocr/PaddleOCRv4-det"                  modelzoo_common)
add_modelzoo_sample(mz_paddleocrv4_rec    "built-in/ocr/PaddleOCRv4-rec"                  modelzoo_common)

# Point
add_modelzoo_sample(mz_superpoint         "built-in/point/SuperPoint"                     modelzoo_common)

# Pose
add_modelzoo_sample(mz_hrnet              "built-in/pose/HRNet"                           modelzoo_common)

# Recognition (2)
add_modelzoo_sample(mz_facenet            "built-in/recognition/FaceNet"                  modelzoo_common)
add_modelzoo_sample(mz_siamese_network    "built-in/recognition/SiameseNetwork"           modelzoo_common)

# Super Resolution
add_modelzoo_sample(mz_vdsr               "built-in/super_resolution/VDSR"                modelzoo_common)

# Tracking (requires MODEL_CUST_CONIFG on SS928V100/Hi3403)
add_modelzoo_sample(mz_deepsort           "built-in/tracking/deepsort"                    modelzoo_common)
target_compile_definitions(mz_deepsort PRIVATE MODEL_CUST_CONIFG)

# VLM
add_modelzoo_sample(mz_minicpm            "built-in/vlm/MiniCPM"                          modelzoo_common)

# Segmentation: TinySam (has two executables: main + perf_test)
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

# ===========================================================================
# 2. GPL-3.0 Built-in Samples (16 models)
# ===========================================================================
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

# ===========================================================================
# 3. Contribute Samples: ACT (standalone SVP_NNN binary protocol worker)
# ===========================================================================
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
