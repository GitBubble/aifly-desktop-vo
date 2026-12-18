# Copyright (c) ModelZoo. 2025-2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.5.1)

project(ACL_INFER_SAMPLE)

add_compile_options(
    -std=c++17
    -fPIC
    -fstack-protector-strong
    -ftrapv
    -D_FORTIFY_SOURCE=2 -O2
)

set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall -s")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall -s")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-z,relro,-z,now,-z,noexecstack -fPIE -pie")
set(CMAKE_SKIP_RPATH TRUE)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "../out")

set(COMMON_PATH "../../../../common/")

option(ENABLE_SVP_ACCELERATE "Enable accelerate" ON)

add_subdirectory(${COMMON_PATH} ./common_build)

include_directories(
    ${COMMON_PATH}/infer/platform
    ${COMMON_PATH}/include
    ../process
    ../../../../opensource/json/single_include/
    ../../../../opensource/opencv/include/
)

link_directories(
    ${LIB_PATH}
)

add_executable(main
    main.cpp
    ../process/ocr_det_process.cpp)

# Hi3516CV610-only postprocessing. Other chips compile the original implementation.
if(SOC_VERSION STREQUAL "Hi3516CV610")
    target_compile_definitions(main PRIVATE PADDLEOCR_DET_HI3516CV610=1)
endif()

target_link_libraries(main infer_common)

install(TARGETS main DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})