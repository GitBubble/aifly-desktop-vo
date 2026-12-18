# Copyright (c) ModelZoo. 2025-2026. All rights reserved.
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

set(MOBILENET_LOW_MEMORY_PREPROCESS_DEFAULT OFF)
if(SOC_VERSION STREQUAL "Hi3516CV610")
    set(MOBILENET_LOW_MEMORY_PREPROCESS_DEFAULT ON)
endif()
option(MOBILENET_LOW_MEMORY_PREPROCESS
    "Use scaled JPEG decode for low-memory boards"
    ${MOBILENET_LOW_MEMORY_PREPROCESS_DEFAULT})

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "../out")

set(COMMON_PATH "../../../../common/")

add_subdirectory(${COMMON_PATH} ./common_build)

# Compile options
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

include_directories(
    ${COMMON_PATH}/infer/platform
    ${COMMON_PATH}/include
    ../process
    ../../../../opensource/opencv/include/
    ../../../../opensource/pillow-resize/include/
)

link_directories(
    ${LIB_PATH}
)

add_executable(main
    main.cpp
    ../process/mobilenetv2_process.cpp)

if(SOC_VERSION STREQUAL "Hi3516CV610" AND MOBILENET_LOW_MEMORY_PREPROCESS)
    target_compile_definitions(main PRIVATE HI3516CV610_LOW_MEMORY_PREPROCESS)
endif()

target_link_libraries(main infer_common)

install(TARGETS main DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
