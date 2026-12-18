# 基于 Yolo26s 网络实现目标检测

- [概述](#ZH-CN_TOPIC_0000001172161501)

  - [输入输出数据](#section540883920406)
  - [目录结构](#section540883920407)
- [环境准备](#ZH-CN_TOPIC_0000001126281702)
- [模型推理](#ZH-CN_TOPIC_0000001126281700)

  - [快速开始(推荐)](#section4622531142816)
  - [安装依赖](#section183221994410)
  - [准备数据集](#section183221994411)
  - [模型转化](#section741711594517)
  - [精度&amp;性能评估](#section741711594518)
- [模型推理性能&amp;精度](#ZH-CN_TOPIC_0000001172201573)

  ---

# 概述<a name="ZH-CN_TOPIC_0000001172161501"></a>

Yolo26s 是 Ultralytics YOLO 系列中的小型目标检测模型，适合在边缘设备上进行实时目标检测。

参考实现：

```text
https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml
```

## 输入输出数据<a name="section540883920406"></a>

输入数据：

| 输入数据 | 数据类型 | 大小              | 数据排布格式 |
| -------- | -------- | ----------------- | ------------ |
| images   | FP32     | 1 x 3 x 640 x 640 | NCHW         |

输出数据：

| 输出数据                     | 数据类型 | 大小          |
| ---------------------------- | -------- | ------------- |
| /model.23/Transpose_output_0 | FP32     | 1 x 8400 x 84 |

## 目录结构<a name="section540883920407"></a>

样例代码结构如下所示。

```text
├── data
│   └── file_list_1.json          // 单图推理输入列表示例
├── doc
│   └── 快速开始.md
├── process
│   ├── yolov26s_process.h        // 前后处理类声明
│   └── yolov26s_process.cpp      // 前后处理实现
├── script
│   ├── accuracy.py               // COCO bbox mAP 精度评估脚本
│   ├── preprocess.py             // 生成 ATC 输入 .bin 数据脚本
│   └── pth2onnx.py               // PyTorch 权重导出 ONNX 脚本
├── src
│   ├── acl.json                  // ACL 初始化配置文件
│   ├── CMakeLists.txt            // 编译脚本
│   └── main.cpp                  // 模型运行 C++ 入口
├── model
│   └── yolo26s.om                // ATC 转换生成的 OM 模型
├── CMakeLists.txt                // 编译脚本，调用 src 目录
├── yolo26s.json                  // 模型信息
├── requirements.txt              // python 依赖库文件
└── LICENSE                       // 源模型 license
```

# 推理环境准备<a name="ZH-CN_TOPIC_0000001126281702"></a>

该模型需要以下环境。

**表 1** Hi3403V100 版本配套表

| 芯片型号   | 算力引擎 | soc_version | 环境准备指导                                                                                                                             | CANN包版本                                                                                        | 编译工具链                                                                                                                                                                                                                                                                          | 板端OS                                                                                                                                                                                                     | SDK                                                                           |
| ---------- | -------- | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Hi3403V100 | SVP_NNN  | SS928V100   | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) | [SVP_NNN_PC_V1.0.6.0](https://hispark-obs.obs.cn-east-3.myhuaweicloud.com/SVP_NNN_PC_V1.0.6.0.tgz) | [clang 15.0.4](https://gitee.com/HiSpark/pegasus/blob/Beta-v0.9.1/docs/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97.md#241%E5%AE%89%E8%A3%85clang%E4%BA%A4%E5%8F%89%E7%BC%96%E8%AF%91%E5%99%A8) | [OpenHarmony](https://gitee.com/HiSpark/pegasus/blob/Beta-v0.9.1/docs/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97.md) | [ss928v100_clang](https://gitee.com/HiSpark/ss928v100_clang/tree/Beta-v0.9.1/) |
| Hi3403V100 | SVP_NNN  | SS928V100   | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) | [SVP_NNN_PC_V1.0.6.0](https://hispark-obs.obs.cn-east-3.myhuaweicloud.com/SVP_NNN_PC_V1.0.6.0.tgz) | aarch64-mix210-linux-gcc                                                                                                                                                                                                                                                            | Linux                                                                                                                                                                                                      | SS928 V100R001C02SPC022                                                       |
| Hi3403V100 | NNN      | OPTG        | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) | 5.30.t11.7.b140                                                                                   | aarch64-mix210-linux-gcc                                                                                                                                                                                                                                                            | Linux                                                                                                                                                                                                      | SS928 V100R001C02SPC022                                                       |

**表2** Hi3516CV610 版本配套表

| 芯片型号    | 算力引擎 | 环境搭建指导                                                                                                                                         | soc_version | SDK                                                                    |
| ----------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- | ---------------------------------------------------------------------- |
| Hi3516CV610 | SVP_NNN  | [Hi3516CV610开发环境搭建](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3516CV610%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) | Hi3516CV610 | https://gitcode.com/HiSpark/Hi3516CV610/blob/tag_V2.1.0_Beta/README.md |

备注：可以通过执行命令查看芯片名称。

```bash
cat /proc/umap/sys
# 该设备芯片名为 SS928V100（自行替换）
```

# 模型推理<a name="ZH-CN_TOPIC_0000001126281700"></a>

## 快速开始（推荐）<a name="section4622531142816"></a>

以下命令默认在 `samples/samples_GPL/built-in/yolo26s` 目录下执行。

### 获取 OM 模型文件

如果 ModelZoo 网站已提供转换完成的 OM 模型文件，可以从[网站](https://modelzoo.hispark.hisilicon.com/)下载(如出现`undefined`弹窗请退出登录后重新登录)。创建 `model` 文件夹，并将 `yolo26s.om` 放到 `./model` 目录下。

```bash
mkdir -p model
```

### 编译代码

1. 创建目录用于存放编译文件。

   ```bash
   mkdir -p build
   ```
2. 切换到`build`目录，执行**cmake**生成编译文件。

   当开发环境与运行环境操作系统架构不同时，执行以下命令进行交叉编译。

   “../src“表示CMakeLists.txt文件所在的目录，请根据实际目录层级修改。

   例如，开发环境为X86架构、运行环境为ARM架构时，执行以下命令进行交叉编译。交叉编译工具链按运行环境操作系统，可选toolchain_aarch64_linux.cmake或toolchain_aarch64_ohos.cmake；SOC_VERSION按算力引擎可选SS928V100或OPTG，请根据运行环境和算力引擎平台选择。

   ```
   cd build
   cmake ../src -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=${toolchain.cmake} -DSOC_VERSION=${soc_version}
   ```

   比如

   ```
   cmake ../src -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../../../common/cmake/toolchain_aarch64_linux.cmake -DSOC_VERSION=SS928V100
   ```
3. 执行**make**命令，生成的可执行文件 `main` 位于 `./out` 目录下。

### 运行应用

1. 将 modelzoo 代码上传到板端运行环境。
2. 以运行用户登录板端运行环境。
3. 切换到可执行文件main所在的目录，给该目录下的main文件加执行权限。

   ```
   chmod +x main
   ```
4. 切换到可执行文件 `main` 所在目录，运行可执行文件。

   ```bash
   ./main --model ../model/yolo26s.om --input ../data/file_list_1.json
   ```

   备注：若需要在数据集上进行精度评估，需要参考[安装依赖](#section183221994410)、[准备数据集](#section183221994411)和[精度&amp;性能评估](#section741711594518)章节。

## 安装依赖<a name="section183221994410"></a>

建议使用 Python 3.8.20。

```bash
pip install -r requirements.txt
```

## 准备数据集<a name="section183221994411"></a>

1. 该模型使用 [COCO2017 val 数据集](https://cocodataset.org/#download) 进行精度评估，目录结构示例如下：

   ```
   datasets
      ├──coco
         ├── val2017
            ├── 00000000139.jpg
            ├── 00000000285.jpg
            ……
            └── 00000581781.jpg
         ├── instances_val2017.json
   ...
   ```
2. 生成数据集目录文件。

   ```bash
   python3 ../../../../utils/generate_file_list.py ../../../../datasets/coco/val2017
   ```

   `generate_file_list.py` 参数说明：

   | 含义                                         | 示例                                  |
   | -------------------------------------------- | ------------------------------------- |
   | 图片目录路径，脚本会扫描该目录并生成输入列表 | `../../../../datasets/coco/val2017` |

   示例命令会根据 `../../../../datasets/coco/val2017` 下的图片生成推理输入列表。

## 模型转化<a name="section741711594517"></a>

使用PyTorch将模型权重文件.pth转换为.onnx文件，再使用ATC工具将.onnx文件转为离线推理模型文件.om文件。

1. 获取权重文件。

从 [Ultralytics assets](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) 下载 `yolo26s.pt`，并保存到 `model` 目录。

```bash
mkdir -p model
```

2. 导出onnx文件。

默认导出命令如下：

```bash
python3 script/pth2onnx.py
```

`pth2onnx.py` 参数说明：

| 参数         | 含义                  | 默认值                 | 示例                            |
| ------------ | --------------------- | ---------------------- | ------------------------------- |
| `--pt`     | 输入 PyTorch 权重路径 | `model/yolo26s.pt`   | `--pt model/yolo26s.pt`       |
| `--output` | 最终 ONNX 输出路径    | `model/yolo26s.onnx` | `--output model/yolo26s.onnx` |
| `--imgsz`  | 导出静态方形输入尺寸  | `640`                | `--imgsz 640`                 |
| `--opset`  | ONNX opset 版本       | `13`                 | `--opset 13`                  |

3. 使用ATC工具将ONNX模型转OM模型。

Hi3403V100 SVP_NNN上的om模型转换命令

生成 ATC 转换使用的量化 bin 文件，命令示例：

```bash
python3 script/preprocess.py --input ../../../../datasets/coco/val2017 --output data
```

`preprocess.py` 参数说明：

| 参数         | 含义                  | 示例                                          |
| ------------ | --------------------- | --------------------------------------------- |
| `--input`  | COCO2017 val 图片目录 | `--input ../../../../datasets/coco/val2017` |
| `--output` | 输出 bin 文件目录     | `--output data`                             |

ATC转换指令
Hi3403V100 SVP_NNN上的om模型转换命令

```bash
atc --framework=5 --model="./model/yolo26s.onnx" --input_shape="images:1,3,640,640" --output="./model/yolo26s" --soc_version=SS928V100 --compile_mode=5 --image_list="./data/calibration.bin" --high_precision_layer="/model.23/one2one_cv3.0/one2one_cv3.0.0/one2one_cv3.0.0.0/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.0/one2one_cv3.0.0.1/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.1/one2one_cv3.0.1.0/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.1/one2one_cv3.0.1.1/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.0/one2one_cv3.1.0.0/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.0/one2one_cv3.1.0.1/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.1/one2one_cv3.1.1.0/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.1/one2one_cv3.1.1.1/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.0/one2one_cv3.2.0.0/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.0/one2one_cv3.2.0.1/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.1/one2one_cv3.2.1.0/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.1/one2one_cv3.2.1.1/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv"
```

Hi3403V100 NNN上的om模型转换命令

```
atc --framework=5 --model="./model/yolo26s.onnx"  --input_shape="images:1,3,640,640" --output="./model/yolo26s" --enable_single_stream=true --soc_version=OPTG
```

Hi3516CV610 SVP_NNN上的om模型转换命令

```bash
atc --framework=5 --model="./model/yolo26s.onnx" --input_shape="images:1,3,640,640" --output="./model/yolo26s" --soc_version=Hi3516CV610 --compile_mode=5 --image_list="./data/calibration.bin" --high_precision_layer="/model.23/one2one_cv3.0/one2one_cv3.0.0/one2one_cv3.0.0.0/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.0/one2one_cv3.0.0.1/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.1/one2one_cv3.0.1.0/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.1/one2one_cv3.0.1.1/conv/Conv;/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.0/one2one_cv3.1.0.0/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.0/one2one_cv3.1.0.1/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.1/one2one_cv3.1.1.0/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.1/one2one_cv3.1.1.1/conv/Conv;/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.0/one2one_cv3.2.0.0/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.0/one2one_cv3.2.0.1/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.1/one2one_cv3.2.1.0/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.1/one2one_cv3.2.1.1/conv/Conv;/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv"
```

运行成功后生成 `model/yolo26s.om` 模型文件。

参数说明：

- --framework：原始框架类型，5代表ONNX模型。
- --model：ONNX模型文件路径。
- --input_shape：输入数据的shape。
- --insert_op_conf：插入图像预处理的配置
- --output：输出的OM模型路径。
- --image_list：转换模型生成量化参数时用的校准数据。数据获取参考[准备数据集](#section183221994411)章节。
- --enable_single_stream：推理时使用一条stream。
- --soc_version：处理器型号。
- --compile_mode：编译模式，5代表数据量化使用16bit，权重量化使用8bit，且仅对CUBE算子进行量化，非CUBE算法使用fp16格式。注：选取其他编译模式可能导致精度下降

## 精度&性能评估<a name="section741711594518"></a>

### 全量数据集推理

1. 切换到可执行文件main所在的目录，数据集上运行命令参考：

```bash
./main --model ../model/yolo26s.om --input ../data/file_list.json
```

结果会保存在数据集所在目录下的result目录下，推理结果会保存在result目录下的bin目录下，后处理后的box结果会保存在result目录下的txt目录下

2. 精度验证。

精度评估命令示例：

```bash
python script/accuracy.py --ground_truth_json ../../../../datasets/coco/instances_val2017.json --output out/result/txt
```

`accuracy.py` 参数说明：

| 参数                    | 含义                        | 默认值                            | 示例                                                                     |
| ----------------------- | --------------------------- | --------------------------------- | ------------------------------------------------------------------------ |
| `--ground_truth_json` | COCO 标注文件路径           | `./coco/instances_val2017.json` | `--ground_truth_json ../../../../datasets/coco/instances_val2017.json` |
| `--output`            | 板端推理生成的 txt 结果目录 | `./out/result/txt`              | `--output ../out/result/txt`                                           |

Hi3403V100 SVP_NNN平台上精度结果：

```text
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.469
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.638
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.514
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.293
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.515
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.626
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.364
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.615
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.678
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.498
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.734
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.832
```

Hi3403V100 NNN平台上的精度结果：

```
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.477
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.643
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.519
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.302
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.523
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.642
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.369
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.621
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.683
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.507
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.738
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.834
```

Hi3516CV610 SVP_NNN平台上精度结果：

```text
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.469
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.637
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.513
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.292
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.515
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.625
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.365
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.615
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.679
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.498
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.735
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.827
```

3. 验证om模型的性能，参考命令如下：

验证 OM 模型性能时，建议使用单图输入列表：

```bash
./main --model ../model/yolo26s.om --input ../data/file_list_1.json
```

参数说明：(此模式下，输入路径为一张图片)

- --model：om模型路径。
- --output:  后处理后结果所在位置
- --model: 模型所在位置
- --loop： 循环执行多少次取结果，建议设置为100

 在板端会输出显示，Hi3403V100 SVP_NNN平台上性能结果如下：

```text
[INFO] execution time: 21.00ms, frame rate: 47.63fps
```

Hi3403V100 NNN平台上性能结果如下：

```text
[INFO] execution time: 124.02ms, frame rate: 8.06fps
```

Hi3516CV610 SVP_NNN平台上性能结果如下：

```text
[INFO] execution time: 195.17ms, frame rate: 5.12fps
```

性能结果需在板端实际执行后确认。

# 模型推理性能&精度<a name="ZH-CN_TOPIC_0000001172201573"></a>

调用 ACL 接口推理计算，yolo26s 模型的性能和精度参考下列数据。

| 芯片型号            | Batch Size | 数据集       | AP（IoU=0.50） | AP（IoU=0.50:0.95） | 性能（fps） |
| ------------------- | ---------- | ------------ | -------------- | ------------------- | ----------- |
| Hi3403V100 SVP_NNN  | 1          | COCO2017 val | 0.638          | 0.469               | 47.63       |
| Hi3403V100 NNN      | 1          | COCO2017 val | 0.643          | 0.477               | 8.06        |
| Hi3516CV610 SVP_NNN | 1          | COCO2017 val | 0.637          | 0.469               | 5.12        |

# 免责声明

## 致ModelZoo使用者

* HiSpark ModelZoo提供的模型仅供您用于非商业目的。
* HiSpark ModelZoo仅提供公共数据集下载、模型下载和预处理脚本。这些数据集和模型不属于ModelZoo，ModelZoo也不对其质量或维护负责。请确保您具有这些数据集和模型的使用许可，如您因使用数据集和模型产生侵权纠纷，海思不承担任何责任。
* 如您在使用ModelZoo模型过程中，发现任何问题（包括但不限于功能问题、合规问题），请在gitcode提交issue，我们将及时审视并解决。

## 致数据集、模型所有者

如果您不希望您的数据集、模型公布在ModelZoo上或希望更新ModelZoo中属于您的数据集、模型，请在gitcode提交issue，我们将根据您的issue删除或更新您的数据集、模型。衷心感谢您对ModelZoo的理解和贡献。

## License声明

HiSpark ModelZoo提供的模型，如模型目录下存在License的，以该License为准。如模型目录下不存在License的，以Apache 2.0许可证许可，对应许可证文本可查阅HiSpark ModelZoo根目录。
