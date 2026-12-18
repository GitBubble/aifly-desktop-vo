# 基于YOLOv9s网络实现目标检测

- [概述](#ZH-CN_TOPIC_0000001172161501)

    - [输入输出数据](#section540883920406)
    - [目录结构](#section540883920407)

- [环境准备](#ZH-CN_TOPIC_0000001126281702)

- [模型推理](#ZH-CN_TOPIC_0000001126281700)

  - [快速开始(推荐)](#section4622531142816)
  - [安装依赖](#section183221994410)
  - [准备数据集](#section183221994411)
  - [模型转化](#section741711594517)
  - [精度&性能评估](#section741711594518)

- [模型推理性能&精度](#ZH-CN_TOPIC_0000001172201573)

  ------

# 概述<a name="ZH-CN_TOPIC_0000001172161501"></a>

YOLOv9s 是 Ultralytics 推出的目标检测模型，采用了 GELAN 架构和 PGI 训练策略。相比于之前的版本，YOLOv9 在保持高效推理的同时，通过可编程梯度信息（PGI）进一步提升了检测精度。该模型在 COCO 数据集上进行了训练和验证。

- 参考实现：

  ```
  https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v9/yolov9s.yaml
  ```

## 输入输出数据<a name="section540883920406"></a>

- 输入数据

  | 输入数据 | 数据类型 | 大小             | 数据排布格式 |
  | -------- | -------- | ---------------- | ------------ |
  | images  | RGB_FP32 | 1 x 3 x 640 x 640 | NCHW         |

- 输出数据

  | 输出数据 | 数据类型 | 大小        | 数据排布格式        |
  | -------- | -------- | ----------- | ----------- |
  | output0  | FP32     | 1 x 84 x 8400 | NCHW |

## 目录结构<a name="section540883920407"></a>

样例代码结构如下所示。

```
├── out
│   ├── preprocess        //C++预处理结果
│   ├── result            //C++模型推理结果和后处理结果
├── data
│   ├── cfg.txt           //参数配置文件
│   ├── file_list.json    //输入图片路径
│   ├── file_list_1.json  //输入图片路径, 单张循环测试FPS
├── process
│   ├── yolov9s_process.cpp  //模型前处理、后处理实现
│   ├── yolov9s_process.h
├── script
│   ├── yolov9s_preprocess.py     //数据预处理脚本
│   ├── yolov9s_evaluate.py       //精度评估脚本
│   ├── export_onnx.py            //ONNX 导出脚本
├── src
│   ├── CMakeLists.txt    //编译脚本
│   ├── main.cpp          //模型运行CPP函数入口
├── model
│   ├── ...           //模型文件
├── LICENSE           //模型LICENSE
```

# 推理环境准备<a name="ZH-CN_TOPIC_0000001126281702"></a>

1. 执行命令查看芯片名称。

   ```
   cat /proc/umap/sys
   #该设备芯片名为SS928V100 （自行替换）
   回显如下：
   [SYS] Version: [SS928V100XXXXXXXXX]
   ```

2. 该模型需要以下环境

  **表 1** 版本配套表

| 芯片型号  | 算力引擎 | soc_version | 环境准备指导  | CANN包版本 | 编译工具链 | 板端OS  | SDK  |
| --------- | ------- | -----------| ------------ | ---------- | ---------- | --- | ---- |
| Hi3403V100 | SVP_NNN | SS928V100   | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) | [SVP_NNN_PC_V1.0.6.0](https://hispark-obs.obs.cn-east-3.myhuaweicloud.com/SVP_NNN_PC_V1.0.6.0.tgz)  |  [clang 15.0.4](https://gitcode.com/HiSpark/Hi3403V100/blob/master/docs/zh-CN/get-started/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97.md#241%E5%AE%89%E8%A3%85clang%E4%BA%A4%E5%8F%89%E7%BC%96%E8%AF%91%E5%99%A8)  | [OpenHarmony](https://gitcode.com/HiSpark/Hi3403V100/blob/master/docs/zh-CN/get-started/Hi3403V100环境搭建指南/Hi3403V100环境搭建指南.md)  | [ss928v100_clang](https://gitcode.com/HiSpark/ss928v100_clang/tree/Beta-v0.9.1/) |
| Hi3403V100 | SVP_NNN    | SS928V100        | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) |  [SVP_NNN_PC_V1.0.6.0](https://hispark-obs.obs.cn-east-3.myhuaweicloud.com/SVP_NNN_PC_V1.0.6.0.tgz)  |  aarch64-mix210-linux-gcc |  Linux  | SS928 V100R001C02SPC022 |
| Hi3403V100 | NNN     | OPTG        | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) |  5.30.t14.7.b140  |  aarch64-mix210-linux-gcc |  Linux |  SS928 V100R001C02SPC022  |

  **表 2** 版本配套表

| 芯片型号  | 算力引擎 | soc_version | 环境准备指导   | 板端OS  | SDK  |
| --------- | ------- | -----------| ------------ | --- | ---- |
| Hi3516CV610 | SVP_NNN    | Hi3516CV610        | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3516CV610%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md)  |  Linux | [Hi3516CV610 SDK](https://gitcode.com/HiSpark/Hi3516CV610/releases/tag_V2.1.0_Beta) 

# 模型推理<a name="ZH-CN_TOPIC_0000001126281700"></a>

## 快速开始（推荐）<a name="section4622531142816"></a>

### 获取本仓源码

备注：以下所有命令均在模型目录下执行

### 获取om模型文件

网站上提供转化成功的om模型文件，可以从[网站](https://modelzoo.hispark.hisilicon.com/)上进行下载。

创建`model`文件夹，并将om模型文件移动到`./model`目录下。
```
mkdir -p model
```
备注：若需要体验om模型转化过程，请参考[安装依赖](#section183221994410)、[准备数据集](#section183221994411)和[模型转化](#section741711594517)章节。

### 编译代码和运行应用

#### 编译代码

1. 切换到样例目录，创建目录用于存放编译文件，例如，本文中，创建的目录为`build`。
    ```
    mkdir -p build
    ```

2. 切换到`build`目录，执行**cmake**生成编译文件。

    当开发环境与运行环境操作系统架构不同时，执行以下命令进行交叉编译。

    "../src"表示CMakeLists.txt文件所在的目录，请根据实际目录层级修改。

    例如，开发环境为X86架构、运行环境为ARM架构时，执行以下命令进行交叉编译。交叉编译工具链按运行环境操作系统，可选toolchain_aarch64_linux.cmake或toolchain_aarch64_ohos.cmake；SOC_VERSION按算力引擎可选SS928V100或OPTG，请根据运行环境和算力引擎平台选择。
    ```
    cd build
    cmake ../src -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=${toolchain.cmake} -DSOC_VERSION=${soc_version}
    ```
    比如
    ```
    cmake ../src -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../../../../common/cmake/toolchain_aarch64_ohos.cmake -DSOC_VERSION=SS928V100
    ```

3. 执行**make**命令，生成的可执行文件main在"./out"目录下。


#### 运行应用

1. 将modelzoo代码上传到板端运行环境。
2. 以运行用户登录板端运行环境。
3. 切换到可执行文件main所在的目录，给该目录下的main文件加执行权限。

    ```
    chmod +x main
    ```

4. 切换到可执行文件main所在的目录，运行可执行文件。测试图片上模型推理命令参考：
    
    ```bash
    cd ${your_path}/modelzoo/samples/samples_GPL/built-in/yolov9s/out
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:${your_path}/modelzoo/samples/samples_GPL/opensource/opencv/lib"
    ./main --model ../model/yolov9s.om  --input ../data/file_list.json
    ```
    图片推理结果会保存在 `out/result/txt` 目录下。

    备注：若需要在COCO全量验证集上进行精度评估，需要参考[安装依赖](#section183221994410)、[准备数据集](#section183221994411)和[精度&性能评估](#section741711594518)章节。

## 安装依赖<a name="section183221994410"></a>

1. 获取 YOLOv9 (Ultralytics) 源码

   ```bash
   cd samples/samples_GPL/built-in/yolov9s/
   git clone https://github.com/ultralytics/ultralytics.git -b v8.4.10 --depth=1
   cd ultralytics
   pip3 install -e .
   cd  ..
   ```

2. 安装依赖。

   ```bash
   # 建议使用Python 3.9.23
   pip3 install -r requirements.txt
   ```

## 准备数据集<a name="section183221994411"></a>

1. 获取原始数据集。
   该模型使用 [COCO2017数据集](https://cocodataset.org/#download) 进行训练和验证。

   在 `samples/samples_GPL/built-in/yolov9s/` 目录下创建 `datasets` 文件夹，
   将下载的 COCO 数据集解压到该目录。
   
   数据集结构如下：

    ```
    datasets/coco/
    |-- images/
    |   |-- val2017/         # 验证集图片
    |-- labels/
    |   |-- val2017/         # 验证集标签（YOLO txt格式）
    |-- annotations/         # 标注文件
    |   |-- instances_val2017.json
    ...
    ```

    备注：
    - 数据集需放在板端可访问的路径下（NFS 共享目录内）。
    - 若只有 COCO json 标注而无 `labels/val2017/` 下的 YOLO txt 标签，可使用 ultralytics 官方转换工具生成（评估脚本依赖 YOLO txt 标签）：
      ```
      python -c "from ultralytics.data.converter import convert_coco; convert_coco(labels_dir='datasets/coco/annotations', save_dir='datasets/coco', use_segments=False, use_keypoints=False, cls91to80=True)"
      ```
    - 精度评估使用样例根目录的 `coco.yaml` 作为数据集配置（path 指向 datasets/coco）。

2. 生成文件集file_list.json，将原始数据集图片地址转换为模型的输入数据。

    执行 ../../../../utils/generate_file_list.py 脚本，完成数据预处理，生成的file_list.json在data目录下。

    ```
    python3 ../../../../utils/generate_file_list.py ${dataset_path}
    ```
    例如:
    ```
    python3 ../../../../utils/generate_file_list.py datasets/coco/images/val2017/
    ```

    备注：data/file_list.json中默认只有3张示例图片。执行上述命令后，会生成包含全量数据集的file_list.json。

## 模型转化<a name="section741711594517"></a>

使用 Ultralytics 导出 ONNX，再使用 ATC 工具转为 OM 模型。

1. 导出onnx。

   在 `samples/samples_GPL/built-in/yolov9s` 目录下执行，生成 `model/yolov9s.onnx` 文件。

   备注：需先获取 `yolov9s.pt` 权重文件（可从 [Ultralytics 官方](https://github.com/ultralytics/assets/releases) 下载）并放入 `model/` 目录。

   ```sh
   mkdir model && cd model
   python ../script/export_onnx.py
   cd ..
   ```

2. 生成模型校准数据。
   
      选取几张图片生成模型校准数据，引用的图片数据默认在samples/samples_GPL/built-in/yolov9s/data/file_list.json中描述（当前包含示例图片，用于量化校准已足够）。校准数据文件默认保存在out/preprocess/bin目录下。

      ```sh
      cd script/
      python yolov9s_preprocess.py
      cd ..
      ```

3. 使用 ATC 工具将 ONNX 模型转 OM 模型。

      Hi3403V100 SVP_NNN 上的 om 模型转换命令

      ```bash
      # 需确保 out/preprocess/bin 下有用于量化的校准数据，或去掉 --image_list 参数
      # 如果包含--image_list参数，需指定一个真实存在的 bin 文件路径（例如 out/preprocess/bin/000000000139.bin），请检查实际生成的文件名
      atc --framework=5 --model="model/yolov9s.onnx" --input_shape="images:1,3,640,640" --output="model/yolov9s" --soc_version=SS928V100 --image_list="out/preprocess/bin/000000000139.bin;out/preprocess/bin/000000000285.bin;out/preprocess/bin/000000000632.bin" --compile_mode=6
      ```
      
      Hi3403V100 NNN上的 om 模型转换命令
      ```
      atc --framework=5 --model="model/yolov9s.onnx" --input_format="NCHW" --input_shape="images:1,3,640,640" --input_fp16_nodes="images" --output="./model/yolov9s" --enable_single_stream=true --soc_version=OPTG
      ```

      Hi3516CV610 SVP_NNN 上的 om 模型转换命令

      ```bash
      # 需确保 out/preprocess/bin 下有用于量化的校准数据，或去掉 --image_list 参数
      # 如果包含--image_list参数，需指定一个真实存在的 bin 文件路径（例如 out/preprocess/bin/000000000139.bin），请检查实际生成的文件名
      atc --framework=5 --model="model/yolov9s.onnx" --input_shape="images:1,3,640,640" --output="model/yolov9s" --soc_version=Hi3516CV610 --image_list="out/preprocess/bin/000000000139.bin;out/preprocess/bin/000000000285.bin;out/preprocess/bin/000000000632.bin" --high_precision_layer="/model.22/dfl/conv/Conv;/model.22/cv2.0/cv2.0.2/Conv;/model.22/cv2.1/cv2.1.2/Conv;/model.22/cv2.2/cv2.2.2/Conv;/model.22/cv3.0/cv3.0.2/Conv;/model.22/cv3.1/cv3.1.2/Conv;/model.22/cv3.2/cv3.2.2/Conv" --compile_mode=5
      ```
      运行成功后生成 `model/yolov9s.om` 模型文件。

      参数说明：
      
      - --framework：5代表ONNX模型。
      - --model：为ONNX模型文件。
      - --input_shape：输入数据的shape。
      - --output：输出的OM模型。
      - --image_list: 量化校准数据。
      - --enable_single_stream:推理时使用一条stream。
      - --soc_version：处理器型号。

## 精度&性能评估<a name="section741711594518"></a>

1. 登录到板端运行环境，切换到可执行文件main所在的目录，执行数据集上推理命令。

    ```bash
    cd ${your_path}/modelzoo/samples/samples_GPL/built-in/yolov9s/out
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:${your_path}/modelzoo/samples/samples_GPL/opensource/opencv/lib"
    ./main --model ../model/yolov9s.om  --input ../data/file_list.json
    ```
    图片推理结果会保存在 `out/result/bin` 目录下。

2. 精度验证。

   在服务器使用 `script/yolov9s_evaluate.py` 进行精度评估（在样例根目录执行，`--model` 指向 yolov9s.pt 权重文件，`--data` 使用样例根目录的 coco.yaml）。

   ```bash
   python script/yolov9s_evaluate.py --input out/result/txt/ --model model/yolov9s.pt --data coco.yaml
   ```
   
   Hi3403V100 SVP_NNN平台上精度结果：
   
   ```
   ============================================================
   Class                | mAP@0.5    | mAP@0.5:0.95
   ------------------------------------------------------------
   ALL                  | 0.613      | 0.456     
   ============================================================
   ```
   
   Hi3403V100 NNN平台上精度结果：
   
   ```
   ============================================================
   Class                | mAP@0.5    | mAP@0.5:0.95
   ------------------------------------------------------------
   ALL                  | 0.615      | 0.459     
   ============================================================
   ```

   Hi3516CV610 SVP_NNN平台上精度结果：
   
   ```
   ============================================================
   Class                | mAP@0.5    | mAP@0.5:0.95
   ------------------------------------------------------------
   ALL                  | 0.614      | 0.453
   ============================================================
   ```

3. 验证om模型的性能，参考命令如下：

    ```sh
    cd ${your_path}/modelzoo/samples/samples_GPL/built-in/yolov9s/out
    ./main --model ../model/yolov9s.om  --input ../data/file_list_1.json
    ```

    参数说明：
    - --model：om模型文件路径。
    - --input: 输入图片路径文件，将file_list_1.json的loop参数设置为300

    file_list_1.json中的配置代表对一张输入图片重复推理300次，程序执行时会在板端会输出打印推理的平均时间和帧率。

# 模型推理性能&精度<a name="ZH-CN_TOPIC_0000001172201573"></a>

调用ACL接口推理计算，模型的性能和精度参考下列数据。

| 芯片型号    | Batch Size | 数据集   | mAP@0.5 | mAP@0.5:0.95 | 性能(fps) |
| ----------- | ---------- | -------- | ------- | ------------- | --------- |
| Hi3403V100 SVP_NNN | 1          | COCO2017 | 61.3%   | 45.6%         | 35.48     |
| Hi3403V100 NNN     | 1          | COCO2017 | 61.5%   | 45.9%         | 18.07     |
| Hi3516CV610 SVP_NNN | 1          | COCO2017 | 61.4%   | 45.3%         | 6.84     |


# 免责声明

## 致ModelZoo使用者
* HiSpark ModelZoo提供的模型仅供您用于非商业目的。
* HiSpark ModelZoo仅提供公共数据集下载、模型下载和预处理脚本。这些数据集和模型不属于ModelZoo，ModelZoo也不对其质量或维护负责。请确保您具有这些数据集和模型的使用许可，如您因使用数据集和模型产生侵权纠纷，海思不承担任何责任。
* 如您在使用ModelZoo模型过程中，发现任何问题（包括但不限于功能问题、合规问题），请在gitcode提交issue，我们将及时审视并解决。

## 致数据集、模型所有者
如果您不希望您的数据集、模型公布在ModelZoo上或希望更新ModelZoo中属于您的数据集、模型，请在gitcode提交issue，我们将根据您的issue删除或更新您的数据集、模型。衷心感谢您对ModelZoo的理解和贡献。

## License声明
HiSpark ModelZoo提供的模型，如模型目录下存在License的，以该License为准。如模型目录下不存在License的，以Apache 2.0许可证许可，对应许可证文本可查阅HiSpark ModelZoo根目录。