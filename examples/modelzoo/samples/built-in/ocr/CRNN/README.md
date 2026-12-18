# 基于CRNN网络实现文字识别
- [概述](#ZH-CN_TOPIC_0000001172161501)

    - [输入输出数据](#section540883920406)
    - [目录结构](#section540883920407)

- [环境准备](#ZH-CN_TOPIC_0000001126281702)

- [模型推理](#ZH-CN_TOPIC_0000001172201570)

  - [快速开始(推荐)](#section4622531142816)
  - [安装依赖](#section183221994410)
  - [准备数据集](#section183221994411)
  - [模型转化](#section741711594517)
  - [精度&性能评估](#section741711594518)

- [模型推理性能&精度](#ZH-CN_TOPIC_0000001172201573)

  ------

# 概述<a name="ZH-CN_TOPIC_0000001172161501"></a>

CRNN是卷积循环网络，本模型是基于其的英文场景文本识别模型，可识别数字与小写字母（0-9a-z）。
- 参考实现：

  ```
  https://github.com/bgshih/crnn （官方实现，Lua Torch）
  https://github.com/meijieru/crnn.pytorch （官方实现的 PyTorch 移植版，本样例模型定义与预训练权重来源）
  ```

## 输入输出数据<a name="section540883920406"></a>

- 输入数据

  | 输入数据 | 数据类型 | 大小             | 数据排布格式 |
  | -------- | -------- | ---------------- | ------------ |
  | image    | GRAY_FP32 | 1 x 1 x 32 x 100 | NCHW         |

- 输出数据

  | 输出数据 | 数据类型 | 大小   |
  | -------- | -------- | ------ |
  | class    | FP32     | 26x1x37 |

  输出为 26 个时间步（T = 100/4 + 1）上 37 类（0-9a-z + blank）的分类得分，经 CTC 解码得到识别字符串。

## 目录结构<a name="section540883920407"></a>

样例代码结构如下所示。

```
├── crnn.pytorch            //PyTorch 参考实现（模型定义来源，get_calibration_file.sh 克隆）
├── data
│   ├── cfg.txt             //前后处理配置（缩放尺寸/时间步/结果保存路径）
│   ├── demo.png           //官方演示图（get_calibration_file.sh 下载，量化校准/单图测试）
│   ├── demo2.jpg          //官方演示图（get_calibration_file.sh 下载，量化校准/单图测试）
│   ├── ...            //测试数据

├── datasets
│   ├── IIIT5K            //数据集

├── process
│   ├── crnn_process.cpp   //前后处理实现（自包含，不依赖common的CRNN映射）
│   ├── crnn_process.h     //CrnnParam配置结构与CrnnProcess处理类

├── script
│   ├── pth2onnx.py     //pth转换onnx脚本
│   ├── accuracy.py     //精度计算脚本
│   ├── generate_quant_bin.py     //atc量化文件工具
│   ├── decode_result_txt.py     //结果可视化脚本

├── src
│   ├── acl.json         //系统初始化的配置文件
│   ├── CMakeLists.txt         //编译脚本
│   ├── main.cpp     //资源初始化/销毁相关函数的实现文件

├── model
│   ├── ...	//模型文件

├── CMakeLists.txt    //编译脚本，调用src目录下CMakeLists文件
├── *.json			//模型信息
├── LICENSE			//模型LICENSE
```

# 推理环境准备<a name="ZH-CN_TOPIC_0000001126281702"></a>

1. 执行命令查看芯片名称。
    ```
    cat /proc/umap/sys
    #该设备芯片名为SS928V100 （自行替换）
    回显如下：
    [SYS] Version: [SS928V100XXXXXXXXX]
    ```

2、该模型需要以下环境

  **表 1** 版本配套表

| 芯片型号  | 算力引擎   | soc_version | 环境准备指导  | CANN包版本 | 编译工具链 | 板端OS  | SDK  |
| --------- | ------- | -----------| ------------ | ---------- | ---------- | --- | ---- |
| Hi3403V100 | SVP_NNN | SS928V100   | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) | [SVP_NNN_PC_V1.0.6.0](https://hispark-obs.obs.cn-east-3.myhuaweicloud.com/SVP_NNN_PC_V1.0.6.0.tgz)  |  [clang 15.0.4](https://gitcode.com/HiSpark/pegasus/blob/Beta-v0.9.1/docs/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97.md#241%E5%AE%89%E8%A3%85clang%E4%BA%A4%E5%8F%89%E7%BC%96%E8%AF%91%E5%99%A8)  | [OpenHarmony](https://gitcode.com/HiSpark/pegasus/blob/Beta-v0.9.1/docs/Hi3403V100%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA%E6%8C%87%E5%8D%97.md)   | [ss928v100_clang](https://gitcode.com/HiSpark/ss928v100_clang/tree/Beta-v0.9.1/) |
| Hi3403V100 | SVP_NNN    | SS928V100        | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) |  [SVP_NNN_PC_V1.0.6.0](https://hispark-obs.obs.cn-east-3.myhuaweicloud.com/SVP_NNN_PC_V1.0.6.0.tgz)  |  aarch64-mix210-linux-gcc |  Linux | SS928 V100R001C02SPC022 |
| Hi3403V100 | NNN     | OPTG        | [推理环境准备](https://gitcode.com/HiSpark/modelzoo/blob/master/docs/Hi3403V100%E5%BC%80%E5%8F%91%E7%8E%AF%E5%A2%83%E6%90%AD%E5%BB%BA.md) |  5.30.t11.7.b110  |  aarch64-mix210-linux-gcc |  Linux | SS928 V100R001C02SPC022                                                       |

# 模型推理<a name="ZH-CN_TOPIC_0000001172201570"></a>

## 快速开始<a name="section4622531142816"></a>

### 获取本仓源码

备注：以下所有命令均在模型目录下执行

### 获取om模型文件

网站上提供转化成功的om模型文件，可以从[网站](https://modelzoo.hispark.hisilicon.com/)上进行下载。

创建`model`文件夹，并将om模型文件移动到`./model`目录下。
```
model
├── crnn.om        # SVP_NNN引擎（a8w8量化）
└── crnn_nnn.om    # NNN引擎（fp16）
```
备注：若需要体验om模型转化过程，请参考[安装依赖](#section183221994410)和[模型转化](#section741711594517)章节。

### 编译代码和运行应用

#### 编译代码

1. 切换到样例目录，创建目录用于存放编译文件，例如，本文中，创建的目录为`build`。
    ```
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
    cmake ../src -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../../../../common/cmake/toolchain_aarch64_ohos.cmake -DSOC_VERSION=SS928V100
    ```

3. 执行**make**命令，生成的可执行文件main在“../out“目录下。

4. （可选）编译NNN引擎版本。NNN与SVP引擎的可执行文件需分别编译，注意NNN版编译产物同样输出为`../out/main`，会覆盖SVP版，编译完成后必须重命名保留：
    ```
    # NNN版：环境变量指向NNN版CANN（arm64-lmixlinux200），编译产物重命名为main_nnn
    mkdir -p build_nn && cd build_nnn
    export NPU_INCLUDE_PATH=${CANN_NNN}/arm64-lmixlinux200/runtime/include/acl
    export NPU_LIB_PATH=${CANN_NNN}/arm64-lmixlinux200/runtime/lib64/stub
    cmake ../src -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=../../../../common/cmake/toolchain_aarch64_linux.cmake -DSOC_VERSION=OPTG
    make
    cd .. && mv out/main out/main_nnn
    ```
    板端运行时SVP引擎使用`out/main` + `model/crnn.om`，NNN引擎使用`out/main_nnn` + `model/crnn_nnn.om`。


#### 运行应用

1. 将modelzoo代码上传到板端运行环境。
2. 以运行用户登录板端运行环境。
3. 切换到可执行文件main所在的目录，给该目录下的main文件加执行权限。

    ```
    chmod +x main
    ```

4. 切换到可执行文件main所在的目录，运行可执行文件。测试图片上模型推理命令参考：
    
    ```
    # SVP_NNN引擎
    ./main --acl ../src/acl.json --model ../model/crnn.om --input ../data/file_list_1.json
    # NNN引擎
    ./main_nnn --acl ../src/acl.json --model ../model/crnn_nnn.om --input ../data/file_list_1.json
    ```

    前后处理参数由`data/cfg.txt`配置（运行时自动读取），无需改代码即可调整：
    | 配置项 | 说明 | 默认值 |
    | ------ | ---- | ------ |
    | resize_width / resize_height | 预处理缩放尺寸（灰度图） | 100 / 32 |
    | time_step | 输出时间步数（T = resize_width/4 + 1） | 26 |
    | save_result_bin | 原始logits保存目录（供Python精度评估），空则不保存 | ../out/result/bin |
    | save_result_txt | CTC解码文本保存目录，空则不保存 | ../out/result/txt |

    备注：若需要在数据集上进行精度评估，需要参考[安装依赖](#section183221994410)、[准备数据集](#section183221994411)和[精度&性能评估](#section741711594518)章节；若想可视化推理结果可按照[精度&性能评估](#section741711594518)章节中`4. 可视化推理结果`执行。

## 安装依赖<a name="section183221994410"></a>

```
# 建议使用 Python 3.7.5
pip3 install -r requirements.txt
```

## 准备数据集<a name="section183221994411"></a>

1. 获取原始数据集。（解压命令参考tar –xvf *.tar与 unzip *.zip）
    ```
    # 创建数据集文件夹
    mkdir datasets
    ```
   本模型使用[IIIT5K](https://cvit.iiit.ac.in/research/projects/cvit-projects/the-iiit-5k-word-dataset)数据集的test分割进行推理测试。用户自行获取数据集（官网下载`IIIT5K-Word_V3.0.tar.gz`），解压后将`IIIT5K`目录上传到样例`datasets`路径下。数据集目录结构如下所示（标签为MATLAB格式`testdata.mat`，无需手工转换，`accuracy.py --gen-list`会自动导出）：

   ```
   datasets
   |    IIIT5K/
   |    |   |-- test/
   |    |   |     |-- 1002_1.png
   |    |   |     |-- ...
   |    |   |-- train/
   |    |   |-- testdata.mat
   |    |   |-- traindata.mat
   |    |   |-- lexicon.txt
   ...
   ```

   数据集使用声明（来自IIIT5K官方页面）：若使用该数据集，请引用以下论文。
   ```
   @InProceedings{MishraBMVC12,
     author    = "Mishra, A. and Alahari, K. and Jawahar, C.~V.",
     title     = "Scene Text Recognition using Higher Order Language Priors",
     booktitle = "BMVC",
     year      = "2012",
   }
   ```

2. 生成量化文件
    ```
    cd script
    python3 generate_quant_bin.py
    cd ../
    ```
   脚本自动在`data/preprocess/bin`下生成量化校准文件（2张官方demo图 + 12张合成字母数字图，共14个bin），并在`data/calib`下保存对应原图。

   备注：若要在IIIT5K全量数据上评估精度，还需执行`python3 accuracy.py --gen-list`（见[精度&性能评估](#section741711594518)章节），该步骤会将数据集PNG批量转换为JPG（板端opencv库不含PNG解码器，JPG转换质量95对文本图像精度影响可忽略，实测PC端基线80.23%→80.27%）。


## 模型转化<a name="section741711594517"></a>

使用PyTorch将模型权重文件.pth转换为.onnx文件，再使用ATC工具将.onnx文件转为离线推理模型文件.om文件。

1. 获取参考实现源码与权重。
    ```
    chmod +x get_calibration_file.sh
    ./get_calibration_file.sh
    ```
   该脚本会克隆PyTorch参考实现`meijieru/crnn.pytorch`到样例目录，下载预训练权重`crnn.pth`到`model`目录（权重由参考实现作者从官方Lua模型转换得到），并下载官方演示图`demo.png`/`demo2.jpg`到`data`目录（量化校准与单图测试用）。官方原始实现（Lua Torch）见[bgshih/crnn](https://github.com/bgshih/crnn)，本样例不直接使用其代码。

2. 导出onnx文件。

    使用./script/pth2onnx.py导出onnx文件（基于`crnn.pytorch/models/crnn.py`的模型定义，静态输入 1x1x32x100，输出 26x1x37，opset 9）。
    ```
    cd script
    python3 pth2onnx.py
    cd ../
    ```

3. 使用ATC工具将ONNX模型转OM模型。

    执行ATC命令。
    1. Hi3403V100 SVP_NNN上的om模型转换命令
        ```
        atc --framework=5 --model="./model/crnn.onnx" --input_shape="input:1,1,32,100" --out_nodes="/rnn/rnn.1/Reshape_1:0" --output="./model/crnn" --image_list="./data/preprocess/bin/demo.bin;./data/preprocess/bin/demo2.bin;./data/preprocess/bin/synthetic_00.bin;./data/preprocess/bin/synthetic_01.bin;./data/preprocess/bin/synthetic_02.bin;./data/preprocess/bin/synthetic_03.bin;./data/preprocess/bin/synthetic_04.bin;./data/preprocess/bin/synthetic_05.bin;./data/preprocess/bin/synthetic_06.bin;./data/preprocess/bin/synthetic_07.bin;./data/preprocess/bin/synthetic_08.bin;./data/preprocess/bin/synthetic_09.bin;./data/preprocess/bin/synthetic_10.bin;./data/preprocess/bin/synthetic_11.bin" --soc_version=SS928V100 --compile_mode=6 --quant_mode=1        
        ```
    2. Hi3403V100 NNN上的om模型转换命令
        ```
        # NNN引擎的atc（5.30.txx dlite安装）需先补齐环境变量，CANN_NNN替换为NNN版CANN安装根目录
        source ${CANN_NNN}/x86_64-linux/atc/bin/setenv.bash
        export ASCEND_OPP_PATH=${CANN_NNN}/x86_64-linux/opp
        export LD_LIBRARY_PATH=${CANN_NNN}/x86_64-linux/runtime/lib64/stub:${CANN_NNN}/x86_64-linux/runtime/lib64:${CANN_NNN}/x86_64-linux/atc/lib64:${LD_LIBRARY_PATH}

        atc --framework=5 --model="./model/crnn.onnx" --input_shape="input:1,1,32,100" --output="./model/crnn_nnn" --out_nodes="/rnn/rnn.1/Reshape_1:0" --enable_small_channel=1 --enable_single_stream=true --soc_version=OPTG
        ```
   
        运行成功后SVP_NNN引擎生成`model/crnn.om`（a8w8量化），NNN引擎生成`model/crnn_nnn.om`（fp16）。

        参数说明：
      
        - --framework：5代表ONNX模型。
        - --model：为ONNX模型文件。
        - --input_shape：输入数据的shape。
        - --output：输出的OM模型。
        - --out_nodes: 模型输出节点。
        - --image_list: 量化校准数据。数据获取参考[准备数据集](#section183221994411)章节。
        - --enable_small_channel:使能small channel优化。
        - --enable_single_stream:推理时使用一条stream。
        - --soc_version：处理器型号。

        备注：onnx统一使用opset 9导出（`pth2onnx.py`已内置）。NNN引擎的atc不支持opset 11的onnx解析，SVP与NNN引擎均兼容opset 9。
        

## 精度&性能评估<a name="section741711594518"></a>

1.  生成数据集清单并登录到板端运行环境，切换到可执行文件main所在的目录，运行可执行文件。

    ```
    # PC端生成板端推理清单（数据集就绪后执行一次）
    cd script
    python3 accuracy.py --gen-list
    cd ../
    ```
   `--gen-list`会自动完成三件事：从`datasets/IIIT5K/testdata.mat`导出标签到`data/test_label.txt`；将`datasets/IIIT5K/test/`下的PNG批量转换为JPG（板端opencv库无PNG解码器）；生成3000张测试图的板端清单`data/file_list.json`。

    ```
    # 板端执行推理（SVP_NNN引擎）
    ./main --acl ../src/acl.json --model ../model/crnn.om --input ../data/file_list.json
    # 板端执行推理（NNN引擎）
    ./main_nnn --acl ../src/acl.json --model ../model/crnn_nnn.om --input ../data/file_list.json
    ```
   推理结果文本保存在`out/result/txt`，原始logits保存在`out/result/bin`。

2. 精度验证。

    板端推理完成后，将`out/result`目录同步回PC端样例目录，执行下面指令

    ```
    cd script
    python3 accuracy.py
    cd ../
    ```

3. 验证om模型的性能，参考命令如下：

    ```
    ./main --acl ../src/acl.json --model ../model/crnn.om --input ../data/file_list_1.json
    ```
    参数说明：(此模式下，file_list_1.json只放一张图片, 其中loop设为100)

    - --model：om模型路径。
    - --output:  后处理后结果所在位置
    - --model: 模型所在位置

    在板端会输出显示执行时间与帧率。

4. 可视化推理结果
    将模型推理结果可视化为文本，保存到`out/result/decoded_txt`对应文件。
    ```
    # 确保 ./get_calibration_file.sh 已经成功执行
    python script/decode_result_txt.py
    ```

# 模型推理性能&精度<a name="ZH-CN_TOPIC_0000001172201573"></a>

调用ACL接口推理计算，CRNN模型的性能和精度参考下列数据。

| 芯片型号    | Batch Size | 数据集   | 精度指标 |性能(fps) |
| ----------- | ---------- | -------- | ------------------ |----------- |
| Hi3403V100 SVP_NNN | 1          | IIIT5K test (3000张) | 80.57% (2417/3000) | 112.58 |
| Hi3403V100 NNN | 1              | IIIT5K test (3000张) | 80.23% (2407/3000) | 13.26 |

板端实测明细（性能模式单图长跑稳定值）：

| 芯片型号 | 耗时（ms） | 性能（fps） | 单帧内存带宽（MB） | 内存（MB） |
| -------- | ---------- | ----------- | ------------------ | ---------- |
| Hi3403V100 SVP_NNN | 8.88 | 112.58 | 6.132（atc_perf.csv DDR读写总量） | 30.039（运行时NPU侧MMB实测） |
| Hi3403V100 NNN | 75.42 | 13.26 | 待补充profiling数据 | 51.980（运行时NPU侧MMB实测） |

单图数值对比说明（demo2.jpg，输出26x1x37 logits）：

| 引擎 | 数值差异（vs onnx FP32） | argmax一致 | 解码结果 |
| ---- | ------------------------ | ---------- | -------- |
| PC onnx(FP32) 基准 | - | - | shakeshack |
| SVP_NNN（a8w8量化om） | mean rel diff 2.2% | 24/26 | shakeshack |
| NNN（fp16 om） | mean rel diff 0.16% | 26/26 | shakeshack |

SVP引擎2个时间步的top-1翻转均发生在基准top1-top2差距小于1的模糊时间步，且被相邻时间步的同类输出兜底，经CTC去重合并后解码文本与基准完全一致，属a8w8量化模型正常现象。

三方全量精度对比（IIIT5K test 全量 3000 张，lexicon-free，大小写不敏感比较）：

| 平台 | 精度 | 正确数 | 与 PC 基线差 |
| ---- | ---- | ------ | ------------ |
| PC onnx FP32（基线） | 80.27% | 2408/3000 | — |
| 板端 SVP_NNN（a8w8） | 80.57% | 2417/3000 | +0.30pp |
| 板端 NNN（fp16） | 80.23% | 2407/3000 | −0.04pp |

掉点分析：SVP 量化致错 16 张 vs 量化偶好 25 张（净 +9），NNN fp16 致错 7 张 vs 偶好 6 张（净 −1），差异均在 ±0.3pp 量化噪声内；567~586 张共同错误为 37 类 lexicon-free 模型能力边界（字形模糊/低分辨率/艺术字体），与单图冒烟观察的"模糊时间步 top1-top2 翻转被 CTC 兜底"机制一致，无系统性结构错误。

参考论文报告的精度（CRNN 原论文，GPU PyTorch）：IIIT5K lexicon-free 准确率 **78.2%**（Shi et al., TPAMI 2017，[arXiv:1507.05717](https://arxiv.org/abs/1507.05717) Table 2）。本样例实现 80.2%~80.6%，高于官方论文基线约 2pp，量化未引入实质精度损失。

# 免责声明

## 致ModelZoo使用者
* HiSpark ModelZoo提供的模型仅供您用于非商业目的。
* HiSpark ModelZoo仅提供公共数据集下载、模型下载和预处理脚本。这些数据集和模型不属于ModelZoo，ModelZoo也不对其质量或维护负责。请确保您具有这些数据集和模型的使用许可，如您因使用数据集和模型产生侵权纠纷，海思不承担任何责任。
* 如您在使用ModelZoo模型过程中，发现任何问题（包括但不限于功能问题、合规问题），请在gitcode提交issue，我们将及时审视并解决。

## 致数据集、模型所有者
如果您不希望您的数据集、模型公布在ModelZoo上或希望更新ModelZoo中属于您的数据集、模型，请在gitcode提交issue，我们将根据您的issue删除或更新相关数据集、模型。衷心感谢您对HiSpark ModelZoo的理解与贡献。

## License声明
HiSpark ModelZoo提供的模型，如模型目录下存在License的，以该License为准。如模型目录下不存在License的，以Apache 2.0许可证许可，对应许可证文本可查阅HiSpark ModelZoo根目录。
