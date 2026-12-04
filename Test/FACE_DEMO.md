# 隐私人脸检索 Demo

本演示展示一个完整的在线流程：64×64 人脸照片经过隐私 ResNet18 提取特征，在秘密共享的 20 人特征库中计算余弦相似度，安全选择最高项，再判断是否通过阈值。页面显示注册照片、待检索照片、各人员分数、最高项及最终匹配结果。每次点击均实际运行两方协议。

代码随 SEC-PPDL 仓库分发。照片、预训练权重、秘密共享文件和运行日志由脚本在使用者本机生成，不需要复制开发机器上的 `/tmp` 文件。首次使用前，需要取得包含本演示代码的仓库版本。

## 1. 环境和 C++ 依赖

使用支持 AES 和 AVX2 的 Linux x86_64 机器、C++17 编译器、CMake 和 Python 3.11–3.13。可以在 Ubuntu 24.04 安装系统工具：

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates build-essential cmake pkg-config libssl-dev python3 python3-venv python3-pip

git clone https://github.com/Tianshi-Xu/SEC-PPDL.git
cd SEC-PPDL
```

从干净检出构建 CPU 依赖。下列补丁只需应用一次；已经按 [Extern/README.md](../Extern/README.md) 构建过依赖时可以跳过本段。

```bash
git submodule update --init Extern/emp-tool Extern/emp-ot Extern/SEAL Extern/hexl
git -C Extern/emp-tool apply ../patch/emp-tool.patch
git -C Extern/emp-ot apply ../patch/emp-ot.patch
git -C Extern/SEAL apply ../patch/seal-ckks.patch

cmake -S Extern/hexl -B Extern/hexl/build \
  -DHEXL_TESTING=OFF -DHEXL_BENCHMARK=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/Extern/hexl/hexl_build"
cmake --build Extern/hexl/build -j8
cmake --install Extern/hexl/build

cmake -S Extern/SEAL -B Extern/SEAL/build \
  -DSEAL_USE_INTEL_HEXL=ON -DSEAL_BUILD_DEPS=OFF \
  -DSEAL_USE_MSGSL=OFF -DSEAL_USE_ZLIB=OFF -DSEAL_USE_ZSTD=OFF \
  -DHEXL_DIR="$PWD/Extern/hexl/hexl_build/lib/cmake/hexl-1.2.6"
cmake --build Extern/SEAL/build -j8
```

首次构建和数据准备需要网络连接，用于取得子模块、依赖、公开照片和模型权重。HEXL 的配置过程还可能下载其构建依赖。

## 2. 安装 Python 依赖并构建演示

以下命令均从仓库根目录执行：

```bash
python3 -m venv .venv-face-demo
source .venv-face-demo/bin/activate
python -m pip install --upgrade pip
python -m pip install -r Test/requirements-face-demo.txt

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_HE_GPU=OFF -DUSE_RANDOM_DEVICE=ON
cmake --build build --target face_search_demo -j8
```

依赖文件固定使用 CPU 版 PyTorch/TorchVision。`USE_RANDOM_DEVICE=ON` 与已测试配置一致，使用随机设备生成 PRG 种子。隐私推理和检索由 C++ 实现；PyTorch 用于准备注册库和导出权重。

## 3. 准备照片、模型和秘密共享特征库

```bash
python Test/prepare_face_demo.py \
  --cache-dir .face-demo/cache \
  --output-dir .face-demo/assets
```

脚本自动下载 [Olivetti 人脸数据](https://scikit-learn.org/stable/datasets/real_world.html#the-olivetti-faces-dataset)和 [TorchVision ResNet18 ImageNet 预训练权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)。Olivetti 是灰度照片，脚本将同一灰度通道复制到三个输入通道。显示的 PNG 与协议输入使用相同像素。

准备过程包括：

1. 选取 20 名注册人员，每人三张注册照；查询照片与注册照不同。
2. 冻结 ResNet18，移除分类头，保留 512 维全局平均池化特征，将推理时的 BatchNorm 折叠进卷积权重。
3. 注册库拥有方在本地提取特征，按照片归一化后对同一人员取平均，再归一化为模板；使用操作系统随机数，将模板拆成两份加法秘密共享。
4. 用单独的照片校准阈值，准备已注册样例 A 和陌生人样例 B。A 是从识别成功且有一定分数间隔的不同照片中挑选的演示样例，这不是独立准确率评测。

注册库构建由拥有方本地完成。在线识别阶段从查询照片开始执行真实隐私 CNN，查询特征不预存进运行文件。

文件结构如下：

```text
.face-demo/
  cache/                       # 下载的公开数据和预训练权重
  assets/
    server/weights.bin         # 服务方的 FP32 卷积权重和偏置
    server/gallery.bin         # 服务方的注册库份额
    client/gallery.bin         # 查询方的注册库份额
    client/query-a.bin         # 查询方的预处理照片输入，非预计算特征
    client/query-b.bin
    public/manifest.json       # 人员顺序、公开阈值和数据来源
    public/images/             # 页面展示用的公开照片
    reference.json             # 准备阶段的明文校验结果，页面运行不读取
    runs/                      # 每次运行的双方日志与 summary.json
```

两方目录以 `0700`、输入及份额文件以 `0600` 权限创建。页面仅提供 `public/` 下的静态文件，模型权重、份额和明文校验文件不通过页面文件接口提供。

## 4. 启动页面

```bash
python Test/run_face_demo.py --assets .face-demo/assets --serve
```

在浏览器打开 <http://127.0.0.1:8787>，选择照片 A，点击“开始隐私识别”。预期最高项为“人员 11”，余弦相似度约 `0.987`，通过约 `0.9644` 的阈值。选择照片 B，会显示各人的分数及最高项，但最终返回“未找到匹配身份”。

当前页面使用 ResNet18 和两个预置查询样例，输入假定已经裁剪并对齐。特征来自冻结的分类预训练模型，示例结果不代表通用人脸识别准确率。

服务运行在远程机器时，可从本机终端建立 SSH 端口转发，再访问本机浏览器：

```bash
ssh -N -L 8787:127.0.0.1:8787 用户名@服务器地址
```

默认使用 16 个 HE 工作线程，并通过本机 TCP 代理模拟每方向 400 Mb/s、20 ms RTT。可以调整为本机网络和较少线程：

```bash
python Test/run_face_demo.py --assets .face-demo/assets --serve \
  --no-wan --he-threads 4 --http-port 8788
```

同一台机器运行多个演示服务时，还需为每个服务指定不同的协议端口，例如 `--port 33500`；服务之间的基础端口至少间隔 20。

## 5. 命令行运行和协议测试

```bash
# 已注册样例：实际执行隐私 CNN、全部分数计算及安全最大值选择。
python Test/run_face_demo.py --assets .face-demo/assets --query a

# 陌生人样例。
python Test/run_face_demo.py --assets .face-demo/assets --query b

# 正分、负分、同分、零范数及阈值拒识等协议检查，无需下载模型或照片。
python Test/run_face_demo.py --checks --no-wan

# 同一组协议检查的 CTest 入口。
ctest --test-dir build --output-on-failure -R '^face_search_protocol$'
```

使用自定义构建目录时，在启动命令中加 `--binary /绝对路径/face_search_demo`。页面服务已运行时，可给独立命令行测试加 `--port 33500`，避免与页面正在执行的任务使用同一端口。

每次运行都会记录 `summary.json`，包含 CNN 时间、检索时间、二者合计时间、包含初始化和模型准备的总耗时、在线通信、初始化通信、VOLE 热身和补充生成通信，以及各人员分数和协议选出的最高项。初始化与补充生成的通信不混入在线通信。

在开发机器上，16 HE 线程和上述 WAN 条件下，展示 20 人全部分数的已注册样例约为：推理加检索 `18.24 s`，包含初始化总计 `26.46 s`，在线通信 `127.21 MiB`。这是该机器的实测值，其他硬件需重新测量。

## 6. 隐私边界和分数含义

演示启动两个独立的本机进程执行两方协议，前端控制器作为查询方界面汇总运行结果。这种启动方式便于展示和性能复现；协议的安全假设仍是两个参与方不串通。独立部署时，应将 `server/` 和 `client/` 目录分别交给对应参与方，在不同主机或信任域中运行；当前 Python 启动器负责本机双进程演示。

在线计算使用 OptiEncode、M&M 转换与截断优化、Ferret VOLE、37 位环和 Q12 定点表示。FP32 预训练权重由 C++ 编码供协议使用。两方不公开查询特征或注册模板。

本演示将**所有人员的分数、最高项及最终是否通过阈值**作为结果，只向查询方返回。分数在隐私协议中按约 `0.001` 的余弦网格计算，最大项也由隐私协议选择。页面负责显示，不使用明文特征重新检索。分数越高表示越相似，不是身份正确的概率。同分时按注册库顺序选第一项；最终阈值判断使用安全余弦比较，显示分数有取整误差。

“隐私计算初始化”包括两方连接、加密公钥和计算密钥交换、VOLE 预处理及模型编码准备。当前每次运行均重建进程、会话和编码；常驻服务可复用会话和模型编码，VOLE 随机材料是一次性消耗品，使用后需要补充。

## 7. 代码入口

| 文件 | 用途 |
| --- | --- |
| [prepare_face_demo.py](prepare_face_demo.py) | 下载公开数据与权重，构建注册库、拆分份额和导出查询输入 |
| [run_face_demo.py](run_face_demo.py) | 启动双方、模拟 WAN、记录指标与提供页面服务 |
| [face_demo.html](face_demo.html) | 注册照片、查询照片、各人分数及最高项展示 |
| [src/FaceSearchDemo.cpp](src/FaceSearchDemo.cpp) | 加载各方输入，执行真实隐私 CNN 与检索，只向查询方恢复结果 |
| [FaceResNet.cpp](../Model/src/FaceResNet.cpp) | ResNet 隐私前向、原生骨干特征和安全余弦阈值判断 |
| [FaceSearch.cpp](../Model/src/FaceSearch.cpp) | 秘密共享批量相似度、分数计算和安全最大值选择 |
| [evaluate_face_pretrained.py](evaluate_face_pretrained.py) | 四种骨干的明文检索可行性实验 |
