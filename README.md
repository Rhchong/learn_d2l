# learn_d2l · 动手学深度学习

记录我学习《动手学深度学习》（Dive into Deep Learning，D2L）时编写和整理的代码。项目以 **PyTorch + Jupyter Notebook** 为主，结合从零实现、框架实现和可视化实验，逐步理解模型构造、训练与评估。

目前整理了 **23 个 Notebook**，内容覆盖张量与自动微分、线性回归、Softmax 回归、多层感知机、正则化，以及 LeNet、AlexNet、VGG 和 NiN。笔记保留了学习过程中的代码、注释和部分运行输出，便于回顾与对照。

学习参考：[《动手学深度学习》中文版](https://zh.d2l.ai/)。

## 学习目录

下表按建议的阅读顺序排列，点击文件名可以查看对应笔记。

| 阶段 | Notebook | 主要内容 |
| --- | --- | --- |
| 基础 | [Untitled.ipynb](Untitled.ipynb) | 张量创建与运算、广播、数据预处理、自动微分与梯度分离 |
| 线性回归 | [Mini-batch SGD.ipynb](Mini-batch%20SGD.ipynb) | 从零实现线性回归、平方损失与小批量随机梯度下降 |
| 线性回归 | [Mini_batch SGD_1.ipynb](Mini_batch%20SGD_1.ipynb) | 使用 `nn.Linear`、`nn.MSELoss` 和 `torch.optim.SGD` 实现线性回归 |
| 数据处理 | [Read_data.ipynb](Read_data.ipynb) | Fashion-MNIST 下载、标签转换、图像展示与 DataLoader |
| 分类 | [softmax.ipynb](softmax.ipynb) | 从零实现 Softmax 回归、交叉熵、准确率、训练循环与预测展示 |
| 分类 | [softmax_1.ipynb](softmax_1.ipynb) | Softmax 回归的 PyTorch 简洁实现 |
| 多层感知机 | [MLP.ipynb](MLP.ipynb) | 手动定义网络参数、ReLU 与多层感知机前向计算 |
| 多层感知机 | [MLP_1.ipynb](MLP_1.ipynb) | 使用 `nn.Sequential` 构造多层感知机 |
| 泛化与正则化 | [underfit_overfit.ipynb](underfit_overfit.ipynb) | 利用多项式回归观察正常拟合、欠拟合与过拟合 |
| 泛化与正则化 | [Weight Decay.ipynb](Weight%20Decay.ipynb) | L2 正则化与权重衰减的手动实现、优化器实现 |
| 泛化与正则化 | [dropout.ipynb](dropout.ipynb) | 暂退法的手动实现与 `nn.Dropout` 实验 |
| 模型与参数 | [模型构造.ipynb](%E6%A8%A1%E5%9E%8B%E6%9E%84%E9%80%A0.ipynb) | 自定义 `nn.Module`、顺序容器、前向计算与嵌套网络 |
| 模型与参数 | [参数管理.ipynb](%E5%8F%82%E6%95%B0%E7%AE%A1%E7%90%86.ipynb) | 参数访问、初始化与参数共享 |
| 模型与参数 | [自定义层.ipynb](%E8%87%AA%E5%AE%9A%E4%B9%89%E5%B1%82.ipynb) | 自定义中心化层与线性层 |
| 模型与参数 | [读写文件.ipynb](%E8%AF%BB%E5%86%99%E6%96%87%E4%BB%B6.ipynb) | 张量、列表、字典及模型参数的保存与加载 |
| 卷积基础 | [CNN.ipynb](CNN.ipynb) | 二维互相关、自定义卷积层与边缘检测实验 |
| 卷积基础 | [CNN_padding_stride.ipynb](CNN_padding_stride.ipynb) | 填充、步幅与卷积输出形状 |
| 卷积基础 | [multi_inoutput_ternel.ipynb](multi_inoutput_ternel.ipynb) | 多输入、多输出通道与 1×1 卷积 |
| 卷积基础 | [Pooling_Layer.ipynb](Pooling_Layer.ipynb) | 最大汇聚、平均汇聚及汇聚层参数 |
| 卷积网络 | [LeNet.ipynb](LeNet.ipynb) | LeNet 结构、GPU 训练循环与准确率评估 |
| 卷积网络 | [AlexNet.ipynb](AlexNet.ipynb) | AlexNet 结构与 Fashion-MNIST 分类实验 |
| 卷积网络 | [VGG.ipynb](VGG.ipynb) | VGG 块、VGG-11 结构与缩减卷积通道数的训练实验 |
| 卷积网络 | [NIN.ipynb](NIN.ipynb) | NiN 块、1×1 卷积与全局平均汇聚 |

建议先阅读基础、线性回归和分类笔记，再学习多层感知机、正则化以及卷积网络。同一主题的手动实现和框架实现可以配合阅读。

## 运行环境

Notebook 记录的 Python 版本为 **3.11.15**，原内核名称为 `pytorch`。当前本地学习环境的主要版本如下，供环境排查时参考：

| 组件 | 版本 |
| --- | --- |
| Python | 3.11.15 |
| PyTorch | 2.11.0 |
| torchvision | 0.26.0 |
| d2l | 1.0.3 |
| NumPy | 1.26.4 |
| pandas | 2.0.3 |
| Matplotlib | 3.7.2 |
| import-ipynb | 0.2 |
| JupyterLab | 4.5.7 |

项目暂未提供经过验证的依赖锁定文件。`d2l==1.0.3` 的包元数据声明了 `numpy==1.23.5` 等固定依赖，而上述现有环境使用 NumPy 1.26.4，因此这张表仅记录当前环境，不应直接当作完整安装约束。

## 开始运行

1. 获取项目；已有本地副本时，直接进入项目目录即可。

   ```bash
   git clone https://github.com/Rhchong/learn_d2l.git
   cd learn_d2l
   ```

2. 准备 Python 环境。如果已有能够运行这些笔记的 `pytorch` 环境，可以继续使用。新建环境可参考：

   ```bash
   conda create -n learn-d2l python=3.11 -y
   conda activate learn-d2l
   ```

3. 根据操作系统和显卡，在 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/) 选择并安装匹配的 `torch` 与 `torchvision`。随后安装教材工具包和 Notebook 工具：

   ```bash
   python -m pip install "d2l==1.0.3" import-ipynb jupyterlab
   ```

   这些命令是新环境的安装参考，尚未完成全新环境下的全部 Notebook 重跑验证。安装依赖时也可参考 [D2L 官方安装说明](https://d2l.ai/chapter_installation/index.html)。

4. 注册新环境的内核，并从项目根目录启动 JupyterLab：

   ```bash
   python -m ipykernel install --user --name learn-d2l --display-name "Python (learn-d2l)"
   python -m jupyter lab
   ```

   使用原有环境时，可在激活 `pytorch` 后直接运行 `python -m jupyter lab`，并选择原来的 `pytorch` 内核。

5. 打开需要学习的 `.ipynb` 文件，选择对应环境的内核，按照单元格顺序执行。新建环境的内核名称是 `Python (learn-d2l)`；在 PyCharm 中运行时，也需要选择相同环境。

## 数据与计算

- 图像分类实验主要使用 **Fashion-MNIST**。首次执行数据加载代码会联网下载，默认目录为 `../data`，也就是项目目录的上一级中的 `data` 文件夹。
- `Untitled.ipynb` 会自行创建用于数据预处理练习的 `../data/house_tiny.csv`；线性回归及多项式回归实验使用程序生成的数据。
- AlexNet、VGG 和 NiN 笔记将输入图像缩放到 **224×224**。这些训练的计算开销较大，可以先阅读网络结构和输出形状，再按需要执行训练。
- 卷积网络训练代码使用 `d2l.try_gpu()` 选择设备，有可用 CUDA GPU 时使用 GPU，否则回退到 CPU。CPU 运行大型网络训练通常需要更长时间。

从项目目录启动并运行 Notebook，可以保持这些相对路径的含义一致：

```text
工作目录/
├── learn_d2l/       # Notebook 所在目录
└── data/            # 数据加载代码创建或使用的目录
```

## 笔记之间的依赖

`softmax_1.ipynb`、`MLP.ipynb`、`MLP_1.ipynb`、`dropout.ipynb` 和 `underfit_overfit.ipynb` 使用下面的方式复用 `softmax.ipynb` 中的训练函数：

```python
import import_ipynb
import softmax
```

运行这些文件时，需要保留同目录下的 `softmax.ipynb`，并安装 `import-ipynb`。导入过程会执行被导入 Notebook 的代码单元，因此可能先看到 Softmax 实验的数据加载、训练及绘图输出。

## 运行时的几个说明

- Windows 下如果 DataLoader 多进程读取报错或长时间停住，可以将相应加载器的 `num_workers` 调整为 `0`。`Read_data.ipynb` 中通过 `get_dataloader_workers()` 返回该值；使用 `d2l` 加载器的笔记需要调整对应加载器的设置。
- `读写文件.ipynb` 末尾的 `! nvidia-smi` 用于查看 NVIDIA 显卡状态；没有对应显卡或命令时，可以跳过该单元格。
- Notebook 中保存的图表和数值来自此前的学习运行。重新执行时，随机初始化、软件版本和设备差异可能导致结果变化。

## 自动生成的文件

以下内容可以由运行过程重新生成，已列入配套的 `.gitignore`：

| 文件或目录 | 来源 |
| --- | --- |
| `.ipynb_checkpoints/` | Jupyter 自动保存的检查点 |
| `__pycache__/` | Python 缓存 |
| `x-file`、`x-files`、`mydict`、`mlp.params` | `读写文件.ipynb` 中的序列化练习 |

阅读和运行代码无需预先下载这些序列化练习的输出文件，按顺序执行 `读写文件.ipynb` 即可生成。

## 参考资料

- [《动手学深度学习》中文版](https://zh.d2l.ai/)：本项目学习内容的主要参考。
- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)：查询张量、神经网络与优化器接口。

本仓库用于个人学习和复习，参考了 D2L 教材及其工具函数。感谢教材作者与开源社区。
