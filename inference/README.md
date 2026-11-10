# SRA Inference Benchmark

## 项目介绍
鲲鹏SRA Inference Benchmark是一个用于评估搜推模型推理性能的基准测试框架，聚焦于推荐链路中模型的推理阶段性能评估。训练在 `benchmark-train:v1.0.0` 容器内完成；推理在主机环境中从 TensorFlow 源码编译并运行，openEuler 基础容器只用于模拟该主机环境。

此项目用于指导鲲鹏搜推广推理模型性能评估，提供了完整的测试指导和压测脚本。模型选用鲲鹏Modelzoo，推理框架使用鲲鹏TensorFlow。

## 模型介绍
鲲鹏Modelzoo是一个常用搜推模型的集合，收纳了许多开源模型以及部分自研变体，目前包括Wide_and_Deep、DLRM、DFFM、DIN_MMOE、BST_MMOE五个模型。为了对其推理阶段性能进行评估，需要进行压测测试。

此章节用于介绍鲲鹏Modelzoo中模型的详细信息。

### Wide_and_Deep
wide_and_deep(Wide & Deep Learning for Recommender Systems)模型是谷歌提出的一种用于推荐系统的机器学习架构，它结合了广度（线性模型）和深度（深度神经网络）。广度部分通过记忆已知的特征组合来捕捉稀疏数据中的显式关系，而深度部分则通过泛化来学习新的潜在特征交互。此架构能够同时处理高维稀疏和低维稠密特征，提升个性化推荐效果，适用于广告点击率预估等多种场景。

![image1.png](images/image1.png)

宽部分：通过线性层处理稀疏特征的交叉组合。

深部分：将one-hot编码后的类别、id类稀疏特征先通过embedding层获取低维向量后与归一化后的年龄、收入等稠密特征一起传给MLP。


### DLRM
DLRM（Deep Learning Recommendation Model）是Facebook提出的一种深度学习推荐模型，专为处理稀疏特征而设计。它采用嵌入层将高维稀疏特征转换为低维稠密向量，并通过交互层捕捉特征间的复杂关系。DLRM结合了低阶和高阶特征交互，利用点积操作计算特征组合，最后通过多层感知机（MLP）输出预测结果，广泛应用于广告推荐等个性化服务中。

![image.png](images/image.png)

离散特征：类别、id类的离散特征，对于这类特征通常是利用one-hot编码对其进行编码，生成稀疏特征；第二类为数值型的连续特征。对于第一类的离散特征，通过one-hot编码后会变得特别稀疏，深度学习模型是不适合从稀疏数据中学习的，通常的做法是通过Embedding将其映射成一个稠密的连续值

通过Embedding层后，所有的特征，包括离散特征和连续特征，可以通过MLP做进一步转换，如上图中的三角部分。经过MLP处理后进入到interaction特征交叉层。在interaction层，首先会将所有的embedding结果两两做点积，以此实现特征的交叉。然后将交叉后的特征和之前embedding结果组合在一起，以此同时实现了线形特征和交叉特征。最终通过MLP得到输出。

### DFFM
DFFM（Domain Facilitated Feature Modeling）模型是一种增强型推荐算法，它融合了领域感知与特征建模。通过引入领域信息，DFFM不仅考虑了特征间的交互，还强调了不同领域特征的重要性。该模型利用深度学习架构，在处理跨域数据时能够更精准地捕捉用户偏好和行为模式，提升推荐系统的准确性和个性化程度，尤其适用于多领域或跨平台的推荐场景。

![image3.png](images/image3.png)

特征分为域无关特征 Eᵃ、域相关特征 Eᵈ、目标 item 特征 Eᵗ 和历史行为特征 Eʰ。

其中 Eᵃ 和 Eᵈ 进行域增强内积后输入全连接层生成领域增强特征；Eᵈ 和 Eᵗ 拼接后与 Eʰ 进行注意力加权操作，生成域辅助用户行为特征。最后将两类特征拼接后输入全连接层得到输出。

### DIN_MMOE
DIN_MMOE（Deep Interest Network with Multi-gate Mixture-of-Experts）面向推荐系统中的多任务点击率预估。DIN 使用候选 item 作为目标，对用户历史行为序列进行注意力加权，使模型重点关注与当前候选相关的历史兴趣；MMoE 使用共享专家网络和任务独立门控，将用户兴趣表示分别送入多个任务塔。模型输入包括离散 feature、行为序列和场景特征，适用于同时预测点击、转化等相关任务。

### BST_MMOE
BST_MMOE（Behavior Sequence Transformer with Multi-gate Mixture-of-Experts）将用户行为序列建模和多任务学习结合起来。BST 使用 Transformer 自注意力捕捉行为之间的顺序关系和长期依赖，再将序列表示与候选 item、场景特征及统计特征融合；MMoE 通过共享专家和任务独立门控学习不同任务之间的共享信息与差异。该结构适合电商推荐、广告排序和多目标转化预估等场景。本仓库的 BST_MMOE 变体用于生成固定输入规模的推理负载，并导出五个任务输出。

### 模型参考论文
| Model | Paper |
|---|---|
| Wide & Deep | [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792) |
| DLRM | [Deep Learning Recommendation Model for Personalization and Recommendation Systems](https://arxiv.org/abs/1906.00091) |
| DFFM | [DFFM: Domain Facilitated Feature Modeling for CTR Prediction](https://dl.acm.org/doi/abs/10.1145/3583780.3615469) |
| DIN | [Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978) |
| BST | [Behavior Sequence Transformer for E-commerce Recommendation in Alibaba](https://arxiv.org/abs/1905.06874) |
| MMoE | [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) |

## 目录结构

```text
inference/
├── README.md                 # 项目介绍
├── images/                   # 图片资源目录
├── modelzoo/                 # 鲲鹏ModelZoo，模型构建
│   ├── README.md             # Modelzoo 构建指南
│   ├── bst_mmoe/             # BST_MMOE模型
│   │   ├── README.zh.md      # 模型文档
│   │   ├── train.py          # 模型训练及导出
│   │   └── tools/            # 工具脚本目录
│   │       └── gen_infer_data.py  # 压测输入数据生成
│   ├── din_mmoe/             # DIN_MMOE模型
│   │   ├── README.zh.md      # 模型文档
│   │   ├── train.py          # 模型训练及导出
│   │   └── tools/            # 工具脚本目录
│   │       └── gen_infer_data.py  # 压测输入数据生成
│   ├── dffm/                 # DFFM模型
│   │   ├── README.zh.md      # 模型文档
│   │   ├── train.py          # 模型训练及导出
│   │   └── tools/            # 工具脚本目录
│   │       └── gen_infer_data.py  # 压测输入数据生成
│   ├── dlrm/                 # DLRM模型
│   │   ├── README.zh.md      # 模型文档
│   │   ├── train.py          # 模型训练及导出
│   │   └── tools/            # 工具脚本目录
│   │       └── gen_infer_data.py  # 压测输入数据生成
│   └── wide_and_deep/        # Wide_and_Deep模型
│       ├── README.zh.md      # 模型文档
│       ├── train.py          # 模型训练及导出
│       └── tools/            # 工具脚本目录
│           └── gen_infer_data.py  # 压测输入数据生成
├── tensorflow/               # 鲲鹏TensorFlow推理框架
│   ├── README.md             # 鲲鹏TensorFlow测试指导
│   └── tools/                # 压测脚本目录
```

## 文档参考

### 模型文档

| 文档 | 说明 |
|---|---|
| [Modelzoo 构建指南](modelzoo/README.md) | Modelzoo 的环境配置、依赖安装、镜像搭建与模型训练导出 |
| [BST_MMOE 模型文档](modelzoo/bst_mmoe/README.zh.md) | BST_MMOE模型介绍、训练与导出、压测数据生成|
| [DIN_MMOE 模型文档](modelzoo/din_mmoe/README.zh.md) | DIN_MMOE模型介绍、训练与导出、压测数据生成|
| [DFFM 模型文档](modelzoo/dffm/README.zh.md) | DFFM模型介绍、训练与导出、压测数据生成|
| [DLRM 模型文档](modelzoo/dlrm/README.zh.md) | DLRM模型介绍、训练与导出、压测数据生成|
| [Wide_and_Deep 模型文档](modelzoo/wide_and_deep/README.zh.md) | Wide_and_Deep模型介绍、训练与导出、压测数据生成|

### 框架测试指导

| 文档 | 说明 |
|---|---|
| [鲲鹏 TensorFlow 测试指导](tensorflow/README.md) | 压测环境搭建、依赖安装、`predictor_server` / `brpc_client` 编译与压测命令 |
