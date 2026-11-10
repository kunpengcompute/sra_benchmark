# sra_benchmark

本项目用于指导 BoostKit 搜推广推理模型和召回算法的性能评估。

Benchmark 测试是一种用于确定和衡量性能的方法。它涉及设计科学的测试方法、测试工具和测试系统，以定量、可对比的方式对测试对象的性能进行评估。

## 目录结构

```text
sra_benchmark/
├── README.md                 # 项目介绍
├── inference/                # 模型推理压测
│   ├── README.md             # 推理压测总览：模型介绍、压测口径
│   ├── images/               # 图片资源目录
│   ├── modelzoo/             # 鲲鹏ModelZoo，模型构建
│   │   ├── bst_mmoe/         # BST_MMOE模型
│   │   ├── din_mmoe/         # DIN_MMOE模型
│   │   ├── dffm/             # DFFM模型
│   │   ├── dlrm/             # DLRM模型
│   │   └── wide_and_deep/    # Wide_and_Deep模型
│   ├── tensorflow/           # 鲲鹏TensorFlow推理框架
│   │   ├── README.md         # TensorFlow测试指导
│   │   └── tools/            # 压测脚本目录
└── recall/                   # 召回算法压测（待补充）
```

## 学习文档

| 文档 | 说明 |
|---|---|
| [inference/README.md](inference/README.md) | 推理压测总览、模型介绍与论文出处 |
| [inference/tensorflow/README.md](inference/tensorflow/README.md) | 鲲鹏 TensorFlow 测试指导 |

## 免责声明

## License

## 贡献声明

## 致谢
