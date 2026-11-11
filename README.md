# sra_benchmark

本项目用于指导 BoostKit 搜推广推理模型和召回算法的性能评估。

Benchmark 测试是一种用于确定和衡量性能的方法。它涉及设计科学的测试方法、测试工具和测试系统，以定量、可对比的方式对测试对象的性能进行评估。

## 目录结构

```text
sra_benchmark/
├── README.md                 # 项目介绍
├── docs/                     # 项目文档
│   └── zh/                   # 中文文档和图片
│       ├── menu_sra_benchmark.md
│       ├── 推理模型性能评估指导.md
│       └── figures/
├── inference/                # 模型推理压测
│   ├── modelzoo/             # 鲲鹏ModelZoo，模型代码和训练脚本
│   │   ├── bst_mmoe/         # BST_MMOE模型
│   │   ├── din_mmoe/         # DIN_MMOE模型
│   │   ├── dffm/             # DFFM模型
│   │   ├── dlrm/             # DLRM模型
│   │   └── wide_and_deep/    # Wide_and_Deep模型
│   └── tensorflow/           # TensorFlow 源码补丁和验证脚本
└── recall/                   # 召回算法压测（待补充）
```

## 学习文档

| 文档 | 说明 |
|---|---|
| [docs/zh/menu_sra_benchmark.md](docs/zh/menu_sra_benchmark.md) | 中文文档菜单 |
| [docs/zh/推理模型性能评估指导.md](docs/zh/推理模型性能评估指导.md) | 推理模型性能评估指导：ModelZoo、五个模型和 TensorFlow 测试流程 |

## 免责声明

本项目用于技术验证和性能测试，不构成对生产环境性能、稳定性或适用性的承诺。测试结果会受到处理器型号、操作系统、编译器、TensorFlow 版本、模型参数、数据集和运行环境影响，使用者应在目标环境中自行验证。

## License

本项目采用Apache License 2.0许可证。详见<a href="./LICENSE">LICENSE</a>文件

本项目文档适用CC-BY 4.0许可证，具体请参见<a href="./docs/LICENSE">LICENSE</a>文件。

## 贡献声明

欢迎大家为社区做贡献，如果使用过程中有任何问题/建议，或者需要反馈特性需求和bug报告，可以提交[Issues](https://gitcode.com/boostkit/community/blob/master/docs/contributor/issue-submit.md)联系我们，具体贡献方法可参考[贡献指南](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)。同时也欢迎大家在[讨论专区](https://gitcode.com/boostkit/community/discussions)展开讨论交流。感谢您的支持。

## 致谢

感谢来自社区的每一个PR，欢迎贡献sra_benchmark！
