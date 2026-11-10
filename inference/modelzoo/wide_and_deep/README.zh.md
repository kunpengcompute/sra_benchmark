# WD DCN Benchmark 模型

`wd_dcn` 包含当前 wide/deep/cross benchmark 模型的 TensorFlow 1.x 训练脚本和推理数据生成脚本。

## 环境

训练和推理数据生成使用 `benchmark-train:v1.0.0`。在仓库根目录启动训练容器：

```bash
REPO_DIR=$(pwd)
MODEL_DIR="$REPO_DIR/.artifacts/wide_and_deep"
mkdir -p "$MODEL_DIR"
docker run --rm -it \
  -v "$REPO_DIR:/workspace/repo" \
  -v "$MODEL_DIR:/workspace/model" \
  -w /workspace/model \
  benchmark-train:v1.0.0 bash
```

## 参数说明

训练导出和推理数据生成命令共用以下参数；涉及特征数量、表大小或输入形状的参数必须保持一致。

| 参数 | 说明 |
|---|---|
| `output_dir` | SavedModel 和 checkpoint 输出目录。 |
| `steps`、`batch_size`、`synthetic_records`、`seed` | 训练步数、批大小、合成样本数和随机种子。 |
| `trival_count`、`wide_count`、`plain_count` | 当前输入实际填充的 deep、wide 和 plain 特征数量。 |
| `deep_bucket_size`、`wide_bucket_size`、`plain_bucket_size` | 三类 embedding 表的桶大小。 |
| `deep_embedding_dim`、`wide_embedding_dim`、`plain_embedding_dim` | 三类 embedding 维度。 |
| `deep_slot_count`、`wide_slot_count` | 模型预留的 deep/wide 槽位总数。 |
| `deep_mlp_input_dim`、`wide_mlp_input_dim` | 进入对应 MLP 的输入维度。 |
| `cross_layers` | Cross 网络层数。 |
| `deep_hidden_units`、`wide_hidden_units` | deep 和 wide MLP 的隐藏层宽度。 |
| `clean_output` | 是否清理已有输出目录。 |

数据生成命令中的 `trival_count`、`wide_count` 和 `plain_count` 决定输入激活的槽位数，必须与模型的槽位布局匹配；`header` 生成客户端需要的表头。

## 训练并导出 SavedModel

当前模型的 embedding 布局稀疏度由每条输入实际填充的特征槽位决定。Deep 和 wide embedding 的槽位布局：139 个 deep 槽位和 41 个 wide 槽位，每个槽位 embedding 维度为 12。各槽位 embedding 输出直接转换为 SparseTensor，再 reshape 为 1668/492 维后送入后续网络。

当前版本 embedding 表规模：

| 表                              | shape           | 参数量         | float32 大小      |
| ------------------------------ | --------------- | ----------- | --------------- |
| `deep_embedding_lookup_table`  | `[6000000, 12]` | 72,000,000  | 288.0 MB        |
| `wide_embedding_lookup_table`  | `[6000000, 12]` | 72,000,000  | 288.0 MB        |
| `plain_embedding_lookup_table` | `[262145, 5]`   | 1,310,725   | 5.24 MB         |
| total                          | -               | 145,310,725 | about 581.24 MB |

训练命令：

```bash
python /workspace/repo/inference/modelzoo/wide_and_deep/train.py \
  --output_dir=/workspace/model/result/version_06151425 \
  --steps=200 \
  --batch_size=128 \
  --synthetic_records=200000 \
  --seed=2026 \
  --trival_count=139 \
  --wide_count=41 \
  --plain_count=8 \
  --deep_bucket_size=6000000 \
  --wide_bucket_size=6000000 \
  --plain_bucket_size=262145 \
  --deep_embedding_dim=12 \
  --deep_slot_count=139 \
  --deep_mlp_input_dim=1668 \
  --wide_embedding_dim=12 \
  --wide_slot_count=41 \
  --wide_mlp_input_dim=492 \
  --plain_embedding_dim=5 \
  --cross_layers=3 \
  --deep_hidden_units=400,400,400 \
  --wide_hidden_units=400,400,400 \
  --clean_output=True
```


SavedModel 验证结果：

- 签名：`model_input:0`（`DT_STRING`，`[batch]`）到  
`version_b_wide_and_deep/score:0`（`DT_FLOAT`，`[batch, 1]`）。
- Embedding 表：deep `[6000000,12]`、wide `[6000000,12]`、  
plain `[262145,5]`。
- 首层权重：deep `[1668,400]`、wide MLP `[492,400]`。
- 关键算子：`SparseSegmentMean=3`、`SparseReshape=2`、  
`SparseToDense=2`、`SparseTensorDenseMatMul=2`、  
`BatchMatMulV2=3`、`MatMul=7`、`BiasAdd=0`。
- 图中不存在以 embedding 表为输入的大 `Concat`。
- 使用 t=49、w=41 数据执行 batch=40 推理，输出 `[40,1]` 且数值正常。  
Deep reshape 为 `[40,1668]`，每条样本 588 个非零值，稀疏度  
`64.748%`；wide reshape 为 `[40,492]`，每条样本 492 个非零值，  
稀疏度 `0%`。Wide cross 后仍为每条 492 个非零值。
- SavedModel 变量文件约 `587.32 MB`。

当前模型路径：

```text
/workspace/sra_benchmark/modelzoo/wd_dcn/result/version_06151425/saved_model/1
```

## 生成压测数据

生成 `brpc_client` 使用的 TSV 输入：

```bash
python /workspace/repo/inference/modelzoo/wide_and_deep/tools/gen_infer_data.py \
  --output /workspace/model/result/wd_dcn.tsv \
  --num_samples 10000 \
  --seed 2026 \
  --trival_count 49 \
  --wide_count 41 \
  --plain_count 8 \
  --header
```

当前测试数据在模型固定的 139/41 槽位布局中激活 49 个 deep 槽位和全部  
41 个 wide 槽位。运行时文件为：

```text
/home/c00913906/benchmark_dataset/wd_dcn.tsv
```

进入 cross 网络前，deep 最多有 `49 x 12 = 588` 个非零值（总维度  
1668），对应约 `64.7%` 稀疏度；wide 有 `41 x 12 = 492` 个非零值  
（总维度 492），对应 `0%` 稀疏度。

输出格式：

```text
id<TAB>model_input
```

每条 `model_input` 记录格式：

```text
g=<float>;t=<deep ids>;w=<wide ids>;p=<plain ids>
```

## 使用归档模型和数据

训练好的 SavedModel 存在 AtomGit。模型较大，无法通过单次 AtomGit Hub commit API 上传，因此模型仓库使用分卷压缩包。可以在仓库根目录用通用同步脚本恢复。

在 `benchmark_infer_workspace` 中执行下面命令，该容器已安装 `atomgit_hub`，并且 `/home/c00913906` 挂载为 `/workspace`：

```bash
cd /workspace/sra_benchmark
export ATOMGIT_TOKEN="your_token"

python3 tools/atomgit_model_sync.py download \
  --repo-id codesheepchen/wd_dcn \
  --local-dir /workspace/tmp/wd_dcn_atomgit_snapshot \
  --extract-dir /workspace/sra_benchmark/modelzoo/wd_dcn/result
```

脚本会使用 `snapshot_download` 下载分卷，根据 manifest 校验每个 part 的大小和 SHA256，然后恢复：

```text
/workspace/sra_benchmark/modelzoo/wd_dcn/result/wd_dcn/1
```

压测 TSV 数据直接从数据集仓库获取，不需要压缩或分卷：

```bash
cd /workspace
git clone --depth 1 https://atomgit.com/codesheepchen/benchmark_dataset.git
```

容器启动以及 `predictor_server`/`brpc_client` 构建步骤维护在 TensorFlow 仓库构建指南中：

```text
https://gitcode.com/codesheepchen/tensorflow/blob/a973905a3/BUILD_GUIDE.md
```

## 压测

完成训练、数据生成和 TensorFlow 源码编译后，按 [TensorFlow 测试指导](../../tensorflow/README.md) 使用 `run_serving_benchmark.sh`，设置 `MODEL_NAME=wide_and_deep`。
