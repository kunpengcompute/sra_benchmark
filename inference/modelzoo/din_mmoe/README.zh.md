# DIN MMOE Benchmark 模型

用于 `predictor_server` 推理压测的 TF1 SavedModel，不用于线上训练或精度评估。

输入 TSV 格式：

```text
id<TAB>model_input
f=<feature ids>;s=<sequence ids>;n=<noware sequence ids>;c=<scenario ids>
```

result/version_a/saved_model/1
```

## 环境

按 [Modelzoo 构建指南](../README.md) 启动训练容器，训练输出写入 `/workspace/model`。

## 参数说明

训练导出和推理数据生成命令共用以下参数；涉及特征数量、表大小或输入形状的参数必须保持一致。

| 参数 | 说明 |
|---|---|
| `output_dir` | SavedModel 和 checkpoint 输出目录。 |
| `steps`、`batch_size`、`synthetic_records`、`seed` | 训练步数、批大小、合成样本数和随机种子。 |
| `feature_count` | 主 feature ID 数量；当前为 157。 |
| `seq_length`、`scenario_count` | 行为序列长度和场景特征数量。 |
| `feature_bucket_size`、`seq_bucket_size`、`scenario_bucket_size` | 三类 embedding 表的桶大小。 |
| `feature_embedding_dim`、`seq_embedding_dim`、`scenario_embedding_dim` | 三类 embedding 维度。 |
| `feature_partitions` | 主 feature 表的分片数。 |
| `feature_partition_skew` | 分片 ID 的倾斜比例；`9:0.50,8:0.30,other:0.20` 表示各分片的目标比例。 |
| `feature_unique_count` | 每条样本中参与 lookup 的 feature 去重数量。 |
| `feature_lookup_unique` | 是否对 feature ID 去重后再 lookup。 |
| `feature_table_trainable` | 主 feature embedding 表是否参与训练。 |
| `clean_output` | 是否清理已有输出目录。 |

数据生成命令中的 `num_samples` 是 TSV 样本数，`header` 生成客户端需要的表头；分片、倾斜和 feature 数量参数要与训练保持一致。

## 大表分片 Lookup 配置

```bash
mkdir -p /workspace/model/result /workspace/tmp
TMPDIR=/workspace/tmp python /workspace/repo/inference/modelzoo/din_mmoe/train.py \
  --output_dir=/workspace/model/result/version_d_structure_aligned \
  --steps=200 \
  --batch_size=128 \
  --synthetic_records=200000 \
  --seed=2026 \
  --feature_count=157 \
  --seq_length=16 \
  --scenario_count=3 \
  --feature_bucket_size=268435456 \
  --seq_bucket_size=262145 \
  --scenario_bucket_size=262145 \
  --feature_embedding_dim=10 \
  --seq_embedding_dim=12 \
  --scenario_embedding_dim=10 \
  --feature_partitions=12 \
  --feature_partition_skew=9:0.50,8:0.30,other:0.20 \
  --feature_unique_count=157 \
  --feature_lookup_unique=True \
  --feature_table_trainable=False \
  --clean_output=True
```

生成带分片倾斜的推理数据：

```bash
python /workspace/repo/inference/modelzoo/din_mmoe/tools/gen_infer_data.py \
  --output /workspace/model/result/version_d_structure_aligned_infer.tsv \
  --num_samples 10000 \
  --seed 2026 \
  --feature_count 157 \
  --seq_length 16 \
  --scenario_count 3 \
  --feature_bucket_size 268435456 \
  --feature_partitions 12 \
  --feature_partition_skew 9:0.50,8:0.30,other:0.20 \
  --feature_unique_count 157 \
  --header
```

这个配置的主 feature 表约为参考图的一半规模，整体为 `268435456 x 10`，拆成 12 个分片。输入 id 按 `local_id * 12 + partition_id` 生成，因此 `id % 12 == 9` 约占 50% 的 distinct id，`id % 12 == 8` 约占 30%。模型会先对 feature id 去重，再执行分片 gather，最后恢复 dense 顺序，这比均匀随机 id 更接近参考图的 lookup 压力。

主 feature 表使用 `random_uniform(-0.01, 0.01)` 初始化，并设置为不可训练。这样可以避免 optimizer slot，同时保证 embedding 值稠密，避免推理阶段因为全 0 表导致负载失真。

当前关键算子数量为：`MatMul=56`、`GatherV2=33`、`Unique=4`、`SparseSegmentMean=2`、`SparseSegmentSum=2`、`DynamicPartition=4`、`Softmax=8`。

## 压测

完成训练、数据生成和 TensorFlow 源码编译后，按 [TensorFlow 测试指导](../../tensorflow/README.md) 使用 `run_serving_benchmark.sh`，设置 `MODEL_NAME=din_mmoe`。
