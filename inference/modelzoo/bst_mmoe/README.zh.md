# BST MMOE Benchmark 模型

此模型用于鲲鹏推理压测，不用于线上训练或精度评估。

## 环境配置

训练使用 `benchmark-train:v1.0.0`。在仓库根目录启动训练容器，`MODEL_DIR` 用于保存当前模型结果：

```bash
REPO_DIR=$(pwd)
MODEL_DIR="$REPO_DIR/.artifacts/bst_mmoe"
mkdir -p "$MODEL_DIR"
docker run --rm -it \
  -v "$REPO_DIR:/workspace/repo" \
  -v "$MODEL_DIR:/workspace/model" \
  -w /workspace/model \
  benchmark-train:v1.0.0 bash
```

训练容器内为 Python 3.7.17 和 TensorFlow 1.15.5。

## 参数说明

训练导出和推理数据生成命令共用以下参数；涉及特征数量、表大小或输入形状的参数必须保持一致。

| 参数 | 说明 |
|---|---|
| `output_dir` | SavedModel 和 checkpoint 输出目录。 |
| `steps` | 训练步数；当前流程为 200。 |
| `batch_size` | 每步样本数；当前为 128。 |
| `synthetic_records` | 合成训练样本数；当前为 200000。 |
| `seed` | 训练和输入生成的随机种子。 |
| `trival_count`、`search_count`、`click_count`、`noware_count` | 四类主特征的 ID 数量。 |
| `history_length`、`iic_length` | 历史行为和 IIC 序列长度。 |
| `main_feature_bucket_size`、`behavior_feature_bucket_size` | 主特征和行为特征的 embedding 桶大小。 |
| `embedding_dim`、`domain_embedding_dim` | 普通 embedding 和 domain embedding 维度。 |
| `attention_dim` | 注意力层维度。 |
| `mmoe_input_dim` | MMOE 输入维度；当前为 1316。 |
| `partitions` | embedding 表分片数量。 |
| `expert_count`、`gate_expert_count` | MMOE 专家总数和门控使用的专家数。 |
| `clean_output` | 是否清理已有输出目录。 |

数据生成命令中的 `num_samples` 是 TSV 样本数，`header` 用于生成 `id<TAB>model_input` 表头；其余特征数量参数必须与训练命令保持一致。

## Tensorflow模型训练及导出

```bash
mkdir -p /workspace/model/result /workspace/tmp
TMPDIR=/workspace/tmp python /workspace/repo/inference/modelzoo/bst_mmoe/train.py \
  --output_dir=/workspace/model/result/version_origin_shape_embedding_op_aligned \
  --steps=200 \
  --batch_size=128 \
  --synthetic_records=200000 \
  --seed=2026 \
  --trival_count=240 \
  --search_count=32 \
  --click_count=32 \
  --noware_count=32 \
  --history_length=16 \
  --iic_length=16 \
  --main_feature_bucket_size=67108865 \
  --behavior_feature_bucket_size=33554433 \
  --embedding_dim=4 \
  --domain_embedding_dim=24 \
  --stat_bucket_size=8388609 \
  --domain_bucket_size=100001 \
  --time_bucket_size=4196 \
  --freq_bucket_size=301 \
  --act_type_bucket_size=1024 \
  --attention_dim=16 \
  --mmoe_input_dim=1316 \
  --partitions=8 \
  --expert_count=3 \
  --gate_expert_count=2 \
  --clean_output=True
```


## Tensorflow压测输入数据生成

输入 TSV 格式：

```text
id<TAB>model_input
t=<trival ids>;q=<search ids>;k=<click ids>;n=<noware ids>;hc=<history click ids>;hs=<history search ids>;hn=<history noware ids>;if=<iF iic ids>;ic=<iC iic ids>;ir=<iR iic ids>;de=<de iic ids>
```

推理数据可以用下面命令生成：

```bash
python /workspace/repo/inference/modelzoo/bst_mmoe/tools/gen_infer_data.py \
  --output /workspace/model/result/bst_mmoe_infer_data.tsv \
  --num_samples 10000 \
  --seed 2026 \
  --trival_count 240 \
  --search_count 32 \
  --click_count 32 \
  --noware_count 32 \
  --history_length 16 \
  --iic_length 16 \
  --main_feature_bucket_size 67108865 \
  --behavior_feature_bucket_size 33554433 \
  --header
```

## Tensorflow 压测

完成训练、数据生成和 TensorFlow 源码编译后，按 [TensorFlow 测试指导](../../tensorflow/README.md) 使用 `run_serving_benchmark.sh`，设置 `MODEL_NAME=bst_mmoe`。
