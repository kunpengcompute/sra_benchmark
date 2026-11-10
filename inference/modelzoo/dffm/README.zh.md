# DFFM Benchmark 模型

`dffm` 目录包含 DFFM 模型的 TensorFlow 1.x 训练脚本和推理数据生成脚本，用于
`predictor_server` 推理压测，不用于线上训练或精度评估。

模型由 wide 侧线性部分和 deep 侧深度部分组成：deep 侧先对 26 个类别特征做多头
自注意力，再经过 `1024, 512, 256` 的 DNN，最后与 wide 侧 logits 相加后输出。

## 训练数据格式

训练脚本读取 Criteo CSV，共 40 列：

```text
clicked,I1,...,I13,C1,...,C26
```

- `clicked`：标签，取值 `0` 或 `1`
- `I1`-`I13`：整数型连续特征
- `C1`-`C26`：经过 32 位哈希的类别特征，使用 8 位十六进制字符串表示

## 环境

按 [Modelzoo 构建指南](../README.md) 启动训练容器，训练输出写入 `/workspace/model`。

## 参数说明

训练导出和推理数据生成命令共用以下参数；涉及特征数量、表大小或输入形状的参数必须保持一致。

| 参数 | 说明 |
|---|---|
| `data_location` | 训练数据目录，包含 40 列 Criteo CSV。 |
| `output_dir` | SavedModel 和 checkpoint 输出目录。 |
| `steps` | 训练步数；当前为 200。 |
| `batch_size` | 每步样本数；当前为 2048。 |
| `save_steps` | checkpoint 保存间隔；`--no_eval` 时必须显式设置。 |
| `seed` | 训练数据和模型初始化的随机种子。 |
| `tf` | 使用标准 TensorFlow 路径，关闭 DeepRec 专有特性。 |
| `no_eval` | 跳过评估，只训练并导出 SavedModel。 |
| `num_samples` | 推理 TSV 样本数；当前为 10000。 |
| `header` | 是否写入 `id<TAB>model_input` 表头。 |

`train.csv` 和 `eval.csv` 必须保持 40 列格式；类别列使用 8 位十六进制字符串，训练和推理输入格式要一致。

## 训练并导出 SavedModel

在训练容器内使用下面的固定种子命令生成 `/workspace/model/data/train.csv` 和 `/workspace/model/data/eval.csv`：

```bash
mkdir -p /workspace/model/data
python - <<'PYCODE'
import random
from pathlib import Path
ranges = [(0,1539),(-3,22066),(0,65535),(0,561),(0,2655388),
          (0,233523),(0,26279),(0,5106),(0,24376),(0,9),(0,181),
          (0,1807),(0,6879)]
rng = random.Random(2026)
def row(index):
    values = [str(index % 2)]
    values += [str(rng.randint(a, b)) for a, b in ranges]
    values += ['%08x' % rng.getrandbits(32) for _ in range(26)]
    return ','.join(values)
for name, count in [('train.csv', 10000), ('eval.csv', 1000)]:
    Path('/workspace/model/data/' + name).write_text(''.join(row(i) + '\n' for i in range(count)))
PYCODE
```

然后执行：

```bash
mkdir -p /workspace/model/result /workspace/tmp
TMPDIR=/workspace/tmp PYTHONUNBUFFERED=1 /usr/local/bin/python3.7 \
  /workspace/repo/inference/modelzoo/dffm/train.py \
  --data_location=/workspace/model/data \
  --output_dir=/workspace/model/result/dffm_formal \
  --steps=200 --batch_size=2048 --seed=2026 --save_steps=200 --tf --no_eval
```

`--tf` 用于关闭 DeepRec 专有特性，使脚本可以运行在鲲鹏 TensorFlow 1.15 环境上。


导出签名为输入 `model_input`（`DT_STRING`，`[batch]`），输出 `score`
（`DT_FLOAT`，`[batch, 1]`），每个元素是一行 Criteo CSV。

## 生成压测数据

`brpc_client` 读取的格式为 `id<TAB>model_input`，服务端会把每个
`model_input` 字符串喂给导出的 `model_input` 输入。生成命令：

```bash
/usr/local/bin/python3.7 /workspace/repo/inference/modelzoo/dffm/tools/gen_infer_data.py \
  --output /workspace/model/result/dffm_formal/dffm_infer.tsv \
  --num_samples 10000 \
  --seed 2026 \
  --header
```

输出格式：

```text
id<TAB>clicked,I1,...,I13,C1,...,C26
```

`model_input` 就是一行 Criteo CSV，与训练数据一样是 40 列；标签列保留用于解析，
在图内被丢弃。`brpc_client` 的
`--input_has_header` 默认为 `true`，如果生成时不带 `--header`，需要显式传
`--input_has_header=false`。

## 压测

完成训练、数据生成和 TensorFlow 源码编译后，按 [TensorFlow 测试指导](../../tensorflow/README.md) 使用 `run_serving_benchmark.sh`，设置 `MODEL_NAME=dffm`。
