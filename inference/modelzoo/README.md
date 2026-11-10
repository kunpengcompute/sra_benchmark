# Modelzoo 构建指南

Modelzoo 训练使用 `benchmark-train:v1.0.0`。推理在主机环境中完成，编译和服务启动见 [TensorFlow 测试指导](../tensorflow/README.md)。

## 构建训练镜像

在 ARM64 主机上使用仓库内的 Dockerfile 构建训练镜像。构建上下文必须指定为 `inference/modelzoo/docker`，因为 Dockerfile 需要读取其中的补丁文件：

```bash
docker build \
  --network host \
  --ulimit nofile=1048576:1048576 \
  -t benchmark-train:v1.0.0 \
  -f inference/modelzoo/docker/Dockerfile \
  inference/modelzoo/docker
```

如果主机需要代理访问源码和软件包仓库，在构建命令中追加代理参数；代理只用于构建过程，不会写入镜像：

```bash
docker build \
  --network host \
  --ulimit nofile=1048576:1048576 \
  --build-arg HTTP_PROXY="$HTTP_PROXY" \
  --build-arg HTTPS_PROXY="$HTTPS_PROXY" \
  -t benchmark-train:v1.0.0 \
  -f inference/modelzoo/docker/Dockerfile \
  inference/modelzoo/docker
```

构建完成后检查 TensorFlow 版本：

```bash
docker run --rm benchmark-train:v1.0.0 \
  python -c 'import tensorflow as tf; print(tf.__version__)'
```

输出应为 `1.15.5`。

## 训练容器

在仓库根目录为每个模型设置独立输出目录：

```bash
REPO_DIR=$(pwd)
MODEL_NAME=model_name
MODEL_DIR="$REPO_DIR/.artifacts/$MODEL_NAME"
mkdir -p "$MODEL_DIR"

docker run --rm -it \
  -v "$REPO_DIR:/workspace/repo" \
  -v "$MODEL_DIR:/workspace/model" \
  -w /workspace/model \
  benchmark-train:v1.0.0 bash
```

训练容器内使用 `/workspace/repo/inference/modelzoo/` 下的代码，输出写入 `/workspace/model/`。

## 模型训练及导出

| 模型 | 文档 |
|---|---|
| BST_MMOE | [bst_mmoe/README.zh.md](bst_mmoe/README.zh.md) |
| DIN_MMOE | [din_mmoe/README.zh.md](din_mmoe/README.zh.md) |
| DFFM | [dffm/README.zh.md](dffm/README.zh.md) |
| DLRM | [dlrm/README.zh.md](dlrm/README.zh.md) |
| Wide_and_Deep | [wide_and_deep/README.zh.md](wide_and_deep/README.zh.md) |
