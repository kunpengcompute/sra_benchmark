# 鲲鹏Tensorflow测试指导

此文档用于指导用户在 ARM64 openEuler 主机上完成 TensorFlow 推理环境准备、源码编译和模型压测。训练在 `benchmark-train:v1.0.0` 中完成，训练输出由各模型 README 提供。

## 模型构建

参考：[Modelzoo 构建指南](../modelzoo/README.md)

## 环境搭建

主机系统使用 openEuler 24.03 LTS SP3。以下命令直接在主机终端执行。

### 主机环境

在仓库根目录设置工作目录：

```bash
REPO_DIR=$(pwd)
MODEL_NAME=model_name
MODEL_DIR="$REPO_DIR/.artifacts/$MODEL_NAME"
BUILD_ROOT="$REPO_DIR/.artifacts/tensorflow-build"
TF_SRC="$BUILD_ROOT/tensorflow"
DEPS_DIR="$BUILD_ROOT/deps"
BAZEL_BIN="$BUILD_ROOT/bazel"

mkdir -p "$MODEL_DIR" "$DEPS_DIR" "$BUILD_ROOT"
```

### 安装依赖

```bash
dnf update -y
dnf install -y \
  gcc-toolset-14-gcc gcc-toolset-14-gcc-c++ gcc-toolset-14-binutils \
  gcc-toolset-14-libgcc \
  java-21-openjdk-devel git git-lfs patch make cmake \
  python3 python3-pip wget curl unzip zip tar gzip zstd \
  findutils which openssl-devel snappy-devel ca-certificates
dnf clean all

export PATH=/opt/openEuler/gcc-toolset-14/root/usr/bin:${PATH}
export LD_LIBRARY_PATH=/opt/openEuler/gcc-toolset-14/root/usr/lib64:${LD_LIBRARY_PATH:-}
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk
# Bazel 并行编译会打开大量文件，避免触发 Too many open files。
# 仅源码编译阶段需要，训练和压测运行阶段无需重复设置。
ulimit -n 1048576

gcc --version | head -1
g++ --version | head -1
java -version 2>&1 | head -2
python3 --version
```

### 安装验证

已验证环境的关键回显如下：

```text
Complete!
gcc (GCC) 14.3.1
g++ (GCC) 14.3.1
openjdk version "21.0.12"
Python 3.11.6
```

如果主机访问外网需要代理，在当前 shell 中设置代理变量后再执行下载命令。

### 拉取代码

安装 Bazel 7.4.1 ARM64 二进制：

```bash
curl -fL \
  https://github.com/bazelbuild/bazel/releases/download/7.4.1/bazel-7.4.1-linux-arm64 \
  -o "$BAZEL_BIN"
chmod 0755 "$BAZEL_BIN"
"$BAZEL_BIN" --version
```

正确回显：

```text
bazel 7.4.1
```

获取 `dev_2.20.0` 分支：

```bash
if [ ! -d "$TF_SRC/.git" ]; then
  git clone --branch dev_2.20.0 --single-branch \
    https://gitcode.com/boostkit/tensorflow.git "$TF_SRC"
else
  git -C "$TF_SRC" fetch origin dev_2.20.0
  git -C "$TF_SRC" checkout dev_2.20.0
  git -C "$TF_SRC" reset --hard origin/dev_2.20.0
fi
test "$(git -C "$TF_SRC" branch --show-current)" = "dev_2.20.0"
git -C "$TF_SRC" log -1 --oneline

PATCH_FILE="$REPO_DIR/inference/tensorflow/patches/predictor-server-benchmark-flags.patch"
git -C "$TF_SRC" apply "$PATCH_FILE"
echo "benchmark flags patch applied"
```

正确回显应包含：

```text
dev_2.20.0
<当前分支最新 commit 的短哈希和提交标题>
```

`dev_2.20.0` 是项目提供的 TensorFlow 2.20 开发分支。构建参数和产物目录参考 [dev_2.20.0 分支](https://gitcode.com/boostkit/tensorflow/tree/dev_2.20.0)中的 [`ci_build.sh`](https://gitcode.com/boostkit/tensorflow/blob/dev_2.20.0/ci_build.sh) 和 [`Dockerfile.ci`](https://gitcode.com/boostkit/tensorflow/blob/dev_2.20.0/Dockerfile.ci)，改动背景和 ARM64 验证结果参考 [TensorFlow PR 112](https://gitcode.com/boostkit/tensorflow/pull/112)。分支会继续更新，每次复现应记录上面命令输出的最新 commit。

准备 Bazel 使用的 hermetic Python 3.11：

```bash
PYTHON_ARCHIVE="$DEPS_DIR/cpython-3.11.10+20241016-aarch64-unknown-linux-gnu-install_only.tar.gz"
curl -fL \
  'https://github.com/indygreg/python-build-standalone/releases/download/20241016/cpython-3.11.10%2B20241016-aarch64-unknown-linux-gnu-install_only.tar.gz' \
  -o "$PYTHON_ARCHIVE"

printf '%s  %s\n' \
  803e49259280af0f5466d32829cd9d65a302b0226e424b3f0b261f9daf6aee8f \
  "$(basename "$PYTHON_ARCHIVE")" \
  | (cd "$DEPS_DIR" && sha256sum -c -)
```

正确回显末尾应为：

```text
cpython-3.11.10+20241016-aarch64-unknown-linux-gnu-install_only.tar.gz: OK
```

TensorFlow 的第三方依赖由 Bazel 根据当前 `dev_2.20.0` 分支中的 `WORKSPACE`、`MODULE.bazel` 和 `.bzl` 文件自动下载。构建主机需要能够访问这些依赖的下载地址；下载失败时先检查网络或代理配置，再重新执行编译命令。

### 编译安装

PR 112 中的 CI 流程同时构建 TensorFlow wheel、`predictor_server` 和 `brpc_client`。其中 `ci_build.sh` 默认使用 `/workspace/tensorflow`，适合 CI/Docker 工作目录；本测试指导在主机上使用同一分支和构建目标，直接构建推理压测所需的两个二进制。如需 wheel，可将 `//tensorflow/tools/pip_package:wheel` 追加到构建目标。

```bash
cd "$TF_SRC"
BAZEL_JOBS=${BAZEL_JOBS:-32}
"$BAZEL_BIN" --batch --output_user_root="$TF_SRC/output" build \
  --noenable_bzlmod \
  --experimental_repo_remote_exec \
  --repo_env=HERMETIC_PYTHON_VERSION=3.11 \
  --repo_env=HERMETIC_PYTHON_URL="file://$PYTHON_ARCHIVE" \
  --repo_env=HERMETIC_PYTHON_SHA256=803e49259280af0f5466d32829cd9d65a302b0226e424b3f0b261f9daf6aee8f \
  --repo_env=HERMETIC_PYTHON_PREFIX=python \
  --repo_env=TF_SYSTEM_LIBS=boringssl,snappy,openssl \
  --action_env=TF_SYSTEM_LIBS=boringssl,snappy,openssl \
  --cxxopt=-std=c++17 --host_cxxopt=-std=c++17 \
  --copt=-Wno-error --copt=-O2 \
  --linkopt=-Wl,--allow-shlib-undefined \
  --jobs="$BAZEL_JOBS" \
  --local_cpu_resources="$BAZEL_JOBS" \
  --local_ram_resources=HOST_RAM*.2 \
  --define=framework_shared_object=true \
  --define=dynamic_loaded_kernels=true \
  --define=enable_kdnn=true \
  --define=with_xla_support=false \
  --check_direct_dependencies=off \
  //:predictor_server //:brpc_client

test -x "$TF_SRC/bazel-bin/predictor_server"
test -x "$TF_SRC/bazel-bin/brpc_client"
ldd "$TF_SRC/bazel-bin/predictor_server" | grep -q 'not found' && exit 1 || true
ldd "$TF_SRC/bazel-bin/brpc_client" | grep -q 'not found' && exit 1 || true
"$TF_SRC/bazel-bin/predictor_server" --help 2>&1 \
  | grep -E -- '--enable_kdnn|--thread_num'
printf 'predictor_server: '; stat -c '%s bytes' "$TF_SRC/bazel-bin/predictor_server"
printf 'brpc_client: '; stat -c '%s bytes' "$TF_SRC/bazel-bin/brpc_client"
```

正确完成后应看到 `Build completed successfully`、两个 `stat` 文件大小，以及包含 `--enable_kdnn` 和 `--thread_num` 的帮助信息。`ldd` 不应输出 `not found`。

## 模型压测

正式压测统一使用 TensorFlow `dev_2.20.0` 源码中的 `tools/run_serving_benchmark.sh`。各模型 README 提供模型名称、SavedModel 和输入数据准备步骤；完成训练、数据生成和源码编译后，在主机终端执行：

```bash
MODEL_NAME=bst_mmoe \
OUT_DIR="$MODEL_DIR/benchmark_results/$MODEL_NAME" \
MODEL="/absolute/path/to/saved_model/1" \
DATA="/absolute/path/to/model_input.tsv" \
PORT=8897 \
THREAD_NUM=30 \
CLIENT_THREAD_NUM=16 \
WARMUP=5 \
DURATION=30 \
MAX_INFLIGHT=100 \
QPS_LIST="100 350 600 850" \
REQUEST_MIN_BATCH_SIZE=1 \
REQUEST_MAX_BATCH_SIZE=100 \
TIMEOUT_MS=60000 \
"$TF_SRC/tools/run_serving_benchmark.sh"
```

将 `MODEL_NAME` 改为当前模型名称，并将 `MODEL` 和 `DATA` 分别设置为该模型的 SavedModel 目录和输入 TSV。脚本不会自动查找模型路径；脚本会启动服务、运行 QPS 矩阵并保存结果。

结果保存在 `OUT_DIR`，其中 `results.md` 汇总每个模式和 QPS 的实际吞吐、成功/失败请求数、P99 延迟和 CPU 使用率。以下是 BST-MMOE 在已验证 ARM64 环境中的输出示意：

```text
| Mode     | Target QPS | Actual QPS | Success | Failure | P99 latency (us) |
| baseline | 850        | 849.242    | 25500   | 0       | 11076            |
| dnn      | 850        | 849.223    | 25500   | 0       | 10983            |
| opt      | 850        | 849.236    | 25500   | 0       | 11399            |
```
