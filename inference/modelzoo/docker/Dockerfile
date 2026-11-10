# Dockerfile for model training environment
# OS: openEuler 22.03 LTS SP3

FROM openeuler/openeuler:22.03-lts-sp3

ARG PYTHON_VERSION=3.7.17
ARG BAZEL_VERSION=0.26.0
ARG HDF5_VERSION=1.10.6
ARG TENSORFLOW_VERSION=1.15.5
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
ARG PIP_TRUSTED_HOST=mirrors.aliyun.com

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHON_BIN=/usr/local/bin/python3.7 \
    PIP_BIN=/usr/local/bin/pip3.7 \
    HDF5_DIR=/usr/local/hdf5 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST} \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/usr/local/hdf5/bin:/usr/local/bin:${PATH}

RUN yum makecache \
    && yum install -y \
        bzip2-devel \
        cmake \
        curl \
        diffutils \
        findutils \
        gcc \
        gcc-c++ \
        git \
        gzip \
        java-1.8.0-openjdk-devel \
        libffi-devel \
        make \
        openssl-devel \
        patch \
        tar \
        unzip \
        wget \
        which \
        xz \
        xz-devel \
        zip \
        zlib-devel \
    && yum clean all \
    && rm -rf /var/cache/yum

RUN curl -fSL "https://support.hdfgroup.org/ftp/HDF5/releases/hdf5-1.10/hdf5-${HDF5_VERSION}/src/hdf5-${HDF5_VERSION}.tar.gz" \
        -o /tmp/hdf5.tar.gz \
    && tar -xzf /tmp/hdf5.tar.gz -C /tmp \
    && cd "/tmp/hdf5-${HDF5_VERSION}" \
    && ./configure --prefix="${HDF5_DIR}" --enable-shared --disable-static \
    && make -j"$(nproc)" \
    && make install \
    && echo "${HDF5_DIR}/lib" > /etc/ld.so.conf.d/hdf5.conf \
    && ldconfig \
    && rm -rf /tmp/hdf5.tar.gz "/tmp/hdf5-${HDF5_VERSION}"

# Build Python 3.7 explicitly because 22.03 LTS SP3 package defaults may differ.
RUN curl -fSL "https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz" -o /tmp/Python.tgz \
    && tar -xzf /tmp/Python.tgz -C /tmp \
    && cd "/tmp/Python-${PYTHON_VERSION}" \
    && ./configure --enable-shared --enable-optimizations --with-system-ffi \
    && make -j"$(nproc)" \
    && make altinstall \
    && echo "/usr/local/lib" > /etc/ld.so.conf.d/python37.conf \
    && ldconfig \
    && ln -sf /usr/local/bin/python3.7 /usr/local/bin/python \
    && ln -sf /usr/local/bin/pip3.7 /usr/local/bin/pip \
    && rm -rf /tmp/Python.tgz "/tmp/Python-${PYTHON_VERSION}"

RUN pip config set global.index-url ${PIP_INDEX_URL} \
    && pip config set global.trusted-host ${PIP_TRUSTED_HOST}

RUN pip install --no-cache-dir --timeout 120 --retries 10 setuptools wheel \
    && pip install --no-cache-dir --timeout 120 --retries 10 \
        Cython==0.29.14 \
    && pip install --no-cache-dir --timeout 120 --retries 10 --no-build-isolation \
        numpy==1.18.5 \
    && pip install --no-cache-dir --timeout 120 --retries 10 \
        h5py==2.8.0 \
        protobuf==3.19.0 \
        keras_preprocessing==1.1.2

# Bazel 0.26.0 has no official linux-aarch64 installer; bootstrap it from
# the architecture-independent distribution archive.
RUN curl -fSL "https://github.com/bazelbuild/bazel/releases/download/${BAZEL_VERSION}/bazel-${BAZEL_VERSION}-dist.zip" \
        -o /tmp/bazel-dist.zip

RUN mkdir -p /tmp/bazel-dist \
    && unzip -q /tmp/bazel-dist.zip -d /tmp/bazel-dist \
    && cd /tmp/bazel-dist \
    && grep -rl 'gettid' third_party/grpc/src/ | xargs sed -i 's/\bgettid/gettid_sys/g'

RUN cd /tmp/bazel-dist \
    && env EXTRA_BAZEL_ARGS="--host_javabase=@local_jdk//:jdk" bash ./compile.sh \
    && install -m 0755 output/bazel /usr/local/bin/bazel \
    && bazel version \
    && rm -rf /tmp/bazel-dist.zip /tmp/bazel-dist

RUN curl -fSL "https://github.com/tensorflow/tensorflow/archive/refs/tags/v${TENSORFLOW_VERSION}.zip" \
        -o /tmp/tensorflow.zip \
    && curl -fSL "https://github.com/grpc/grpc/archive/4566c2a29ebec0835643b972eb99f4306c4234a3.tar.gz" \
        -o /tmp/grpc.tar.gz

COPY patches/hwloc-no-sysctl.patch /tmp/patches/hwloc-no-sysctl.patch

RUN unzip -q /tmp/tensorflow.zip -d /tmp \
    && cd "/tmp/tensorflow-${TENSORFLOW_VERSION}" \
    && git apply /tmp/patches/hwloc-no-sysctl.patch

RUN mkdir -p /home/bazel_local

RUN tar -xzf /tmp/grpc.tar.gz -C /tmp \
    && cd /tmp/grpc-4566c2a29ebec0835643b972eb99f4306c4234a3 \
    && grep -rl 'gettid' src/ | xargs sed -i 's/\bgettid/gettid_sys/g' \
    && cd /tmp \
    && tar -czf /home/bazel_local/grpc-4566c2a29ebec0835643b972eb99f4306c4234a3.tar.gz \
        grpc-4566c2a29ebec0835643b972eb99f4306c4234a3

RUN GRPC_SHA256="$(sha256sum /home/bazel_local/grpc-4566c2a29ebec0835643b972eb99f4306c4234a3.tar.gz | awk '{print $1}')" \
    && cd "/tmp/tensorflow-${TENSORFLOW_VERSION}" \
    && sed -i "s/sha256 = \"67a6c26db56f345f7cee846e681db2c23f919eba46dd639b09462d1b6203d28c\"/sha256 = \"${GRPC_SHA256}\"/" tensorflow/workspace.bzl \
    && sed -i '/https:\/\/storage.googleapis.com\/mirror.tensorflow.org\/github.com\/grpc\/grpc\/archive\/4566c2a29ebec0835643b972eb99f4306c4234a3.tar.gz/i\            "file:///home/bazel_local/grpc-4566c2a29ebec0835643b972eb99f4306c4234a3.tar.gz",' tensorflow/workspace.bzl

RUN cd "/tmp/tensorflow-${TENSORFLOW_VERSION}" \
    && PYTHON_BIN_PATH=/usr/local/bin/python3.7 \
        PYTHON_LIB_PATH=/usr/local/lib/python3.7/site-packages \
        TF_ENABLE_XLA=0 \
        TF_NEED_GCP=0 \
        TF_NEED_HDFS=0 \
        TF_NEED_S3=0 \
        TF_NEED_KAFKA=0 \
        TF_NEED_OPENCL_SYCL=0 \
        TF_NEED_ROCM=0 \
        TF_NEED_CUDA=0 \
        TF_NEED_TENSORRT=0 \
        TF_DOWNLOAD_CLANG=0 \
        TF_NEED_MPI=0 \
        TF_NEED_VERBS=0 \
        CC_OPT_FLAGS="-Wno-sign-compare" \
        TF_SET_ANDROID_WORKSPACE=0 \
        TF_CONFIGURE_IOS=0 \
        ./configure \
    && bazel build --config=v1 --cxxopt="-D_GLIBCXX_USE_CXX11_ABI=0" \
        //tensorflow/tools/pip_package:build_pip_package

RUN cd "/tmp/tensorflow-${TENSORFLOW_VERSION}" \
    && ./bazel-bin/tensorflow/tools/pip_package/build_pip_package /tmp/tf_wheel

RUN pip install --no-cache-dir /tmp/tf_wheel/tensorflow-${TENSORFLOW_VERSION}-cp37-cp37m-linux_aarch64.whl

RUN mkdir -p /tmp/tf-import-check \
    && cd /tmp/tf-import-check \
    && python -c "import tensorflow as tf; print(tf.__version__)"

RUN rm -rf /tmp/tensorflow.zip "/tmp/tensorflow-${TENSORFLOW_VERSION}" \
        /tmp/grpc.tar.gz /tmp/grpc-4566c2a29ebec0835643b972eb99f4306c4234a3 \
        /tmp/tf_wheel /root/.cache/bazel /home/bazel_local

WORKDIR /workspace

CMD ["/bin/bash"]
