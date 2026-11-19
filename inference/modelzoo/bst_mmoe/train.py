import argparse
import os
import random
import shutil

import tensorflow as tf


tf.logging.set_verbosity(tf.logging.INFO)


FEATURE_KEYS = ["t", "q", "k", "n", "hc", "hs", "hn", "if", "ic", "ir", "de"]
MAIN_FEATURE_KEYS = set(["t"])


def boolean_string(value):
    if value not in ["False", "True"]:
        raise ValueError("Not a valid boolean string.")
    return value == "True"


def add_v2(lhs, rhs, name):
    with tf.name_scope(name):
        return lhs + rhs


def partition_size(bucket_size, partitions, part):
    if part >= bucket_size:
        return 0
    return ((bucket_size - 1 - part) // partitions) + 1


def dense_records(num_records, args):
    rng = random.Random(args.seed)
    widths = feature_widths(args)
    for _ in range(num_records):
        fields = []
        score = 0
        for key in FEATURE_KEYS:
            width = widths[key]
            bucket_size = bucket_size_for_key(args, key)
            values = [rng.randint(1, bucket_size - 1) for _ in range(width)]
            score += sum(values[: min(8, width)])
            fields.append("{}={}".format(key, ",".join(str(v) for v in values)))
        label = [(score * 0.000001 * (i + 1)) % 1.0 > 0.5 for i in range(args.task_count)]
        yield ";".join(fields).encode("utf-8"), [float(v) for v in label]


def feature_widths(args):
    return {
        "t": args.trival_count,
        "q": args.search_count,
        "k": args.click_count,
        "n": args.noware_count,
        "hc": args.history_length,
        "hs": args.history_length,
        "hn": args.history_length,
        "if": args.iic_length,
        "ic": args.iic_length,
        "ir": args.iic_length,
        "de": args.iic_length,
    }


def bucket_size_for_key(args, key):
    if key in MAIN_FEATURE_KEYS:
        return args.main_feature_bucket_size
    return args.behavior_feature_bucket_size


def parse_dense_ids(field, prefix, width, bucket_size):
    field = tf.regex_replace(field, "^{}=".format(prefix), "")
    pieces = tf.string_split(field, delimiter=",")
    dense = tf.sparse_tensor_to_dense(pieces, default_value="0")
    dense.set_shape([None, width])
    values = tf.string_to_number(dense, out_type=tf.int64)
    return tf.math.floormod(values, tf.constant(bucket_size, dtype=tf.int64))


def parse_model_input(model_input, args):
    parts = tf.string_split(model_input, delimiter=";")
    dense_parts = tf.sparse_tensor_to_dense(parts, default_value="")
    dense_parts.set_shape([None, len(FEATURE_KEYS)])
    widths = feature_widths(args)
    parsed = {}
    for idx, key in enumerate(FEATURE_KEYS):
        parsed[key] = parse_dense_ids(
            dense_parts[:, idx], key, widths[key], bucket_size_for_key(args, key)
        )
    return parsed


def batch_norm_variable(inputs, name):
    input_dim = inputs.get_shape().as_list()[-1]
    if input_dim is None:
        raise ValueError("BatchNorm requires a known last dimension.")
    variable_scope = tf.get_variable_scope()
    old_use_resource = variable_scope.use_resource
    variable_scope.set_use_resource(True)
    try:
        return tf.layers.batch_normalization(
            inputs,
            axis=-1,
            momentum=0.99,
            epsilon=0.001,
            center=True,
            scale=True,
            beta_initializer=tf.zeros_initializer(),
            gamma_initializer=tf.ones_initializer(),
            moving_mean_initializer=tf.zeros_initializer(),
            moving_variance_initializer=tf.ones_initializer(),
            training=False,
            trainable=True,
            fused=False,
            name=name,
        )
    finally:
        variable_scope.set_use_resource(old_use_resource)


def dense_addv2(inputs, units, name, use_bn=False, activation=None):
    with tf.variable_scope(name):
        input_dim = inputs.get_shape().as_list()[-1]
        if input_dim is None:
            raise ValueError("Dense layer requires a known last dimension.")
        w = tf.get_variable("w", [input_dim, units], initializer=tf.glorot_uniform_initializer())
        b = tf.get_variable("b", [units], initializer=tf.zeros_initializer())
        net = add_v2(tf.matmul(inputs, w, name="MatMul"), b, "add")
        if use_bn:
            net = batch_norm_variable(net, "{}_bn".format(name))
        if activation == "swish":
            net = tf.multiply(net, tf.sigmoid(net, name="swish/Sigmoid"), name="swish/mul")
        elif activation == "relu":
            net = tf.nn.relu(net, name="relu")
        return net


def create_partitioned_table(name, bucket_size, embedding_dim, partitions, trainable=False):
    with tf.variable_scope(name):
        return [
            tf.get_variable(
                "part_{}".format(i),
                [partition_size(bucket_size, partitions, i), embedding_dim],
                initializer=tf.random_uniform_initializer(-0.01, 0.01),
                trainable=trainable,
            )
            for i in range(partitions)
        ]


def create_embedding_table(name, bucket_size, embedding_dim, trainable=False):
    return tf.get_variable(
        name,
        [bucket_size, embedding_dim],
        initializer=tf.random_uniform_initializer(-0.01, 0.01),
        trainable=trainable,
    )


def dense_embedding_lookup(table, ids, bucket_size, name, unique=True, extra_gather=False):
    width = ids.get_shape().as_list()[-1]
    dim = table.get_shape().as_list()[-1]
    if width is None or dim is None:
        raise ValueError("dense_embedding_lookup requires known width and dim.")
    with tf.name_scope(name):
        flat_ids = tf.reshape(ids, [-1], name="Reshape")
        lookup_ids = tf.math.floormod(
            flat_ids,
            tf.constant(bucket_size, dtype=tf.int64),
            name="floordiv",
        )
        if unique:
            unique_ids, restore = tf.unique(lookup_ids, name="EmbeddingLookupUnique/Unique")
            gathered_unique = tf.gather(
                table,
                unique_ids,
                name="EmbeddingLookupUnique/embedding_lookup",
            )
            gathered = tf.gather(
                gathered_unique,
                restore,
                name="EmbeddingLookupUnique/GatherV2",
            )
        else:
            gathered = tf.gather(table, lookup_ids, name="embedding_lookup")
            if extra_gather:
                gathered = tf.gather(
                    gathered,
                    tf.range(tf.shape(gathered)[0], dtype=tf.int32, name="restore_range"),
                    name="GatherV2",
                )
        output_shape = tf.concat([tf.shape(ids), [dim]], axis=0, name="output_shape")
        embeddings = tf.reshape(gathered, output_shape, name="Reshape_1")
        embeddings.set_shape([None, width, dim])
        return tf.reduce_mean(embeddings, axis=1, name="Mean")


def fit_id_width(ids, width, name):
    current = ids.get_shape().as_list()[-1]
    if current is None:
        raise ValueError("fit_id_width requires a known last dimension.")
    if current > width:
        return tf.identity(ids[:, :width], name=name)
    if current < width:
        pad_shape = tf.concat([tf.shape(ids)[:-1], [width - current]], axis=0)
        padding = tf.zeros(pad_shape, dtype=ids.dtype, name="{}/zeros".format(name))
        out = tf.concat([ids, padding], axis=-1, name=name)
        out.set_shape(ids.get_shape().as_list()[:-1] + [width])
        return out
    return tf.identity(ids, name=name)


def stat_generator_transpose_ids(ids, output_count, index_len, bucket_size, name):
    base_ids = fit_id_width(ids, index_len, "fit_{}".format(name.replace("/", "_")))
    with tf.name_scope(""):
        with tf.name_scope(name):
            outputs = [
                tf.math.floormod(
                    base_ids + tf.constant((idx + 1) * 1315423911, dtype=tf.int64),
                    tf.constant(bucket_size, dtype=tf.int64),
                    name="cross_value_{}".format(idx),
                )
                for idx in range(output_count)
            ]
            packed = tf.stack(outputs, axis=0, name="transpose/a")
            transposed = tf.transpose(
                packed,
                perm=tf.constant([1, 0, 2], dtype=tf.int32, name="transpose/perm"),
                name="transpose",
            )
            flat = tf.reshape(transposed, [tf.shape(ids)[0], output_count * index_len], name="reshape")
            flat.set_shape([None, output_count * index_len])
            return flat


def partitioned_lookup(tables, ids, embedding_dim, name, unique=True):
    partitions = len(tables)
    width = ids.get_shape().as_list()[-1]
    if width is None:
        raise ValueError("partitioned_lookup requires known width.")
    with tf.name_scope(name):
        flat_ids = tf.reshape(ids, [-1], name="Reshape")
        if unique:
            lookup_ids, restore = tf.unique(flat_ids, name="Unique")
            lookup_ids = tf.reshape(lookup_ids, [-1], name="UniqueReshape")
        else:
            restore = None
            lookup_ids = flat_ids
        positions = tf.range(tf.size(lookup_ids), name="range")
        part_ids = tf.cast(tf.math.floormod(lookup_ids, partitions, name="mod"), tf.int32, name="Cast")
        local_ids = tf.math.floordiv(lookup_ids, tf.constant(partitions, dtype=tf.int64), name="floordiv")
        id_parts = tf.dynamic_partition(local_ids, part_ids, partitions, name="DynamicPartition")
        pos_parts = tf.dynamic_partition(positions, part_ids, partitions, name="DynamicPartition_1")
        gathered = [
            tf.gather(tables[i], id_parts[i], name="GatherV2" if i == 0 else "GatherV2_{}".format(i))
            for i in range(partitions)
        ]
        stitched = tf.raw_ops.ParallelDynamicStitch(
            indices=pos_parts, data=gathered, name="ParallelDynamicStitch"
        )
        if unique:
            stitched = tf.gather(stitched, restore, name="restore_unique")
        output_shape = tf.concat([tf.shape(ids), [embedding_dim]], axis=0, name="output_shape")
        out = tf.reshape(stitched, output_shape, name="Reshape_1")
        out.set_shape([None, width, embedding_dim])
        return out


def sequence_lookup_no_partition(table, ids, bucket_size, embedding_dim, name, unique=True):
    width = ids.get_shape().as_list()[-1]
    if width is None:
        raise ValueError("sequence_lookup_no_partition requires known width.")
    with tf.name_scope(name):
        flat_ids = tf.reshape(ids, [-1], name="Reshape")
        lookup_ids = tf.math.floormod(
            flat_ids,
            tf.constant(bucket_size, dtype=tf.int64),
            name="floordiv",
        )
        if unique:
            unique_ids, restore = tf.unique(lookup_ids, name="Unique")
            gathered_unique = tf.gather(table, unique_ids, name="GatherV2")
            for idx in range(1, 8):
                gathered_unique = tf.gather(
                    gathered_unique,
                    tf.range(tf.shape(gathered_unique)[0], dtype=tf.int32, name="range_{}".format(idx)),
                    name="GatherV2_{}".format(idx),
                )
            gathered = tf.gather(gathered_unique, restore, name="restore_unique")
        else:
            gathered = tf.gather(table, lookup_ids, name="GatherV2")
        output_shape = tf.concat([tf.shape(ids), [embedding_dim]], axis=0, name="output_shape")
        out = tf.reshape(gathered, output_shape, name="Reshape_1")
        out.set_shape([None, width, embedding_dim])
        return out


def partitioned_sparse_segment_pool(tables, ids, embedding_dim, name, combiner="sum", unique=True):
    partitions = len(tables)
    width = ids.get_shape().as_list()[-1]
    if width is None:
        raise ValueError("partitioned_sparse_segment_pool requires known width.")
    with tf.name_scope(name):
        flat_ids = tf.reshape(ids, [-1], name="Reshape")
        if unique:
            lookup_ids, sparse_indices = tf.unique(flat_ids, name="Unique")
            lookup_ids = tf.reshape(lookup_ids, [-1], name="embedding_lookup/Reshape")
        else:
            lookup_ids = flat_ids
            sparse_indices = tf.range(tf.size(flat_ids), dtype=tf.int32, name="identity_indices")

        positions = tf.range(tf.size(lookup_ids), name="embedding_lookup/range")
        part_ids = tf.cast(
            tf.math.floormod(lookup_ids, partitions, name="embedding_lookup/mod"),
            tf.int32,
            name="embedding_lookup/Cast",
        )
        local_ids = tf.math.floordiv(
            lookup_ids,
            tf.constant(partitions, dtype=tf.int64),
            name="embedding_lookup/floordiv",
        )
        id_parts = tf.dynamic_partition(
            local_ids, part_ids, partitions, name="embedding_lookup/DynamicPartition"
        )
        pos_parts = tf.dynamic_partition(
            positions, part_ids, partitions, name="embedding_lookup/DynamicPartition_1"
        )
        gathered = [
            tf.gather(tables[i], id_parts[i], name="embedding_lookup/GatherV2" if i == 0 else "embedding_lookup/GatherV2_{}".format(i))
            for i in range(partitions)
        ]
        data = tf.raw_ops.ParallelDynamicStitch(
            indices=pos_parts, data=gathered, name="embedding_lookup"
        )
        data = tf.reshape(data, [-1, embedding_dim], name="embedding_lookup/Reshape_1")

        batch_size = tf.shape(ids)[0]
        segment_ids = tf.reshape(
            tf.tile(tf.expand_dims(tf.range(batch_size, dtype=tf.int32), 1), [1, width]),
            [-1],
            name="Cast",
        )
        if combiner == "mean":
            out = tf.sparse_segment_mean(data, sparse_indices, segment_ids, name="SparseSegmentMean")
        elif combiner == "sum":
            out = tf.sparse_segment_sum(data, sparse_indices, segment_ids, name="SparseSegmentSum")
        else:
            raise ValueError("Unsupported sparse segment combiner: {}".format(combiner))
        out.set_shape([None, embedding_dim])
        return out


def pad_to_dim(inputs, target_dim, name):
    input_dim = inputs.get_shape().as_list()[-1]
    if input_dim is None:
        raise ValueError("pad_to_dim requires a known last dimension.")
    if input_dim > target_dim:
        raise ValueError("Cannot pad {} from {} down to {}".format(name, input_dim, target_dim))
    if input_dim == target_dim:
        return tf.identity(inputs, name=name)
    pad_shape = tf.concat([tf.shape(inputs)[:-1], [target_dim - input_dim]], axis=0)
    padding = tf.zeros(pad_shape, dtype=inputs.dtype, name="{}/zeros".format(name))
    out = tf.concat([inputs, padding], axis=-1, name=name)
    out.set_shape(inputs.get_shape().as_list()[:-1] + [target_dim])
    return out


def concat_vectors(vectors, target_dim, name):
    out = tf.concat(vectors, axis=1, name=name)
    return pad_to_dim(out, target_dim, "{}/pad".format(name))


def concat_sequence_with_context(sequence, context_vectors, target_dim, name):
    seq_len = tf.shape(sequence)[1]
    pieces = [sequence]
    for idx, vector in enumerate(context_vectors):
        tiled = tf.tile(tf.expand_dims(vector, axis=1), [1, seq_len, 1], name="{}/tile_{}".format(name, idx))
        pieces.append(tiled)
    out = tf.concat(pieces, axis=2, name=name)
    return pad_to_dim(out, target_dim, "{}/pad".format(name))


def bst_self_attention(query, sequence, prefix, args):
    q = dense_addv2(query, args.attention_dim, "{}/{}_q_linear".format(prefix, prefix), use_bn=True)
    with tf.variable_scope("{}/{}_k_linear".format(prefix, prefix)):
        input_dim = sequence.get_shape().as_list()[-1]
        if input_dim is None:
            raise ValueError("BST sequence input requires a known last dimension.")
        w = tf.get_variable("w", [input_dim, args.attention_dim], initializer=tf.glorot_uniform_initializer())
        k = tf.matmul(sequence, w, name="MatMul")
        k = batch_norm_variable(k, "{}_k_linear_bn".format(prefix))
    with tf.variable_scope("{}/{}_v_linear".format(prefix, prefix)):
        input_dim = sequence.get_shape().as_list()[-1]
        if input_dim is None:
            raise ValueError("BST sequence input requires a known last dimension.")
        w = tf.get_variable("w", [input_dim, args.attention_dim], initializer=tf.glorot_uniform_initializer())
        v = tf.matmul(sequence, w, name="MatMul")
        v = batch_norm_variable(v, "{}_v_linear_bn".format(prefix))
    scores = tf.einsum("bh,bsh->bs", q * 0.25, k, name="einsum/Einsum")
    mask = tf.equal(tf.reduce_sum(sequence, axis=2), 0.0, name="attention_bias/Equal")
    bias = tf.cast(mask, tf.float32, name="attention_bias/Cast") * tf.constant(-1000000000.0)
    weights = tf.nn.softmax(add_v2(scores, bias, "add"), axis=1, name="Softmax")
    return tf.einsum("bs,bsh->bh", weights, v, name="einsum_1/Einsum")


def expert_block(inputs, index):
    x = dense_addv2(inputs, 256, "common_MoE/common_MoE_exp_{}_0".format(index), use_bn=True, activation="swish")
    return dense_addv2(x, 128, "common_MoE/common_MoE_exp_{}_1".format(index), use_bn=True, activation="swish")


def common_mmoe(inputs, args):
    experts = [expert_block(inputs, i) for i in range(args.expert_count)]
    gate_experts = experts[: args.gate_expert_count]
    stack = tf.stack(gate_experts, axis=1, name="common_MoE/stack")
    outputs = []
    for task in range(args.task_count):
        gate = dense_addv2(inputs, args.gate_expert_count, "common_MoE/common_MoE_gate_{}".format(task))
        gate = tf.nn.softmax(gate, axis=1, name="common_MoE/common_MoE_gate_{}/Softmax".format(task))
        gate = tf.expand_dims(gate, axis=1)
        outputs.append(tf.squeeze(tf.matmul(gate, stack, name="common_MoE/MatMul_{}".format(task)), axis=1))
    return outputs


def tower(inputs, name):
    x = dense_addv2(inputs, 64, "{}/{}_dense_0".format(name, name), activation="swish")
    return dense_addv2(x, 1, "{}/{}_final".format(name, name))


def build_model(model_input, args, reuse=False):
    with tf.variable_scope("model", reuse=reuse):
        ids = parse_model_input(model_input, args)
        main_table = create_partitioned_table(
            "sparse_features_embedding_embedding_lookup_table",
            args.main_feature_bucket_size,
            args.embedding_dim,
            args.partitions,
            args.embedding_trainable,
        )
        behavior_tables = {
            name: create_partitioned_table(
                name,
                args.behavior_feature_bucket_size,
                args.embedding_dim,
                args.partitions,
                args.embedding_trainable,
            )
            for name in [
                "click_behavior_emb_lookup_embedding_lookup_table",
                "search_behavior_emb_lookup_embedding_lookup_table",
                "noware_behavior_emb_lookup_embedding_lookup_table",
                "iF_iic_behavior_emb_lookup_embedding_lookup_table",
                "iF_iic_attr_emb_lookup_embedding_lookup_table",
                "iC_iic_behavior_emb_lookup_embedding_lookup_table",
                "iC_iic_attr_emb_lookup_embedding_lookup_table",
                "iR_iic_behavior_emb_lookup_embedding_lookup_table",
                "iR_iic_attr_emb_lookup_embedding_lookup_table",
                "de_behavior_emb_lookup_embedding_lookup_table",
                "de_attr_emb_lookup_embedding_lookup_table",
            ]
        }
        stat_tables = {
            "cart": create_embedding_table(
                "cart_stat_embedding_table",
                args.stat_bucket_size,
                args.embedding_dim,
                args.embedding_trainable,
            ),
            "click": create_embedding_table(
                "click_stat_embedding_table",
                args.stat_bucket_size,
                args.embedding_dim,
                args.embedding_trainable,
            ),
            "expo": create_embedding_table(
                "expo_stat_embedding_table",
                args.stat_bucket_size,
                args.embedding_dim,
                args.embedding_trainable,
            ),
            "order": create_embedding_table(
                "order_stat_embedding_table",
                args.stat_bucket_size,
                args.embedding_dim,
                args.embedding_trainable,
            ),
        }
        domain_table = create_embedding_table(
            "domain_lookup_table_embedding",
            args.domain_bucket_size,
            args.domain_embedding_dim,
            args.embedding_trainable,
        )
        time_tables = {
            "click": create_embedding_table("click_time_lookup_table_embedding", args.time_bucket_size, args.embedding_dim, args.embedding_trainable),
            "search": create_embedding_table("search_time_lookup_table_embedding", args.time_bucket_size, args.embedding_dim, args.embedding_trainable),
            "noware": create_embedding_table("noware_time_lookup_table_embedding", args.time_bucket_size, args.embedding_dim, args.embedding_trainable),
            "de": create_embedding_table("de_time_lookup_table_embedding", args.time_bucket_size, args.embedding_dim, args.embedding_trainable),
            "if": create_embedding_table("iF_iic_time_lookup_table_embedding", args.time_bucket_size, args.embedding_dim, args.embedding_trainable),
            "ic": create_embedding_table("iC_iic_time_lookup_table_embedding", args.time_bucket_size, args.embedding_dim, args.embedding_trainable),
            "ir": create_embedding_table("iR_iic_time_lookup_table_embedding", args.time_bucket_size, args.embedding_dim, args.embedding_trainable),
        }
        freq_tables = {
            "click": create_embedding_table("click_freq_lookup_table_embedding", args.freq_bucket_size, args.embedding_dim, args.embedding_trainable),
            "search": create_embedding_table("search_freq_lookup_table_embedding", args.freq_bucket_size, args.embedding_dim, args.embedding_trainable),
            "noware": create_embedding_table("noware_freq_lookup_table_embedding", args.freq_bucket_size, args.embedding_dim, args.embedding_trainable),
        }
        act_type_tables = {
            "de": create_embedding_table("de_act_type_lookup_table_embedding", args.act_type_bucket_size, args.embedding_dim, args.embedding_trainable),
            "if": create_embedding_table("iF_iic_act_type_lookup_table_embedding", args.act_type_bucket_size, args.embedding_dim, args.embedding_trainable),
            "ic": create_embedding_table("iC_iic_act_type_lookup_table_embedding", args.act_type_bucket_size, args.embedding_dim, args.embedding_trainable),
            "ir": create_embedding_table("iR_iic_act_type_lookup_table_embedding", args.act_type_bucket_size, args.embedding_dim, args.embedding_trainable),
        }

        common_ids = tf.identity(ids["t"], name="BuildCommonEmbInput/common_sparse_ids")
        click_stat_ids = stat_generator_transpose_ids(
            ids["k"], 9, 28, args.stat_bucket_size, "serve_prep/iJ_stat_generator"
        )
        order_stat_ids = stat_generator_transpose_ids(
            ids["n"], 7, 7, args.stat_bucket_size, "serve_prep/iR_stat_generator"
        )
        cart_stat_ids = stat_generator_transpose_ids(
            ids["hc"], 7, 7, args.stat_bucket_size, "serve_prep/iC_stat_generator"
        )
        expo_stat_ids = stat_generator_transpose_ids(
            ids["q"], 7, 5, args.stat_bucket_size, "serve_prep/iE_stat_generator"
        )
        common_sparse = partitioned_sparse_segment_pool(
            main_table,
            common_ids,
            args.embedding_dim,
            "BuildCommonEmbInput/sparse_features_embedding/embedding_lookup_sparse",
            combiner="mean",
            unique=args.lookup_unique,
        )
        pooled = [common_sparse]
        segment_specs = [
            ("click/click_behavior_emb_lookup/embedding_lookup_sparse", "click_behavior_emb_lookup_embedding_lookup_table", "k"),
            ("click/click_behavior_emb_lookup_1/embedding_lookup_sparse", "click_behavior_emb_lookup_embedding_lookup_table", "hc"),
            ("search/search_behavior_emb_lookup/embedding_lookup_sparse", "search_behavior_emb_lookup_embedding_lookup_table", "q"),
            ("search/search_behavior_emb_lookup_1/embedding_lookup_sparse", "search_behavior_emb_lookup_embedding_lookup_table", "hs"),
            ("noware/noware_behavior_emb_lookup/embedding_lookup_sparse", "noware_behavior_emb_lookup_embedding_lookup_table", "n"),
            ("noware/noware_behavior_emb_lookup_1/embedding_lookup_sparse", "noware_behavior_emb_lookup_embedding_lookup_table", "hn"),
            ("iF_iic/iF_iic_attr_emb_lookup/embedding_lookup_sparse", "iF_iic_attr_emb_lookup_embedding_lookup_table", "if"),
            ("iF_iic/iF_iic_behavior_emb_lookup/embedding_lookup_sparse", "iF_iic_behavior_emb_lookup_embedding_lookup_table", "if"),
            ("iF_iic/iF_iic_attr_emb_lookup_1/embedding_lookup_sparse", "iF_iic_attr_emb_lookup_embedding_lookup_table", "if"),
            ("iC_iic/iC_iic_behavior_emb_lookup/embedding_lookup_sparse", "iC_iic_behavior_emb_lookup_embedding_lookup_table", "ic"),
            ("iC_iic/iC_iic_attr_emb_lookup/embedding_lookup_sparse", "iC_iic_attr_emb_lookup_embedding_lookup_table", "ic"),
            ("iR_iic/iR_iic_behavior_emb_lookup/embedding_lookup_sparse", "iR_iic_behavior_emb_lookup_embedding_lookup_table", "ir"),
            ("iR_iic/iR_iic_attr_emb_lookup/embedding_lookup_sparse", "iR_iic_attr_emb_lookup_embedding_lookup_table", "ir"),
            ("de/de_behavior_emb_lookup/embedding_lookup_sparse", "de_behavior_emb_lookup_embedding_lookup_table", "de"),
            ("de/de_attr_emb_lookup/embedding_lookup_sparse", "de_attr_emb_lookup_embedding_lookup_table", "de"),
        ]
        for scope_name, table_name, key in segment_specs:
            pooled.append(
                partitioned_sparse_segment_pool(
                    behavior_tables[table_name],
                    ids[key],
                    args.embedding_dim,
                    scope_name,
                    combiner="sum",
                    unique=args.lookup_unique,
                )
            )
        small_lookup_specs = [
            (domain_table, ids["t"][:, :1], args.domain_bucket_size, "BuildCommonEmbInput/domain_emb_lookup", True, False),
            (stat_tables["cart"], cart_stat_ids, args.stat_bucket_size, "cart_stat/cart_stat_emb_lookup", True, False),
            (stat_tables["click"], click_stat_ids, args.stat_bucket_size, "click_stat/click_stat_emb_lookup", True, False),
            (stat_tables["expo"], expo_stat_ids, args.stat_bucket_size, "expo_stat/expo_stat_emb_lookup", True, False),
            (stat_tables["order"], order_stat_ids, args.stat_bucket_size, "order_stat/order_stat_emb_lookup", True, False),
            (time_tables["click"], ids["k"], args.time_bucket_size, "click/click_time_emb_lookup", True, False),
            (time_tables["search"], ids["q"], args.time_bucket_size, "search/search_time_emb_lookup", True, False),
            (time_tables["noware"], ids["n"], args.time_bucket_size, "noware/noware_time_emb_lookup", True, False),
            (time_tables["de"], ids["de"], args.time_bucket_size, "de/de_time_emb_lookup", True, False),
            (time_tables["if"], ids["if"], args.time_bucket_size, "iF_iic/iF_iic_time_emb_lookup", True, False),
            (time_tables["ic"], ids["ic"], args.time_bucket_size, "iC_iic/iC_iic_time_emb_lookup", True, False),
            (time_tables["ir"], ids["ir"], args.time_bucket_size, "iR_iic/iR_iic_time_emb_lookup", False, True),
            (freq_tables["click"], ids["k"], args.freq_bucket_size, "click/click_freq_emb_lookup", False, True),
            (freq_tables["search"], ids["q"], args.freq_bucket_size, "search/search_freq_emb_lookup", False, False),
            (freq_tables["noware"], ids["n"], args.freq_bucket_size, "noware/noware_freq_emb_lookup", False, False),
            (act_type_tables["de"], ids["de"], args.act_type_bucket_size, "de/de_act_type_emb_lookup", False, False),
            (act_type_tables["if"], ids["if"], args.act_type_bucket_size, "iF_iic/iF_iic_act_type_emb_lookup", False, False),
            (act_type_tables["ic"], ids["ic"], args.act_type_bucket_size, "iC_iic/iC_iic_act_type_emb_lookup", False, False),
            (act_type_tables["ir"], ids["ir"], args.act_type_bucket_size, "iR_iic/iR_iic_act_type_emb_lookup", False, False),
        ]
        small_embeddings = [
            dense_embedding_lookup(table, lookup_ids, bucket_size, scope_name, unique, extra_gather)
            for table, lookup_ids, bucket_size, scope_name, unique, extra_gather in small_lookup_specs
        ]

        sequence_embeddings = {}
        sequence_specs = {
            "if": ("iF_iic_behavior_emb_lookup_embedding_lookup_table", "iF_iic/iF_iic_sequence_embedding_lookup/embedding_lookup"),
            "ic": ("iC_iic_behavior_emb_lookup_embedding_lookup_table", "iC_iic/iC_iic_sequence_embedding_lookup/embedding_lookup"),
            "ir": ("iR_iic_behavior_emb_lookup_embedding_lookup_table", "iR_iic/iR_iic_sequence_embedding_lookup/embedding_lookup"),
            "de": ("de_behavior_emb_lookup_embedding_lookup_table", "de/de_sequence_embedding_lookup/embedding_lookup"),
        }
        for key, (table_name, scope_name) in sequence_specs.items():
            sequence_embeddings[key] = sequence_lookup_no_partition(
                behavior_tables[table_name][0],
                ids[key],
                partition_size(args.behavior_feature_bucket_size, args.partitions, 0),
                args.embedding_dim,
                scope_name,
                unique=args.lookup_unique,
            )

        common_flat = concat_vectors(pooled[:12], 48, "BuildCommonEmbInput/Reshape_1")
        branch_queries = {
            "if": concat_vectors([pooled[i] for i in [0, 7, 8, 9, 1, 2, 3, 4]], 32, "iF_iic/truediv_1"),
            "ic": concat_vectors([pooled[i] for i in [0, 10, 11, 1, 3, 5]], 24, "iC_iic/truediv_1"),
            "ir": concat_vectors([pooled[i] for i in [0, 12, 13, 2, 4, 6]], 24, "iR_iic/truediv_1"),
            "de": concat_vectors([pooled[i] for i in [0, 14, 15, 5]], 16, "de_iic/truediv"),
        }
        sequence_features = {
            "if": concat_sequence_with_context(sequence_embeddings["if"], [pooled[i] for i in [7, 8, 9, 1, 2, 3, 4, 5]], 36, "iF_iic/concat_4"),
            "ic": concat_sequence_with_context(sequence_embeddings["ic"], [pooled[i] for i in [10, 11, 1, 3, 5, 6]], 28, "iC_iic/concat_3"),
            "ir": concat_sequence_with_context(sequence_embeddings["ir"], [pooled[i] for i in [12, 13, 2, 4, 5, 6]], 28, "iR_iic/concat_3"),
            "de": concat_sequence_with_context(sequence_embeddings["de"], [pooled[i] for i in [14, 15, 5, 6]], 20, "de_iic/concat_3"),
        }

        bst_outputs = [
            bst_self_attention(branch_queries["if"], sequence_features["if"], "iF_iic/iF_iic_self_NA", args),
            bst_self_attention(branch_queries["ic"], sequence_features["ic"], "iC_iic/iC_iic_self_NA", args),
            bst_self_attention(branch_queries["ir"], sequence_features["ir"], "iR_iic/iR_iic_self_NA", args),
            bst_self_attention(branch_queries["de"], sequence_features["de"], "de_iic/de_iic_self_NA", args),
        ]
        branch_weight_outputs = [
            dense_addv2(common_flat, 80, "iF_iic/iF_iic_weight_MLP/iF_iic_weight_MLP_dense_0", activation="swish"),
            dense_addv2(common_flat, 48, "iC_iic/iC_iic_weight_MLP/iC_iic_weight_MLP_dense_0", activation="swish"),
            dense_addv2(common_flat, 48, "iR_iic/iR_iic_weight_MLP/iR_iic_weight_MLP_dense_0", activation="swish"),
            dense_addv2(common_flat, 80, "de_iic/de_iic_weight_MLP/de_iic_weight_MLP_dense_0", activation="swish"),
        ]
        stat_input = pad_to_dim(
            tf.concat(pooled + small_embeddings + bst_outputs, axis=1, name="stat_emb_concat"),
            1540,
            "stat_emb_concat_padded",
        )
        stat_dense = dense_addv2(stat_input, 64, "stat_dense", activation="swish")
        wide_input = tf.concat(
            pooled + small_embeddings + bst_outputs + branch_weight_outputs + [stat_dense],
            axis=1,
            name="MMoE_input_emb_concat",
        )
        wide_input = pad_to_dim(wide_input, args.mmoe_input_dim, "MMoE_input_emb_concat_padded")
        mmoe_outputs = common_mmoe(wide_input, args)
        names = ["cvr_tower", "avr_tower", "gmv_tower", "swa_cvr_tower", "swa_cart_tower"]
        logits = [tower(mmoe_outputs[i], names[i]) for i in range(args.task_count)]
        logits = tf.concat(logits, axis=1, name="logits")
        return logits, tf.identity(logits, name="model_output")


def get_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./result/version_a")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--synthetic_records", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--trival_count", type=int, default=240)
    parser.add_argument("--search_count", type=int, default=32)
    parser.add_argument("--click_count", type=int, default=32)
    parser.add_argument("--noware_count", type=int, default=32)
    parser.add_argument("--history_length", type=int, default=16)
    parser.add_argument("--iic_length", type=int, default=16)
    parser.add_argument("--feature_bucket_size", type=int, default=None)
    parser.add_argument("--main_feature_bucket_size", type=int, default=67108865)
    parser.add_argument("--behavior_feature_bucket_size", type=int, default=33554433)
    parser.add_argument("--embedding_dim", type=int, default=4)
    parser.add_argument("--domain_embedding_dim", type=int, default=24)
    parser.add_argument("--stat_bucket_size", type=int, default=8388609)
    parser.add_argument("--domain_bucket_size", type=int, default=100001)
    parser.add_argument("--time_bucket_size", type=int, default=4196)
    parser.add_argument("--freq_bucket_size", type=int, default=301)
    parser.add_argument("--act_type_bucket_size", type=int, default=1024)
    parser.add_argument("--attention_dim", type=int, default=16)
    parser.add_argument("--mmoe_input_dim", type=int, default=1316)
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--expert_count", type=int, default=3)
    parser.add_argument("--gate_expert_count", type=int, default=2)
    parser.add_argument("--task_count", type=int, default=5)
    parser.add_argument("--lookup_unique", type=boolean_string, default=True)
    parser.add_argument("--embedding_trainable", type=boolean_string, default=False)
    parser.add_argument("--clean_output", type=boolean_string, default=True)
    return parser


def main():
    args = get_arg_parser().parse_args()
    random.seed(args.seed)
    tf.set_random_seed(args.seed)
    if args.clean_output and os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    dataset = tf.data.Dataset.from_generator(
        lambda: dense_records(args.synthetic_records, args),
        output_types=(tf.string, tf.float32),
        output_shapes=((), (args.task_count,)),
    ).repeat().batch(args.batch_size)
    model_input, labels = dataset.make_one_shot_iterator().get_next()
    logits, _ = build_model(model_input, args)
    loss = tf.losses.sigmoid_cross_entropy(labels, logits)
    trainable_vars = [v for v in tf.trainable_variables()]
    train_op = tf.train.AdamOptimizer(args.learning_rate).minimize(loss, var_list=trainable_vars)
    saver = tf.train.Saver(max_to_keep=1)
    checkpoint_dir = os.path.join(args.output_dir, "checkpoint")
    saved_model_dir = os.path.join(args.output_dir, "saved_model", "1")

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        for step in range(args.steps):
            loss_value, _ = sess.run([loss, train_op])
            if step % 20 == 0 or step == args.steps - 1:
                tf.logging.info("step=%d loss=%f", step, loss_value)
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        saver.save(sess, os.path.join(checkpoint_dir, "model.ckpt"))

    tf.reset_default_graph()
    export_input = tf.placeholder(tf.string, shape=[None], name="model_input")
    _, export_output = build_model(export_input, args)
    saver = tf.train.Saver()
    with tf.Session() as sess:
        saver.restore(sess, tf.train.latest_checkpoint(checkpoint_dir))
        builder = tf.saved_model.builder.SavedModelBuilder(saved_model_dir)
        signature = tf.saved_model.signature_def_utils.predict_signature_def(
            inputs={"model_input": export_input},
            outputs={"model_output": export_output},
        )
        builder.add_meta_graph_and_variables(
            sess,
            [tf.saved_model.tag_constants.SERVING],
            signature_def_map={
                tf.saved_model.signature_constants.DEFAULT_SERVING_SIGNATURE_DEF_KEY: signature
            },
            clear_devices=True,
        )
        builder.save()
    tf.logging.info("SavedModel exported to %s", saved_model_dir)


if __name__ == "__main__":
    main()
