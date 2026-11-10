import argparse
import os
import random
import shutil

import tensorflow as tf


tf.logging.set_verbosity(tf.logging.INFO)


def boolean_string(value):
    if value not in ["False", "True"]:
        raise ValueError("Not a valid boolean string.")
    return value == "True"


def add_v2(lhs, rhs, name):
    with tf.name_scope(name):
        return lhs + rhs


def parse_partition_skew(spec, partitions):
    weights = [0.0] * partitions
    other_weight = None
    if not spec:
        return [1.0 / partitions] * partitions
    for item in spec.split(","):
        if not item:
            continue
        key, value = item.split(":", 1)
        weight = float(value)
        key = key.strip().lower()
        if key == "other":
            other_weight = weight
        else:
            part = int(key)
            if part < 0 or part >= partitions:
                raise ValueError("partition id {} outside [0, {})".format(part, partitions))
            weights[part] += weight
    if other_weight is not None:
        unset = [i for i, weight in enumerate(weights) if weight == 0.0]
        if unset:
            for part in unset:
                weights[part] = other_weight / len(unset)
    total = sum(weights)
    if total <= 0.0:
        raise ValueError("partition skew must have positive total weight")
    return [weight / total for weight in weights]


def choose_partition(rng, weights):
    threshold = rng.random()
    cumulative = 0.0
    for part, weight in enumerate(weights):
        cumulative += weight
        if threshold <= cumulative:
            return part
    return len(weights) - 1


def partition_size(bucket_size, partitions, part):
    if bucket_size <= 0:
        raise ValueError("bucket_size must be positive")
    if part >= bucket_size:
        return 0
    return ((bucket_size - 1 - part) // partitions) + 1


def skewed_feature_ids(rng, count, bucket_size, partitions, skew_weights, unique_count):
    unique_count = max(1, min(unique_count, count))
    ids = []
    seen = set()
    attempts = 0
    while len(ids) < unique_count:
        part = choose_partition(rng, skew_weights)
        size = partition_size(bucket_size, partitions, part)
        if size <= 0:
            attempts += 1
            if attempts > partitions * 4:
                raise ValueError("partition skew selected only empty partitions")
            continue
        local_id = rng.randrange(size)
        value = local_id * partitions + part
        if value in seen:
            continue
        seen.add(value)
        ids.append(value)
    while len(ids) < count:
        ids.append(rng.choice(ids))
    rng.shuffle(ids)
    return ids


def synthetic_records(
    num_records,
    feature_count,
    seq_length,
    scenario_count,
    seed,
    feature_bucket_size,
    feature_partitions,
    feature_partition_skew,
    feature_unique_count,
):
    rng = random.Random(seed)
    skew_weights = parse_partition_skew(feature_partition_skew, feature_partitions)
    for _ in range(num_records):
        feature_ids = skewed_feature_ids(
            rng,
            feature_count,
            feature_bucket_size,
            feature_partitions,
            skew_weights,
            feature_unique_count,
        )
        seq_ids = [rng.randint(1, 10 ** 8) for _ in range(seq_length)]
        noware_ids = [rng.randint(1, 10 ** 8) for _ in range(seq_length)]
        scenario_ids = [rng.randint(1, 10 ** 6) for _ in range(scenario_count)]
        score = (
            sum(feature_ids[:8]) * 0.000001
            + sum(seq_ids[:8]) * 0.000002
            + sum(noware_ids[:8]) * 0.000003
            + sum(scenario_ids) * 0.00001
        )
        label0 = 1.0 if (score % 1.0) > 0.5 else 0.0
        label1 = 1.0 if ((score * 1.7) % 1.0) > 0.5 else 0.0
        model_input = "f={};s={};n={};c={}".format(
            ",".join(str(v) for v in feature_ids),
            ",".join(str(v) for v in seq_ids),
            ",".join(str(v) for v in noware_ids),
            ",".join(str(v) for v in scenario_ids),
        )
        yield model_input.encode("utf-8"), [label0, label1]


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
    dense_parts.set_shape([None, 4])
    feature_ids = parse_dense_ids(
        dense_parts[:, 0], "f", args.feature_count, args.feature_bucket_size
    )
    seq_ids = parse_dense_ids(
        dense_parts[:, 1], "s", args.seq_length, args.seq_bucket_size
    )
    noware_ids = parse_dense_ids(
        dense_parts[:, 2], "n", args.seq_length, args.seq_bucket_size
    )
    scenario_ids = parse_dense_ids(
        dense_parts[:, 3], "c", args.scenario_count, args.scenario_bucket_size
    )
    return feature_ids, seq_ids, noware_ids, scenario_ids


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
        w = tf.get_variable("w", shape=[input_dim, units], initializer=tf.glorot_uniform_initializer())
        b = tf.get_variable("b", shape=[units], initializer=tf.zeros_initializer())
        net = add_v2(tf.matmul(inputs, w, name="MatMul"), b, "add")
        if use_bn:
            net = batch_norm_variable(net, "{}_bn".format(name))
        if activation == "relu":
            net = tf.nn.relu(net, name="relu")
        elif activation == "swish":
            net = tf.multiply(net, tf.sigmoid(net, name="swish/Sigmoid"), name="swish/mul")
        return net


def attention_branch(query, facts, prefix, first_dim):
    length = facts.get_shape().as_list()[1]
    branch_dim = first_dim // 4
    query_dim = query.get_shape().as_list()[-1]
    facts_dim = facts.get_shape().as_list()[-1]
    if query_dim < branch_dim:
        query = tf.pad(query, [[0, 0], [0, branch_dim - query_dim]])
    elif query_dim > branch_dim:
        query = query[:, :branch_dim]
    if facts_dim < branch_dim:
        facts = tf.pad(facts, [[0, 0], [0, 0], [0, branch_dim - facts_dim]])
    elif facts_dim > branch_dim:
        facts = facts[:, :, :branch_dim]
    tiled_query = tf.tile(tf.expand_dims(query, 1), [1, length, 1])
    att_input = tf.concat(
        [tiled_query, facts, tiled_query - facts, tiled_query * facts], axis=2
    )
    att_input = tf.reshape(att_input, [-1, first_dim])
    hidden = dense_addv2(
        att_input,
        32,
        "{}/{}_dense_0".format(prefix, prefix),
        use_bn=True,
        activation="swish",
    )
    hidden = dense_addv2(
        hidden,
        16,
        "{}/{}_dense_1".format(prefix, prefix),
        use_bn=True,
        activation="swish",
    )
    score = dense_addv2(hidden, 1, "{}_final_layer".format(prefix), use_bn=False)
    score = tf.reshape(score, [-1, length], name="{}_scores".format(prefix))
    weights = tf.nn.softmax(score, axis=1, name="{}/softmax".format(prefix))
    return tf.reduce_sum(facts * tf.expand_dims(weights, 2), axis=1)


def segment_session_branch(table, ids, prefix):
    length = ids.get_shape().as_list()[1]
    dim = table.get_shape().as_list()[-1]
    if length is None or dim is None:
        raise ValueError("segment_session_branch requires known ids width and embedding dim.")
    with tf.name_scope(prefix):
        flat_ids = tf.reshape(ids, [-1], name="Reshape")
        unique_ids, restore = tf.unique(flat_ids, name="Unique")
        gathered_unique = tf.gather(table, unique_ids, name="embedding_lookup")
        gathered = tf.gather(gathered_unique, restore, name="GatherV2")
        batch_size = tf.shape(ids)[0]
        indices = tf.range(tf.size(flat_ids), dtype=tf.int32, name="range")
        segment_ids = tf.reshape(
            tf.tile(tf.expand_dims(tf.range(batch_size, dtype=tf.int32), 1), [1, length]),
            [-1],
            name="segment_ids",
        )
        mean = tf.sparse_segment_mean(gathered, indices, segment_ids, name="SparseSegmentMean")
        summed = tf.sparse_segment_sum(gathered, indices, segment_ids, name="SparseSegmentSum")
        return tf.concat([mean, summed], axis=1, name="concat")


def scenarized_branch(inputs, prefix):
    hidden = dense_addv2(inputs, 16, "{}/{}_dense_0".format(prefix, prefix), use_bn=True)
    hidden = dense_addv2(hidden, 8, "{}/{}_dense_1".format(prefix, prefix), use_bn=True)
    logit = dense_addv2(hidden, 1, "final_{}".format(prefix))
    return tf.sigmoid(logit, name="final_{}/sigmoid/Sigmoid".format(prefix))


def two_layer_block(inputs, prefix, units0, units1):
    hidden = dense_addv2(inputs, units0, "{}/{}_dense_0".format(prefix, prefix), use_bn=True, activation="relu")
    return dense_addv2(hidden, units1, "{}/{}_dense_1".format(prefix, prefix), use_bn=True, activation="relu")


def fit_width(inputs, width, name):
    current = inputs.get_shape().as_list()[-1]
    if current is None:
        raise ValueError("fit_width requires a known last dimension.")
    if current < width:
        return tf.pad(inputs, [[0, 0], [0, width - current]], name=name)
    if current > width:
        return tf.identity(inputs[:, :width], name=name)
    return tf.identity(inputs, name=name)


def create_partitioned_embedding_table(name, bucket_size, embedding_dim, partitions, trainable):
    return [
        tf.get_variable(
            "{}/part_{}".format(name, i),
            shape=[partition_size(bucket_size, partitions, i), embedding_dim],
            initializer=tf.random_uniform_initializer(-0.01, 0.01),
            trainable=trainable,
        )
        for i in range(partitions)
    ]


def partitioned_gather_embedding(tables, ids, embedding_dim, name, use_unique):
    """Mirror reference partitioned embedding lookup: partition, gather, stitch."""
    partitions = len(tables)
    width = ids.get_shape().as_list()[-1]
    if width is None:
        raise ValueError("partitioned_gather_embedding requires known id width.")
    with tf.name_scope(name):
        flat_ids = tf.reshape(ids, [-1], name="Reshape")
        if use_unique:
            unique_ids, restore_indices = tf.unique(flat_ids, name="Unique")
            lookup_ids = tf.reshape(unique_ids, [-1], name="UniqueReshape")
        else:
            restore_indices = None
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
            indices=pos_parts,
            data=gathered,
            name="ParallelDynamicStitch",
        )
        if use_unique:
            stitched = tf.gather(stitched, restore_indices, name="restore_unique")
        output_shape = tf.concat([tf.shape(ids), [embedding_dim]], axis=0, name="output_shape")
        embeddings = tf.reshape(stitched, output_shape, name="Reshape_1")
        embeddings.set_shape([None, width, embedding_dim])
        return embeddings


def mmoe_group(inputs, suffix):
    suffix_name = "_{}".format(suffix) if suffix else ""
    experts = []
    for i in range(3):
        experts.append(two_layer_block(inputs, "expert_{}{}".format(i, suffix_name), 256, 128))
    experts = tf.stack(experts, axis=1)

    gated_outputs = []
    gated_experts = experts[:, :2, :]
    for i in range(2):
        gate_hidden = two_layer_block(inputs, "gate_first_{}{}".format(i, suffix_name), 128, 64)
        gate = dense_addv2(gate_hidden, 2, "gate_{}{}".format(i, suffix_name))
        gate = tf.nn.softmax(gate, axis=1, name="gate_{}{}/softmax/Softmax".format(i, suffix_name))
        mixed = tf.reduce_sum(gated_experts * tf.expand_dims(gate, 2), axis=1)
        expert_2_anchor = tf.multiply(
            tf.reduce_sum(experts[:, 2, :], axis=1, keepdims=True),
            tf.constant(0.0, dtype=inputs.dtype),
            name="expert_2_anchor{}".format(suffix_name),
        )
        gated_outputs.append(add_v2(mixed, expert_2_anchor, "expert_2_anchor_add_{}{}".format(i, suffix_name)))
    return gated_outputs


def tower(inputs, prefix, with_decode, with_final):
    encoded = two_layer_block(inputs, "encode_{}".format(prefix), 64, 32)
    if not with_decode:
        return encoded
    decoded = two_layer_block(encoded, "decode_{}".format(prefix), 64, 32)
    if with_final:
        return dense_addv2(decoded, 2, "final_{}".format(prefix))
    return decoded


def build_model(model_input, args, reuse=False):
    with tf.variable_scope("model", reuse=reuse):
        feature_ids, seq_ids, noware_ids, scenario_ids = parse_model_input(model_input, args)

        feature_table = create_partitioned_embedding_table(
            "embedding_lookup_table",
            args.feature_bucket_size,
            args.feature_embedding_dim,
            args.feature_partitions,
            args.feature_table_trainable,
        )
        seq_table = tf.get_variable(
            "seq_embedding_lookup_table",
            shape=[args.seq_bucket_size, args.seq_embedding_dim],
            initializer=tf.random_uniform_initializer(-0.01, 0.01),
        )
        noware_seq_table = tf.get_variable(
            "noware_seq_embedding_lookup_table",
            shape=[args.seq_bucket_size, args.seq_embedding_dim],
            initializer=tf.random_uniform_initializer(-0.01, 0.01),
        )
        scenario_table = tf.get_variable(
            "scenarized_embedding_lookup_table",
            shape=[args.scenario_bucket_size, args.scenario_embedding_dim],
            initializer=tf.random_uniform_initializer(-0.01, 0.01),
        )

        feature_emb = partitioned_gather_embedding(
            feature_table,
            feature_ids,
            args.feature_embedding_dim,
            "sparse_features_embedding/embedding_lookup_sparse/embedding_lookup",
            args.feature_lookup_unique,
        )
        feature_emb_click = partitioned_gather_embedding(
            feature_table,
            feature_ids,
            args.feature_embedding_dim,
            "sparse_features_embedding_1/embedding_lookup_sparse/embedding_lookup",
            args.feature_lookup_unique,
        )
        flat_feature = tf.reshape(
            feature_emb,
            [-1, args.feature_count * args.feature_embedding_dim],
            name="feature_flatten",
        )
        flat_feature_click = tf.reshape(
            feature_emb_click,
            [-1, args.feature_count * args.feature_embedding_dim],
            name="feature_flatten_click",
        )
        seq_emb = tf.nn.embedding_lookup(seq_table, seq_ids)
        noware_seq_emb = tf.nn.embedding_lookup(noware_seq_table, noware_ids)
        session_segments = segment_session_branch(seq_table, seq_ids, "session_click_convertor")
        noware_session_segments = segment_session_branch(
            noware_seq_table,
            noware_ids,
            "noware_click_convertor",
        )
        scenario_emb = tf.reshape(
            tf.nn.embedding_lookup(scenario_table, scenario_ids),
            [-1, args.scenario_count * args.scenario_embedding_dim],
            name="scenario_flatten",
        )

        query = tf.reshape(feature_emb[:, :1, :], [-1, args.feature_embedding_dim])
        query_29 = tf.concat([query, scenario_emb[:, :19]], axis=1)
        query_26 = tf.concat([query, scenario_emb[:, :16]], axis=1)

        att = attention_branch(query_29, seq_emb, "attention_module", 116)
        noware_att = attention_branch(query_26, noware_seq_emb, "noware_attention_module", 104)
        att_click = attention_branch(query_29, seq_emb, "attention_module_click", 116)
        noware_att_click = attention_branch(query_26, noware_seq_emb, "noware_attention_module_click", 104)

        scenario = scenarized_branch(scenario_emb, "scenarized_module")
        scenario_click = scenarized_branch(scenario_emb, "scenarized_module_click")

        base = tf.concat(
            [flat_feature, att, noware_att, scenario, session_segments, noware_session_segments],
            axis=1,
        )
        base = fit_width(base, 1570, "concat_12")
        base_click = tf.concat(
            [
                flat_feature_click,
                att_click,
                noware_att_click,
                scenario_click,
                session_segments,
                noware_session_segments,
            ],
            axis=1,
        )
        base_click = fit_width(base_click, 1570, "concat_13")

        out0, out1 = mmoe_group(base, "")
        click0, click1 = mmoe_group(base_click, "click")

        tower0 = tower(out0, "tower_0", with_decode=True, with_final=True)
        _ = tower(click0, "tower_0_click", with_decode=False, with_final=False)
        tower1 = tower(out1, "tower_1", with_decode=True, with_final=True)
        _ = tower(click1, "tower_1_click", with_decode=False, with_final=False)

        logits = tf.concat([tower0[:, :1], tower1[:, :1]], axis=1, name="logits")
        return logits, tf.identity(logits, name="model_output")


def get_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./result/version_a")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--synthetic_records", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--feature_count", type=int, default=157)
    parser.add_argument("--seq_length", type=int, default=16)
    parser.add_argument("--scenario_count", type=int, default=3)
    parser.add_argument("--feature_bucket_size", type=int, default=600000)
    parser.add_argument("--seq_bucket_size", type=int, default=262145)
    parser.add_argument("--scenario_bucket_size", type=int, default=262145)
    parser.add_argument("--feature_embedding_dim", type=int, default=10)
    parser.add_argument("--seq_embedding_dim", type=int, default=12)
    parser.add_argument("--scenario_embedding_dim", type=int, default=10)
    parser.add_argument("--feature_partitions", type=int, default=12)
    parser.add_argument(
        "--feature_partition_skew",
        default="9:0.50,8:0.30,other:0.20",
        help="Residue distribution for synthetic feature ids, e.g. 9:0.50,8:0.30,other:0.20.",
    )
    parser.add_argument(
        "--feature_unique_count",
        type=int,
        default=157,
        help="Distinct feature ids per record before duplicate fill; controls post-Unique gather pressure.",
    )
    parser.add_argument(
        "--feature_lookup_unique",
        type=boolean_string,
        default=True,
        help="Deduplicate feature ids before partitioned gather, then restore dense order.",
    )
    parser.add_argument(
        "--feature_table_trainable",
        type=boolean_string,
        default=False,
        help="Keep false for large benchmark tables to avoid optimizer slots on embedding shards.",
    )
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
        lambda: synthetic_records(
            args.synthetic_records,
            args.feature_count,
            args.seq_length,
            args.scenario_count,
            args.seed,
            args.feature_bucket_size,
            args.feature_partitions,
            args.feature_partition_skew,
            args.feature_unique_count,
        ),
        output_types=(tf.string, tf.float32),
        output_shapes=((), (2,)),
    )
    dataset = dataset.repeat().batch(args.batch_size)
    model_input, labels = dataset.make_one_shot_iterator().get_next()
    logits, _ = build_model(model_input, args, reuse=False)
    loss = tf.losses.sigmoid_cross_entropy(labels, logits)
    train_op = tf.train.AdamOptimizer(args.learning_rate).minimize(loss)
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
    _, export_output = build_model(export_input, args, reuse=False)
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
