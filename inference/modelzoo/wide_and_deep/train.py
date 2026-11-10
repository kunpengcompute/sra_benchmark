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


def synthetic_records(num_records, trival_count, wide_count, plain_count, seed):
    rng = random.Random(seed)
    for _ in range(num_records):
        trival_ids = [rng.randint(1, 10 ** 9) for _ in range(trival_count)]
        wide_ids = [rng.randint(1, 10 ** 9) for _ in range(wide_count)]
        plain_ids = [rng.randint(1, 10 ** 6) for _ in range(plain_count)]
        global_value = rng.random()
        score = (
            sum(trival_ids[:4]) * 0.000001
            + sum(wide_ids[:4]) * 0.000002
            + sum(plain_ids) * 0.00001
            + global_value
        )
        label = 1.0 if (score % 1.0) > 0.5 else 0.0
        model_input = "g={:.6f};t={};w={};p={}".format(
            global_value,
            ",".join(str(v) for v in trival_ids),
            ",".join(str(v) for v in wide_ids),
            ",".join(str(v) for v in plain_ids),
        )
        yield model_input.encode("utf-8"), label


def parse_ids(field, prefix, bucket_size, slot_count):
    field = tf.regex_replace(field, "^{}=".format(prefix), "")
    pieces = tf.string_split(field, delimiter=",")
    values = tf.string_to_number(pieces.values, out_type=tf.int64)
    values = tf.math.floormod(values, tf.constant(bucket_size, dtype=tf.int64))
    dense_shape = tf.stack(
        [
            pieces.dense_shape[0],
            tf.constant(slot_count, dtype=tf.int64),
        ]
    )
    return tf.SparseTensor(
        indices=pieces.indices,
        values=values,
        dense_shape=dense_shape,
    )


def parse_model_input(model_input, args):
    parts = tf.string_split(model_input, delimiter=";")
    dense_parts = tf.sparse_tensor_to_dense(parts, default_value="")
    dense_parts.set_shape([None, 4])

    global_value = tf.regex_replace(dense_parts[:, 0], "^g=", "")
    global_value = tf.string_to_number(global_value, out_type=tf.float32)
    global_value = tf.reshape(global_value, [-1, 1])

    trival_ids = parse_ids(
        dense_parts[:, 1], "t", args.deep_bucket_size, args.deep_slot_count
    )
    wide_ids = parse_ids(
        dense_parts[:, 2], "w", args.wide_bucket_size, args.wide_slot_count
    )
    plain_ids = parse_ids(
        dense_parts[:, 3], "p", args.plain_bucket_size, args.plain_count
    )
    return trival_ids, wide_ids, plain_ids, global_value


def dense_to_sparse(inputs, name):
    with tf.name_scope(name):
        zeros = tf.zeros_like(inputs)
        indices = tf.where(tf.not_equal(inputs, zeros), name="Where")
        values = tf.gather_nd(inputs, indices, name="GatherNd")
        dense_shape = tf.cast(tf.shape(inputs), tf.int64, name="Shape")
        return tf.SparseTensor(indices=indices, values=values, dense_shape=dense_shape)


def slot_embedding_lookup_sparse(embedding, ids, slot_count, embedding_dim, name):
    with tf.name_scope(name):
        batch_size = ids.dense_shape[0]
        flat_rows = ids.indices[:, 0] * tf.cast(
            slot_count, ids.indices.dtype
        ) + ids.indices[:, 1]
        flat_indices = tf.stack(
            [flat_rows, tf.zeros_like(flat_rows)],
            axis=1,
            name="flat_indices",
        )

        sentinel_index = tf.reshape(
            batch_size * tf.cast(slot_count, tf.int64),
            [1, 1],
        )
        flat_indices = tf.concat(
            [
                flat_indices,
                tf.concat(
                    [sentinel_index, tf.zeros([1, 1], dtype=tf.int64)], axis=1
                ),
            ],
            axis=0,
        )
        flat_values = tf.concat(
            [ids.values, tf.constant([0], dtype=tf.int64)],
            axis=0,
        )
        flat_ids = tf.SparseTensor(
            indices=flat_indices,
            values=flat_values,
            dense_shape=tf.stack(
                [
                    batch_size * tf.cast(slot_count, tf.int64) + 1,
                    tf.constant(1, dtype=tf.int64),
                ]
            ),
        )

        slot_embeddings = tf.nn.embedding_lookup_sparse(
            embedding, flat_ids, None, combiner="mean"
        )
        slot_embeddings = slot_embeddings[:-1]
        slot_embeddings.set_shape([None, embedding_dim])
        sparse_embeddings = dense_to_sparse(
            slot_embeddings, "dense_to_sparse"
        )
        reshaped = tf.sparse_reshape(
            sparse_embeddings,
            tf.stack(
                [
                    batch_size,
                    tf.constant(slot_count * embedding_dim, dtype=tf.int64),
                ]
            ),
            name="reshape",
        )
        return reshaped


def add_v2(lhs, rhs, name):
    with tf.name_scope(name):
        return lhs + rhs


def batch_norm_variable(inputs, name, training):
    del training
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


def dense_addv2(inputs, units, name):
    with tf.variable_scope(name):
        input_dim = inputs.get_shape().as_list()[-1]
        if input_dim is None:
            raise ValueError("Dense layer requires a known last dimension.")
        kernel = tf.get_variable(
            "kernel",
            shape=[input_dim, units],
            initializer=tf.glorot_uniform_initializer(),
        )
        bias = tf.get_variable("bias", shape=[units], initializer=tf.zeros_initializer())
        net = tf.matmul(inputs, kernel, name="MatMul")
        return add_v2(net, bias, "add")


def sparse_dense_bn_relu(inputs, units, name, training, input_dim=None):
    with tf.variable_scope(name):
        if input_dim is None:
            input_dim = inputs.get_shape().as_list()[-1]
        if input_dim is None:
            raise ValueError("Sparse MLP layer requires a known last dimension.")
        sparse_inputs = (
            inputs
            if isinstance(inputs, tf.SparseTensor)
            else dense_to_sparse(inputs, "dense_to_sparse")
        )
        kernel = tf.get_variable(
            "w",
            shape=[input_dim, units],
            initializer=tf.glorot_uniform_initializer(),
        )
        bias = tf.get_variable(
            "b",
            shape=[units],
            initializer=tf.zeros_initializer(),
        )
        net = tf.sparse_tensor_dense_matmul(
            sparse_inputs,
            kernel,
            name="SparseTensorDenseMatMul",
        )
        net = add_v2(net, bias, "add")
        net.set_shape([None, units])
        net = batch_norm_variable(net, "bn", training)
        return tf.nn.relu(net, name="relu")


def dense_bn_relu(inputs, units, name, training):
    with tf.variable_scope(name):
        net = dense_addv2(inputs, units, "dense")
        net = batch_norm_variable(net, "bn", training)
        return tf.nn.relu(net, name="relu")


def cross_layer(x0, xl, layer_id):
    dim = xl.get_shape().as_list()[-1]
    with tf.variable_scope("cross_{}".format(layer_id)):
        w = tf.get_variable(
            "w",
            shape=[dim, 1],
            initializer=tf.glorot_uniform_initializer(),
        )
        b = tf.get_variable(
            "b",
            shape=[dim],
            initializer=tf.zeros_initializer(),
        )
        batch = tf.shape(xl)[0]
        xl_3d = tf.expand_dims(xl, axis=1)
        w_3d = tf.tile(tf.expand_dims(w, axis=0), [batch, 1, 1])
        xw = tf.matmul(xl_3d, w_3d, name="MatMul")
        xw = tf.reshape(xw, [-1, 1])
        return x0 * xw + b + xl


def build_model(model_input, args, training, reuse):
    with tf.variable_scope("version_b_wide_and_deep", reuse=reuse):
        trival_ids, wide_ids, plain_ids, global_value = parse_model_input(
            model_input, args
        )

        deep_embedding = tf.get_variable(
            "deep_embedding_lookup_table",
            shape=[args.deep_bucket_size, args.deep_embedding_dim],
            initializer=tf.random_uniform_initializer(-0.01, 0.01),
        )
        wide_embedding = tf.get_variable(
            "wide_embedding_lookup_table",
            shape=[args.wide_bucket_size, args.wide_embedding_dim],
            initializer=tf.random_uniform_initializer(-0.01, 0.01),
        )
        plain_embedding = tf.get_variable(
            "plain_embedding_lookup_table",
            shape=[args.plain_bucket_size, args.plain_embedding_dim],
            initializer=tf.random_uniform_initializer(-0.01, 0.01),
        )

        with tf.variable_scope("deep"):
            deep = slot_embedding_lookup_sparse(
                deep_embedding,
                trival_ids,
                args.deep_slot_count,
                args.deep_embedding_dim,
                "sparse_embedding_table_lookup",
            )
            for i, units in enumerate(args.deep_hidden_units):
                if i == 0:
                    deep = sparse_dense_bn_relu(
                        deep,
                        units,
                        "dense_{}".format(i),
                        training,
                        input_dim=args.deep_mlp_input_dim,
                    )
                else:
                    deep = dense_bn_relu(
                        deep, units, "dense_{}".format(i), training
                    )

        with tf.variable_scope("wide"):
            wide = slot_embedding_lookup_sparse(
                wide_embedding,
                wide_ids,
                args.wide_slot_count,
                args.wide_embedding_dim,
                "sparse_embedding_table_lookup",
            )
            wide = tf.sparse_tensor_to_dense(wide, default_value=0.0)
            wide.set_shape([None, args.wide_mlp_input_dim])

        with tf.variable_scope("cross"):
            cross = wide
            for i in range(args.cross_layers):
                cross = cross_layer(wide, cross, i)

        with tf.variable_scope("wide_mlp"):
            wide_mlp = cross
            for i, units in enumerate(args.wide_hidden_units):
                layer_fn = sparse_dense_bn_relu if i == 0 else dense_bn_relu
                wide_mlp = layer_fn(
                    wide_mlp, units, "dense_{}".format(i), training
                )

        with tf.variable_scope("plain"):
            plain = tf.nn.embedding_lookup_sparse(
                plain_embedding, plain_ids, None, combiner="mean"
            )
            plain_logit = dense_addv2(plain, 1, "plain_layer")

        with tf.variable_scope("global"):
            global_logit = dense_addv2(global_value, 1, "global_layer")

        with tf.variable_scope("final"):
            fused = tf.concat([wide_mlp, deep], axis=1, name="concat")
            final_logit = dense_addv2(fused, 1, "final_layer")

        logits = tf.add_n([final_logit, plain_logit, global_logit], name="logits")
        score = tf.sigmoid(logits, name="score")
        return logits, score


def get_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./result/version_b")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--synthetic_records", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--trival_count", type=int, default=139)
    parser.add_argument("--wide_count", type=int, default=41)
    parser.add_argument("--plain_count", type=int, default=8)
    parser.add_argument("--deep_bucket_size", type=int, default=50000)
    parser.add_argument("--wide_bucket_size", type=int, default=50000)
    parser.add_argument("--plain_bucket_size", type=int, default=262145)
    parser.add_argument("--deep_embedding_dim", type=int, default=12)
    parser.add_argument("--deep_mlp_input_dim", type=int, default=1668)
    parser.add_argument("--deep_slot_count", type=int, default=139)
    parser.add_argument("--wide_embedding_dim", type=int, default=12)
    parser.add_argument("--wide_mlp_input_dim", type=int, default=492)
    parser.add_argument("--wide_slot_count", type=int, default=41)
    parser.add_argument("--plain_embedding_dim", type=int, default=5)
    parser.add_argument("--cross_layers", type=int, default=3)
    parser.add_argument(
        "--deep_hidden_units",
        type=lambda s: [int(v) for v in s.split(",") if v],
        default=[400, 400, 400],
    )
    parser.add_argument(
        "--wide_hidden_units",
        type=lambda s: [int(v) for v in s.split(",") if v],
        default=[400, 400, 400],
    )
    parser.add_argument("--clean_output", type=boolean_string, default=True)
    return parser


def main():
    args = get_arg_parser().parse_args()
    if args.deep_slot_count * args.deep_embedding_dim != args.deep_mlp_input_dim:
        raise ValueError(
            "deep_slot_count * deep_embedding_dim must equal deep_mlp_input_dim."
        )
    if args.wide_slot_count * args.wide_embedding_dim != args.wide_mlp_input_dim:
        raise ValueError(
            "wide_slot_count * wide_embedding_dim must equal wide_mlp_input_dim."
        )
    if args.trival_count > args.deep_slot_count:
        raise ValueError("trival_count must not exceed deep_slot_count.")
    if args.wide_count > args.wide_slot_count:
        raise ValueError("wide_count must not exceed wide_slot_count.")
    tf.set_random_seed(args.seed)

    if args.clean_output and os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    dataset = tf.data.Dataset.from_generator(
        lambda: synthetic_records(
            args.synthetic_records,
            args.trival_count,
            args.wide_count,
            args.plain_count,
            args.seed,
        ),
        output_types=(tf.string, tf.float32),
        output_shapes=(tf.TensorShape([]), tf.TensorShape([])),
    )
    dataset = dataset.repeat().batch(args.batch_size).prefetch(2)
    model_input, labels = dataset.make_one_shot_iterator().get_next()
    labels = tf.reshape(labels, [-1, 1])

    logits, score = build_model(model_input, args, training=True, reuse=False)
    loss = tf.losses.sigmoid_cross_entropy(labels, logits)

    update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
    with tf.control_dependencies(update_ops):
        train_op = tf.train.AdamOptimizer(args.learning_rate).minimize(loss)

    init_op = tf.global_variables_initializer()
    checkpoint_dir = os.path.join(args.output_dir, "checkpoint")
    checkpoint_path = os.path.join(checkpoint_dir, "model.ckpt")
    export_dir = os.path.join(args.output_dir, "saved_model", "1")
    saver = tf.train.Saver()

    with tf.Session() as sess:
        sess.run(init_op)
        for step in range(1, args.steps + 1):
            loss_value, _ = sess.run([loss, train_op])
            if step == 1 or step % 20 == 0 or step == args.steps:
                print("step={} loss={:.6f}".format(step, loss_value))
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        saver.save(sess, checkpoint_path)

    tf.reset_default_graph()
    export_input = tf.placeholder(tf.string, shape=[None], name="model_input")
    _, export_score = build_model(export_input, args, training=False, reuse=False)
    export_saver = tf.train.Saver()

    with tf.Session() as sess:
        export_saver.restore(sess, checkpoint_path)
        if os.path.exists(export_dir):
            shutil.rmtree(export_dir)
        tf.saved_model.simple_save(
            sess,
            export_dir,
            inputs={"model_input": export_input},
            outputs={"score": export_score},
        )
        print("SavedModel exported to {}".format(export_dir))


if __name__ == "__main__":
    main()
