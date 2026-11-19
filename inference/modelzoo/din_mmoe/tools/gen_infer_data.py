import argparse
import os
import random


def parse_partition_skew(spec, partitions):
    weights = [0.0] * partitions
    other_weight = None
    if not spec:
        return [1.0 / partitions] * partitions
    for item in spec.split(","):
        if not item:
            continue
        key, value = item.split(":", 1)
        key = key.strip().lower()
        weight = float(value)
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


def build_record(
    rng,
    feature_count,
    seq_length,
    scenario_count,
    feature_bucket_size,
    feature_partitions,
    feature_partition_skew,
    feature_unique_count,
):
    skew_weights = parse_partition_skew(feature_partition_skew, feature_partitions)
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
    return "f={};s={};n={};c={}".format(
        ",".join(str(v) for v in feature_ids),
        ",".join(str(v) for v in seq_ids),
        ",".join(str(v) for v in noware_ids),
        ",".join(str(v) for v in scenario_ids),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./result/version_a_infer.tsv")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--feature_count", type=int, default=157)
    parser.add_argument("--seq_length", type=int, default=16)
    parser.add_argument("--scenario_count", type=int, default=3)
    parser.add_argument("--feature_bucket_size", type=int, default=600000)
    parser.add_argument("--feature_partitions", type=int, default=12)
    parser.add_argument(
        "--feature_partition_skew",
        default="9:0.50,8:0.30,other:0.20",
        help="Residue distribution for feature ids, e.g. 9:0.50,8:0.30,other:0.20.",
    )
    parser.add_argument(
        "--feature_unique_count",
        type=int,
        default=157,
        help="Distinct feature ids per sample before duplicate fill.",
    )
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    output_dir = os.path.dirname(os.path.abspath(args.output))
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    with open(args.output, "w") as out:
        if args.header:
            out.write("id\tmodel_input\n")
        for i in range(args.num_samples):
            out.write(
                "{}\t{}\n".format(
                    i,
                    build_record(
                        rng,
                        args.feature_count,
                        args.seq_length,
                        args.scenario_count,
                        args.feature_bucket_size,
                        args.feature_partitions,
                        args.feature_partition_skew,
                        args.feature_unique_count,
                    ),
                )
            )


if __name__ == "__main__":
    main()
