import argparse
import os
import random


FEATURE_KEYS = ["t", "q", "k", "n", "hc", "hs", "hn", "if", "ic", "ir", "de"]
MAIN_FEATURE_KEYS = set(["t"])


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
    if args.feature_bucket_size is not None:
        return args.feature_bucket_size
    if key in MAIN_FEATURE_KEYS:
        return args.main_feature_bucket_size
    return args.behavior_feature_bucket_size


def build_record(rng, args):
    fields = []
    widths = feature_widths(args)
    for key in FEATURE_KEYS:
        bucket_size = bucket_size_for_key(args, key)
        values = [rng.randint(1, bucket_size - 1) for _ in range(widths[key])]
        fields.append("{}={}".format(key, ",".join(str(v) for v in values)))
    return ";".join(fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./result/version_a_infer.tsv")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trival_count", type=int, default=240)
    parser.add_argument("--search_count", type=int, default=32)
    parser.add_argument("--click_count", type=int, default=32)
    parser.add_argument("--noware_count", type=int, default=32)
    parser.add_argument("--history_length", type=int, default=16)
    parser.add_argument("--iic_length", type=int, default=16)
    parser.add_argument("--feature_bucket_size", type=int, default=None)
    parser.add_argument("--main_feature_bucket_size", type=int, default=67108865)
    parser.add_argument("--behavior_feature_bucket_size", type=int, default=33554433)
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()

    output_dir = os.path.dirname(os.path.abspath(args.output))
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    rng = random.Random(args.seed)
    with open(args.output, "w") as out:
        if args.header:
            out.write("id\tmodel_input\n")
        for i in range(args.num_samples):
            out.write("{}\t{}\n".format(i, build_record(rng, args)))


if __name__ == "__main__":
    main()
