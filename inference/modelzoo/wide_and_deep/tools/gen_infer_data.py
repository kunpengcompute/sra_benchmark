#!/usr/bin/env python3
import argparse
import gzip
import random
import sys


def positive_int(value):
    ivalue = int(value)
    if ivalue < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return ivalue


def build_record(rng, trival_count, wide_count, plain_count):
    trival_ids = [rng.randint(1, 10 ** 9) for _ in range(trival_count)]
    wide_ids = [rng.randint(1, 10 ** 9) for _ in range(wide_count)]
    plain_ids = [rng.randint(1, 10 ** 6) for _ in range(plain_count)]
    global_value = rng.random()
    return "g={:.6f};t={};w={};p={}".format(
        global_value,
        ",".join(str(v) for v in trival_ids),
        ",".join(str(v) for v in wide_ids),
        ",".join(str(v) for v in plain_ids),
    )


def open_output(path):
    if path == "-":
        return sys.stdout
    if path.endswith(".gz"):
        return gzip.open(path, "wt")
    return open(path, "w")


def write_jsonl(out, index, model_input):
    escaped = model_input.replace('\\', '\\\\').replace('"', '\\"')
    out.write('{{"id":{},"model_input":"{}"}}\n'.format(index, escaped))


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic inference inputs for train_version_b.py SavedModel."
    )
    parser.add_argument("--output", "-o", default="version_b_infer.tsv",
                        help="Output path. Use '-' for stdout. .gz enables gzip.")
    parser.add_argument("--num_samples", type=positive_int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trival_count", type=positive_int, default=49)
    parser.add_argument("--wide_count", type=positive_int, default=41)
    parser.add_argument("--plain_count", type=positive_int, default=8)
    parser.add_argument("--format", choices=["tsv", "raw", "jsonl"], default="tsv",
                        help="tsv: id<TAB>model_input; raw: model_input only; jsonl: {id, model_input}.")
    parser.add_argument("--header", action="store_true",
                        help="Write header for tsv output.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with open_output(args.output) as out:
        if args.format == "tsv" and args.header:
            out.write("id\tmodel_input\n")
        for i in range(args.num_samples):
            model_input = build_record(
                rng,
                args.trival_count,
                args.wide_count,
                args.plain_count,
            )
            if args.format == "raw":
                out.write(model_input + "\n")
            elif args.format == "jsonl":
                write_jsonl(out, i, model_input)
            else:
                out.write("{}\t{}\n".format(i, model_input))


if __name__ == "__main__":
    main()
