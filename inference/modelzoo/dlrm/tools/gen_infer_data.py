#!/usr/bin/env python3
import argparse
import os
import random


CONTINUOUS_RANGES = [
    (0, 1539),
    (-3, 22066),
    (0, 65535),
    (0, 561),
    (0, 2655388),
    (0, 233523),
    (0, 26279),
    (0, 5106),
    (0, 24376),
    (0, 9),
    (0, 181),
    (0, 1807),
    (0, 6879),
]

CATEGORICAL_COUNT = 26


def build_record(rng):
    # One Criteo CSV row: clicked,I1..I13,C1..C26. The serving graph parses the
    # same 40-column layout with decode_csv and drops the label.
    fields = [str(rng.randint(0, 1))]
    for low, high in CONTINUOUS_RANGES:
        fields.append(str(rng.randint(low, high)))
    for _ in range(CATEGORICAL_COUNT):
        # Criteo categorical features are 32-bit hashed values in hex form.
        fields.append("{:08x}".format(rng.getrandbits(32)))
    return ",".join(fields)


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic inference inputs for the DLRM SavedModel."
    )
    parser.add_argument("--output", default="./result/dlrm_infer.tsv")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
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
            out.write("{}\t{}\n".format(i, build_record(rng)))


if __name__ == "__main__":
    main()
