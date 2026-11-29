import argparse
from decimal import Decimal, InvalidOperation
import os
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def table_value(text):
    try:
        return Decimal(text)
    except InvalidOperation:
        return text


def compare_tables(output, table_numbers):
    import common as model

    differences = []
    for number in table_numbers:
        name = f"table{number}.csv"
        produced = model.read_csv(output / name)
        shown = model.read_csv(model.REFERENCE / name)
        for index, (actual, expected) in enumerate(
            zip(produced, shown, strict=True), 1
        ):
            assert tuple(actual) == tuple(expected), name
            for key in expected:
                if table_value(actual[key]) != table_value(expected[key]):
                    differences.append((name, index, key, actual[key], expected[key]))
    return differences


def main(experiment=None, run=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archived",
        action="store_true",
        help="Check the stored fields and render the paper figures.",
    )
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(BUILD / "matplotlib"))
    sys.set_int_max_str_digits(0)
    output = BUILD / ("archived" if args.archived else "recomputed")
    output.mkdir(parents=True, exist_ok=True)

    tables = {1: (1,), 2: (2, 3, 4), 3: (5,), 4: (6,)}
    figures = {
        1: ("fig1a.pdf", "fig1b.pdf", "fig2.pdf"),
        2: (),
        3: (),
        4: ("fig3a.pdf", "fig3b.pdf"),
    }
    if experiment is None:
        import ex1, ex2, ex3, ex4

        experiments = [(1, ex1.run), (2, ex2.run), (3, ex3.run), (4, ex4.run)]
    else:
        experiments = [(experiment, run)]

    with threadpool_limits(limits=1):
        for number, run_experiment in experiments:
            run_experiment(output, args.archived)

    differences = []
    for number, _ in experiments:
        differences.extend(compare_tables(output, tables[number]))
        for name in figures[number]:
            assert (output / name).is_file(), name
    if differences:
        for note in differences:
            print(*note, sep=" | ")
        raise SystemExit(
            "The listed cells differ from the paper at its displayed precision."
        )
    numbers = ", ".join(str(n) for number, _ in experiments for n in tables[number])
    count = sum(len(figures[number]) for number, _ in experiments)
    print(
        f"Tables checked at the paper's displayed precision: {numbers}. PDF files generated: {count}."
    )


if __name__ == "__main__":
    main()
