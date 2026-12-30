"""Command line interface. Exit 0=success, 1=quality gate failed, 2=input error."""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

from .core import DataError, compare_predictions, evaluate, load_json


def threshold(value: str) -> tuple[str, float]:
    try:
        name, raw = value.split("=", 1)
        number = float(raw)
        if not 0 <= number <= 1 or not name:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use METRIC=NUMBER (0..1)") from exc
    return name, number


def positive_int(value: str) -> int:
    try:
        number = int(value)
        if number < 1:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    return number


def write_report(path: str, output: str, input_paths: list[str]) -> None:
    """Write a complete report atomically without replacing any benchmark input."""
    destination = Path(path)
    if destination.is_symlink():
        raise DataError("output must not be a symbolic link")
    resolved = destination.resolve()
    for source in map(Path, input_paths):
        if resolved == source.resolve() or (
            destination.exists() and source.exists() and destination.samefile(source)
        ):
            raise DataError("output must not overwrite any input file")
    if destination.exists() and not stat.S_ISREG(destination.stat().st_mode):
        raise DataError("output must be a regular file")

    temporary = None
    try:
        # A temporary file in the same directory keeps the replacement on one filesystem.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=f".{destination.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(output)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True, help="Corpus JSON array")
    parser.add_argument("--cases", required=True, help="Gold benchmark JSON array")
    parser.add_argument("--predictions", required=True, help="System output JSON array")
    parser.add_argument("--baseline-predictions", help="Optional comparison system output JSON array")
    parser.add_argument("--k", type=positive_int, default=5)
    parser.add_argument("--output", help="Write the JSON report to this path, otherwise stdout")
    parser.add_argument("--min", action="append", type=threshold, default=[], metavar="METRIC=VALUE",
                        help="Lower bound; repeat for multiple metrics")
    parser.add_argument("--max", action="append", type=threshold, default=[], metavar="METRIC=VALUE",
                        help="Upper bound; repeat for multiple metrics")
    args = parser.parse_args(argv)
    try:
        docs, cases, predictions = (load_json(path) for path in (args.docs, args.cases, args.predictions))
        report = (compare_predictions(docs, cases, predictions, load_json(args.baseline_predictions), args.k)
                  if args.baseline_predictions else evaluate(docs, cases, predictions, args.k))
        failures = []
        minimums, maximums = {}, {}
        for kind, specified, bounds in (("minimum", args.min, minimums),
                                        ("maximum", args.max, maximums)):
            for name, value in specified:
                if name not in report["metrics"]:
                    raise DataError(f"unknown metric {name!r}")
                if name in bounds:
                    raise DataError(f"duplicate gate {name!r} ({kind})")
                bounds[name] = value
        for name in minimums.keys() & maximums.keys():
            if minimums[name] > maximums[name]:
                raise DataError(f"inconsistent gate bounds for {name!r}: minimum exceeds maximum")
        for kind, bounds in (("minimum", minimums), ("maximum", maximums)):
            for name, value in bounds.items():
                actual = report["metrics"][name]
                if actual is None or (actual < value if kind == "minimum" else actual > value):
                    failures.append({"metric": name, kind: value, "actual": actual})
        report["quality_gates"] = {
            "minimums": minimums, "maximums": maximums,
            "failures": failures, "passed": not failures,
        }
        output = json.dumps(report, indent=2) + "\n"
        if args.output:
            input_paths = [args.docs, args.cases, args.predictions]
            if args.baseline_predictions:
                input_paths.append(args.baseline_predictions)
            write_report(args.output, output, input_paths)
        else:
            print(output, end="")
        return 1 if failures else 0
    except (DataError, OSError, UnicodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
