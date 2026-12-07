"""Run the demo of every model (or only the ones you name).

    python run_demos.py                    # all demos (about 1 minute)
    python run_demos.py pca knn_classifier # selected demos
    python run_demos.py --list             # show the available names
"""

import argparse
import importlib
import time

DEMOS = [
    "linear_regression",
    "logistic_regression",
    "decision_tree_regressor",
    "decision_tree_classifier",
    "random_forest_regressor",
    "random_forest_classifier",
    "naive_bayes",
    "knn_regressor",
    "knn_classifier",
    "pca",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="demos to run (default: all)")
    parser.add_argument("--list", action="store_true", help="list the available demos")
    args = parser.parse_args()

    if args.list:
        print("\n".join(DEMOS))
        return
    unknown = [n for n in args.names if n not in DEMOS]
    if unknown:
        parser.error(f"unknown demo(s): {', '.join(unknown)}. Use --list to see the options.")

    timings = []
    for name in args.names or DEMOS:
        start = time.perf_counter()
        importlib.import_module(f"mlfromscratch.{name}.demo").main()
        timings.append((name, time.perf_counter() - start))

    print("\n" + "=" * 72 + "\nFinished\n" + "=" * 72)
    for name, seconds in timings:
        print(f"  {name:<28} {seconds:6.1f} s")


if __name__ == "__main__":
    main()
