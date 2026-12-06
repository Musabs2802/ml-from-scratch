"""Download the raw datasets from the UCI Machine Learning Repository and write clean CSVs.

The cleaned CSVs are already committed in this folder, so you only need this script
if you want to rebuild them from the original sources:

    python data/download_data.py

Only the Python standard library is used. Raw downloads go to ``data/raw/``
(git-ignored); cleaned files are written next to this script.
"""

from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"

UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases"
SOURCES = {
    "iris": f"{UCI}/iris/iris.data",
    "wine": f"{UCI}/wine/wine.data",
    "breast_cancer": f"{UCI}/breast-cancer-wisconsin/wdbc.data",
    "auto_mpg": f"{UCI}/auto-mpg/auto-mpg.data",
    "wine_quality_red": f"{UCI}/wine-quality/winequality-red.csv",
    "sms_spam": f"{UCI}/00228/smsspamcollection.zip",
}


def fetch(name: str) -> bytes:
    """Download a raw file once and cache it in data/raw/."""
    RAW_DIR.mkdir(exist_ok=True)
    url = SOURCES[name]
    target = RAW_DIR / url.rsplit("/", 1)[-1]
    if not target.exists():
        print(f"  downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            target.write_bytes(response.read())
    return target.read_bytes()


def write_csv(filename: str, header: list[str], rows: list[list]) -> None:
    path = DATA_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"  wrote {path.name}: {len(rows)} rows x {len(header)} columns")


def build_iris() -> None:
    header = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
    rows = []
    for line in fetch("iris").decode().splitlines():
        parts = line.strip().split(",")
        if len(parts) != 5:
            continue
        rows.append(parts[:4] + [parts[4].replace("Iris-", "")])
    write_csv("iris.csv", header, rows)


def build_wine() -> None:
    header = [
        "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
        "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
        "color_intensity", "hue", "od280_od315_of_diluted_wines", "proline", "cultivar",
    ]
    rows = []
    for line in fetch("wine").decode().splitlines():
        parts = line.strip().split(",")
        if len(parts) != 14:
            continue
        # The first column is the class (1, 2, 3): move it to the end as the target.
        rows.append(parts[1:] + [parts[0]])
    write_csv("wine.csv", header, rows)


def build_breast_cancer() -> None:
    stats = ["mean", "se", "worst"]
    base = [
        "radius", "texture", "perimeter", "area", "smoothness", "compactness",
        "concavity", "concave_points", "symmetry", "fractal_dimension",
    ]
    features = [f"{b}_{s}" for s in stats for b in base]
    header = features + ["diagnosis"]
    rows = []
    for line in fetch("breast_cancer").decode().splitlines():
        parts = line.strip().split(",")
        if len(parts) != 32:
            continue
        # parts[0] is a patient id (dropped), parts[1] is M (malignant) / B (benign).
        rows.append(parts[2:] + [parts[1]])
    write_csv("breast_cancer.csv", header, rows)


def build_auto_mpg() -> None:
    header = [
        "cylinders", "displacement", "horsepower", "weight", "acceleration",
        "model_year", "origin", "car_name", "mpg",
    ]
    rows, dropped = [], 0
    for line in fetch("auto_mpg").decode().splitlines():
        if not line.strip():
            continue
        numeric, name = line.split("\t")
        values = numeric.split()
        if "?" in values:  # 6 cars have an unknown horsepower
            dropped += 1
            continue
        mpg, rest = values[0], values[1:]
        rows.append(rest + [name.strip().strip('"'), mpg])
    print(f"  auto_mpg: dropped {dropped} rows with missing horsepower")
    write_csv("auto_mpg.csv", header, rows)


def build_wine_quality_red() -> None:
    text = fetch("wine_quality_red").decode()
    reader = csv.reader(io.StringIO(text), delimiter=";")
    header = [h.strip().replace(" ", "_") for h in next(reader)]
    rows = [r for r in reader if r]
    write_csv("wine_quality_red.csv", header, rows)


def build_sms_spam() -> None:
    archive = zipfile.ZipFile(io.BytesIO(fetch("sms_spam")))
    text = archive.read("SMSSpamCollection").decode("utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        label, message = line.split("\t", 1)
        rows.append([message.strip(), label.strip()])
    write_csv("sms_spam.csv", ["message", "label"], rows)


def main() -> None:
    builders = [
        build_iris, build_wine, build_breast_cancer,
        build_auto_mpg, build_wine_quality_red, build_sms_spam,
    ]
    for build in builders:
        print(build.__name__.replace("build_", "") + ":")
        build()


if __name__ == "__main__":
    main()
