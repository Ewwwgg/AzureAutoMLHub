"""Export the exact local train/test split as two Azure MLTable folders."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sklearn.model_selection import train_test_split
from training.iris.train import FEATURES, SEED, read_data

MLTABLE = """type: mltable
paths:
  - file: ./iris.csv
transformations:
  - read_delimited:
      delimiter: ','
      header: all_files_same_headers
      infer_column_types: true
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    output = parser.parse_args().destination
    x, y, *_ = read_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED, stratify=y
    )
    for name, values, labels in (("train", x_train, y_train), ("test", x_test, y_test)):
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "MLTable").write_text(MLTABLE, encoding="utf-8")
        with (folder / "iris.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([*FEATURES, "species"])
            writer.writerows([*sample, label] for sample, label in zip(values, labels))
        print(f"{name}: {len(labels)} rows")

if __name__ == "__main__":
    main()
