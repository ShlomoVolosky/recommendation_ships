import argparse
from pathlib import Path

import pandas as pd

from reco.cleaning import clean_and_engineer
from reco.config import load_config


def _read_input(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _write_output(df: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported output type: {path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and feature engineer shipment data.")
    parser.add_argument("--input", required=True, help="Input CSV/XLSX path")
    parser.add_argument("--output", required=True, help="Output CSV/Parquet path")
    parser.add_argument("--config", default=None, help="Path to config.json")
    args = parser.parse_args()

    config = load_config(args.config)
    input_path = Path(args.input)
    output_path = Path(args.output)

    df = _read_input(input_path)
    cleaned = clean_and_engineer(df, config.cleaning)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_output(cleaned, output_path)


if __name__ == "__main__":
    main()
