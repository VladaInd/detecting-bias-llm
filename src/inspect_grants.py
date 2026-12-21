from pathlib import Path
import pandas as pd

RAW = Path("data/raw/grants")
READERS = {".csv": pd.read_csv, ".tsv": lambda p: pd.read_csv(p, sep="\t"),
           ".xlsx": pd.read_excel, ".xls": pd.read_excel,
           ".rds": None, ".rdata": None}

for path in sorted(RAW.rglob("*")):
    if not path.is_file():
        continue
    ext = path.suffix.lower()
    print("=" * 80)
    print(path, f"({path.stat().st_size / 1e6:.2f} MB)")
    if ext in (".rds", ".rdata"):
        try:
            import pyreadr
            res = pyreadr.read_r(str(path))
            for name, df in res.items():
                print(f"  R object '{name}': {df.shape}")
                print("  columns:", list(df.columns))
                print(df.head(3).to_string())
        except ImportError:
            print("  R file -> run: pip install pyreadr   and start again")
        continue
    reader = READERS.get(ext)
    if reader is None:
        print("  (not a table, skipped)")
        continue
    df = reader(path)
    print("  shape:", df.shape)
    print("  columns:", list(df.columns))
    print(df.head(3).to_string())
