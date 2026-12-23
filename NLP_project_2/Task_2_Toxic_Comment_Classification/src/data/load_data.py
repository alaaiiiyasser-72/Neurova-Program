import pandas as pd
from pathlib import Path


def load_data(file_name="train.csv"):
    project_root = Path(__file__).resolve().parents[2]
    file_path = project_root / "data" / "raw" / file_name

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    print(f"Data loaded successfully!")
    print(f"Shape: {df.shape}")

    return df