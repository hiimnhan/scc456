import os
from typing import Dict, List
import pandas as pd


def save_to_json(filepath: str, new_records: List[Dict], append: bool = False) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    new_df = pd.DataFrame(new_records)
    if append:
        try:
            existing = pd.read_json(filepath)
            new_df = pd.concat([existing, new_df], ignore_index=True)
        except (FileNotFoundError, ValueError):
            pass
    new_df.to_json(filepath, orient="records", indent=2)
