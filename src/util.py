import os
from typing import Dict, List
import pandas as pd
from rich.console import Console

console = Console(force_terminal=True)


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


def load_df(filepath: str) -> pd.DataFrame:
    """Load a JSON file as DataFrame, return empty DataFrame if missing."""
    if not os.path.exists(filepath):
        console.print(f"[yellow]Warning: {filepath} not found[/yellow]")
        return pd.DataFrame()
    return pd.read_json(filepath)


def load_dataset(dataset: str, num_rows: int) -> pd.DataFrame:
    """Load dataset as DataFrame"""
    if dataset == "cidar":
        return pd.read_json("data/CIDAR.json").head(num_rows)
    elif dataset == "gsm8k":
        import datasets

        ds = datasets.load_dataset("openai/gsm8k", "main", split="train")
        return ds.to_pandas().head(num_rows)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
