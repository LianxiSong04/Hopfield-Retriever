from __future__ import annotations

from pathlib import Path

import pandas as pd


def merge_csv(path: str | Path, rows: list[dict], keys: tuple[str, ...] = ("dataset", "model")) -> pd.DataFrame:
    """Merge new rows into a CSV, replacing earlier rows that share the same key values.

    Rows in the existing file that lack a key column are assigned the new rows' value for it,
    which keeps files written before that column existed usable.
    """
    path = Path(path)
    new = pd.DataFrame(rows)
    if path.exists() and not new.empty:
        old = pd.read_csv(path)
        for key in keys:
            if key not in old.columns:
                old[key] = new[key].iloc[0]
        new_keys = set(map(tuple, new[list(keys)].astype(str).values))
        old = old[~old[list(keys)].astype(str).apply(tuple, axis=1).isin(new_keys)]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new
