"""
Merge shipped units into VG_Sales_All.csv.

The two CSVs share a name column, but names may repeat. We assume the order of
repeated names matches between files, so we map each normalized name to a queue
of shipped values and pop one value per appearance in VG_Sales_All.csv.

Output:
    VG_Sales_All_with_shipped.csv (written to the same directory)
"""

from collections import defaultdict, deque
from pathlib import Path
import pandas as pd


def normalize(name: object) -> str:
    """Normalize a game name for matching."""
    return str(name).strip().lower()


def main() -> None:
    # ======================
    # Path configuration
    # ======================
    base = Path(__file__).resolve().parent
    vg_path = base / "VG_Sales_All.csv"
    shipped_path = base / "games_total_shipped_full.csv"
    out_path = base / "VG_Sales_All_with_shipped.csv"

    # ======================
    # Load data
    # ======================
    vg = pd.read_csv(vg_path)
    shipped = pd.read_csv(shipped_path)

    vg["__norm_name"] = vg["Name"].map(normalize)
    shipped["__norm_name"] = shipped["name"].map(normalize)

    # ======================
    # Build lookup queues
    # ======================
    shipped_lookup: dict[str, deque] = defaultdict(deque)

    for _, row in shipped.iterrows():
        shipped_lookup[row["__norm_name"]].append(
            row["total_shipped_units"]
        )

    # ======================
    # Matching logic
    # ======================
    def consume_shipped(norm_name: str):
        q = shipped_lookup.get(norm_name)
        if q:
            return q.popleft()
        return pd.NA

    vg["Total_Shipped_Units"] = vg["__norm_name"].map(consume_shipped)

    # ======================
    # Cleaning & filtering
    # ======================
    missing_target = int(vg["Total_Shipped_Units"].isna().sum())
    leftover_source = sum(len(q) for q in shipped_lookup.values())

    before_drop = len(vg)

    vg = vg[vg["Total_Shipped_Units"].notna()].copy()
    vg = vg[vg["Total_Shipped_Units"] != 0]

    drop_cols = ["__norm_name"]
    if "Rank" in vg.columns:
        drop_cols.append("Rank")

    vg.drop(columns=drop_cols, inplace=True, errors="ignore")

    # ======================
    # Save result
    # ======================
    vg.to_csv(out_path, index=False)

    print(f"Merged shipped units into VG_Sales_All.csv -> {out_path.name}")
    print(f"Rows before drop: {before_drop}, after drop: {len(vg)}")
    print(f"Missing shipped values removed: {missing_target}")
    print(f"Leftover shipped entries not used: {leftover_source}")


if __name__ == "__main__":
    main()
