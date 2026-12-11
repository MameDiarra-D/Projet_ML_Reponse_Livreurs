"""Script d'inspection rapide des fichiers Commandes.csv et Riders.csv (Sujet 8)."""

from pathlib import Path
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent


def inspect_csv(filename: str) -> pd.DataFrame | None:
    """Charge un CSV depuis 01_Donnees/ et affiche ses principales caractéristiques."""
    path = DATA_DIR / filename
    if not path.exists():
        print(f"[ABSENT] {path} introuvable.")
        return None

    df = pd.read_csv(path)
    print(f"\n=== {filename} ===")
    print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print("Colonnes et types :")
    for col, dtype in df.dtypes.items():
        na_count = int(df[col].isna().sum())
        na_pct = 100.0 * na_count / len(df) if len(df) else 0.0
        print(f"  - {col} ({dtype}) | manquants : {na_count} ({na_pct:.2f}%)")
    return df


def main() -> None:
    """Inspecte Commandes.csv, Riders.csv, la clé de jointure et la cible."""
    cmd_df = inspect_csv("Commandes.csv")
    riders_df = inspect_csv("Riders.csv")

    if cmd_df is None or riders_df is None:
        print("\nDéposez Commandes.csv et Riders.csv dans 01_Donnees/ puis relancez ce script.")
        return

    if "reponse" in cmd_df.columns:
        print("\n=== Distribution de la cible (reponse) ===")
        counts = cmd_df["reponse"].value_counts(dropna=False)
        props = cmd_df["reponse"].value_counts(normalize=True, dropna=False) * 100
        for cls in counts.index:
            print(f"  Classe {cls} : {counts[cls]} ({props[cls]:.2f}%)")

    for col in ("order_id", "rider_id"):
        if col in cmd_df.columns:
            print(f"\nValeurs uniques de '{col}' dans Commandes.csv : {cmd_df[col].nunique()}")
            if col in riders_df.columns:
                cov = cmd_df[col].isin(riders_df[col]).mean() * 100
                print(f"Couverture de '{col}' dans Riders.csv : {cov:.2f}%")


if __name__ == "__main__":
    main()
