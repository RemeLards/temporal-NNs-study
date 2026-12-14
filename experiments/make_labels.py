"""Gera o CSV com rótulos de direção (1 subiu, -1 desceu, 0 igual).

Lê o CSV original em data/raw/ e salva uma cópia com a coluna "label" em
data/processed/. Os experimentos de treino leem esse arquivo.

Uso (da raiz do projeto):
    uv run python -m experiments.make_labels
"""

import pandas as pd

from src.datasets.labels import add_direction_labels, count_labels
from src.utils.paths import LABELS_CSV, RAW_CSV


def main() -> None:
    # parse_dates transforma a coluna "datetime" de texto em data/hora
    df = pd.read_csv(RAW_CSV, parse_dates=["datetime"])
    df = add_direction_labels(df)

    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LABELS_CSV, index=False)

    # mostra as primeiras linhas para conferir os labels a olho
    print(df[["datetime", "close", "label"]].head(8).to_string(index=False))

    print("\ncontagem dos labels:")
    print(count_labels(df))

    print(f"\nsalvo em {LABELS_CSV}")


if __name__ == "__main__":
    main()
