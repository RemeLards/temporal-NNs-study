"""Caminhos dos dados, num lugar só.

Todos são relativos à raiz do projeto, então os experimentos devem ser rodados de lá
(ex.: `uv run python -m experiments.make_labels`).
"""

from pathlib import Path

# CSV original: mini índice (WIN), candles de 1 minuto, 28/02/2020 a 06/07/2026
RAW_CSV = Path("data/raw/dataset_mini_bovespa/WINAN_M1_20200228_20260706_rows_871462.csv")

# Mesmo CSV com a coluna "label" (1 subiu, -1 desceu, 0 igual), gerado por experiments/make_labels.py
LABELS_CSV = Path("data/processed/mini_bovespa_labels.csv")
