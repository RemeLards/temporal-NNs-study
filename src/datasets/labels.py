"""Rótulos de direção para a série de preços.

Para cada candle, compara o fechamento com o fechamento do candle anterior:
    label =  1  -> subiu
    label = -1  -> desceu
    label =  0  -> ficou igual

O primeiro candle de cada dia fica sem label (vazio), porque o "anterior"
seria o fechamento do dia passado, e o gap overnight não é um movimento
normal de 1 minuto.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LabelCounts:
    """Quantos candles caíram em cada label."""

    up: int  # label 1
    down: int  # label -1
    flat: int  # label 0
    missing: int  # sem label (1º candle do dia)

    def __str__(self) -> str:
        return (
            f"subiu (1):   {self.up:,}\n"
            f"desceu (-1): {self.down:,}\n"
            f"igual (0):   {self.flat:,}\n"
            f"sem label:   {self.missing:,}"
        )


def add_direction_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Devolve uma cópia de `df` com a coluna "label".

    `df` precisa ter as colunas "datetime" (datetime) e "close".
    """
    # garante a ordem no tempo, senão o "candle anterior" não faz sentido
    df = df.sort_values("datetime").reset_index(drop=True)

    # variação do fechamento em relação ao minuto anterior
    change = df["close"].diff()

    # sinal da variação: positivo -> 1, negativo -> -1, zero -> 0.
    # "Int8" é o inteiro do pandas que aceita valor vazio (pd.NA)
    label = pd.Series(np.sign(change), dtype="Int8")

    # o 1º candle de cada dia seria comparado com o dia anterior: fica vazio
    day = df["datetime"].dt.date
    first_candle_of_day = day != day.shift()
    label[first_candle_of_day] = pd.NA

    df["label"] = label
    return df


def count_labels(df: pd.DataFrame) -> LabelCounts:
    """Conta os labels de um DataFrame que já passou por `add_direction_labels`."""
    label = df["label"]
    return LabelCounts(
        up=int((label == 1).sum()),
        down=int((label == -1).sum()),
        flat=int((label == 0).sum()),
        missing=int(label.isna().sum()),
    )
