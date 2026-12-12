"""Pares (label do candle atual -> label do próximo candle) para treinar.

Entrada: 1 número, o label do minuto t      (1, -1 ou 0)
Saída:   one-hot do minuto t+1, 2 posições [desceu, subiu]
           desceu -> [1, 0]
           subiu  -> [0, 1]

Regras:
- os dois candles precisam ser do mesmo dia;
- pares cujo próximo candle ficou igual (label 0) são descartados, porque a
  pergunta é "sobe ou desce?". Um 0 ainda pode aparecer como entrada.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from src.utils.paths import LABELS_CSV

# posição de cada classe no vetor one-hot
DOWN = 0
UP = 1
NUM_CLASSES = 2


@dataclass
class Pairs:
    """Todos os pares válidos, em ordem cronológica. Um índice = um par."""

    inputs: np.ndarray  # label do candle atual
    targets: np.ndarray  # label do próximo candle (1 ou -1)
    day: np.ndarray  # número do dia (0, 1, 2, ...) a que o par pertence


@dataclass
class Splits:
    """Treino, validação e teste, já como tensores.

    Cada dataset devolve (entrada, alvo): entrada (N, 1), alvo one-hot (N, 2).
    """

    train: TensorDataset
    val: TensorDataset
    test: TensorDataset


def build_pairs(csv_path: Path = LABELS_CSV) -> Pairs:
    """Lê o CSV com labels e monta os pares (atual -> próximo)."""
    df = pd.read_csv(csv_path, usecols=["datetime", "label"], parse_dates=["datetime"])

    day = df["datetime"].dt.date.to_numpy()
    label = df["label"].to_numpy()  # o pandas lê o label vazio como NaN

    # deslocando um passo: current[i] é o candle i, following[i] é o candle i+1
    current = label[:-1]
    following = label[1:]
    current_day = day[:-1]
    following_day = day[1:]

    valid = (
        (current_day == following_day)  # os dois no mesmo dia
        & ~np.isnan(current)  # a entrada tem label
        & ~np.isnan(following)  # o alvo tem label
        & (following != 0)  # o alvo subiu ou desceu (não ficou igual)
    )

    # factorize troca cada data por um número sequencial: 1º dia = 0, 2º = 1, ...
    day_number = pd.factorize(current_day[valid])[0]

    return Pairs(
        inputs=current[valid].astype(np.float32),
        targets=following[valid].astype(np.float32),
        day=day_number,
    )


def to_one_hot(labels: np.ndarray) -> np.ndarray:
    """Labels 1/-1 viram vetores one-hot: -1 -> [1, 0], 1 -> [0, 1]."""
    one_hot = np.zeros((len(labels), NUM_CLASSES), dtype=np.float32)
    one_hot[labels == -1, DOWN] = 1.0
    one_hot[labels == 1, UP] = 1.0
    return one_hot


def to_dataset(inputs: np.ndarray, targets: np.ndarray) -> TensorDataset:
    """Converte arrays numpy em um Dataset do PyTorch.

    - entrada: unsqueeze(-1) adiciona a dimensão de "features": (N,) vira
      (N, 1), o formato que a MLP espera (N amostras, 1 número por amostra)
    - alvo: label 1/-1 vira one-hot, formato (N, 2)
    """
    return TensorDataset(
        torch.from_numpy(inputs).unsqueeze(-1),
        torch.from_numpy(to_one_hot(targets)),
    )


def build_splits(train_frac: float = 0.70, val_frac: float = 0.15, csv_path: Path = LABELS_CSV) -> Splits:
    """Divide os pares em treino, validação e teste, em ordem cronológica.

    Os primeiros 70% dos dias vão para treino, os 15% seguintes para validação
    e o resto para teste. Nunca embaralhamos o tempo aqui: o modelo treina no
    passado e é avaliado no futuro, como seria na prática. A divisão é por dia
    para que um mesmo pregão não fique em dois conjuntos.
    """
    pairs = build_pairs(csv_path)

    n_days = pairs.day.max() + 1
    train_end = int(n_days * train_frac)  # 1º dia que já não é treino
    val_end = int(n_days * (train_frac + val_frac))  # 1º dia que já é teste

    is_train = pairs.day < train_end
    is_val = (pairs.day >= train_end) & (pairs.day < val_end)
    is_test = pairs.day >= val_end

    return Splits(
        train=to_dataset(pairs.inputs[is_train], pairs.targets[is_train]),
        val=to_dataset(pairs.inputs[is_val], pairs.targets[is_val]),
        test=to_dataset(pairs.inputs[is_test], pairs.targets[is_test]),
    )
