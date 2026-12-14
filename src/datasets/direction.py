"""Amostras (últimos N labels -> label do próximo candle) para treinar.

Entrada: N números, os labels dos minutos t-N+1 ... t   (cada um 1, -1 ou 0)
Saída:   one-hot do minuto t+1, 2 posições [desceu, subiu]
           desceu -> [1, 0]
           subiu  -> [0, 1]

Com N = 1 é o caso ingênuo: só o label atual entra.

Regras:
- amostras cujo alvo ficou igual (label 0) são descartadas, porque a pergunta
  é "sobe ou desce?". Um 0 ainda pode aparecer na entrada;
- a entrada não pode usar candles de outro dia. Com allow_missing=False, uma
  janela que esbarra no começo do dia é descartada. Com allow_missing=True,
  ela é mantida e as posições que faltam ficam vazias (NaN), ex.: no 3º
  minuto do dia, com janela 4 -> [NaN, NaN, NaN, label do 2º minuto]. O 1º
  minuto do dia já não tem label, então também vira NaN.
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
class Samples:
    """Todas as amostras válidas, em ordem cronológica. Um índice = uma amostra."""

    inputs: np.ndarray  # (N_amostras, window_size): labels dos últimos candles, do mais antigo ao mais recente (NaN = vazio)
    targets: np.ndarray  # (N_amostras,): label do próximo candle (1 ou -1)
    day: np.ndarray  # (N_amostras,): número do dia (0, 1, 2, ...) a que a amostra pertence


@dataclass
class Splits:
    """Treino, validação e teste, já como tensores.

    Cada dataset devolve (entrada, alvo): entrada (N, window_size), alvo one-hot (N, 2).
    """

    train: TensorDataset
    val: TensorDataset
    test: TensorDataset


def build_samples(window_size: int, allow_missing: bool = False, csv_path: Path = LABELS_CSV) -> Samples:
    """Lê o CSV com labels e monta as amostras (últimos `window_size` labels -> próximo)."""
    df = pd.read_csv(csv_path, usecols=["datetime", "label"], parse_dates=["datetime"])

    day = df["datetime"].dt.date.to_numpy()
    label = df["label"].to_numpy()  # o pandas lê o label vazio como NaN

    # posição, no CSV, do candle que cada amostra quer prever
    target_index = np.arange(window_size, len(label))

    # posições dos candles de entrada de cada amostra. Ex.: com window_size = 4,
    # a amostra que prevê o candle 10 usa os candles [6, 7, 8, 9]
    offsets = np.arange(-window_size, 0)  # [-4, -3, -2, -1]
    input_index = target_index[:, np.newaxis] + offsets[np.newaxis, :]  # (N_amostras, window_size)

    inputs = label[input_index]  # cópia: mexer aqui não altera `label`
    targets = label[target_index]
    target_day = day[target_index]

    # candles de entrada que são de outro dia não podem ser usados: viram vazio
    input_day = day[input_index]
    from_other_day = input_day != target_day[:, np.newaxis]
    inputs[from_other_day] = np.nan

    target_is_valid = ~np.isnan(targets) & (targets != 0)  # o alvo subiu ou desceu

    if allow_missing:
        # basta ter pelo menos 1 candle de entrada com label
        inputs_are_valid = ~np.isnan(inputs).all(axis=1)
    else:
        # todos os candles de entrada precisam ter label
        inputs_are_valid = ~np.isnan(inputs).any(axis=1)

    valid = target_is_valid & inputs_are_valid

    # factorize troca cada data por um número sequencial: 1º dia = 0, 2º = 1, ...
    day_number = pd.factorize(target_day[valid])[0]

    return Samples(
        inputs=inputs[valid].astype(np.float32),
        targets=targets[valid].astype(np.float32),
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

    - entrada: já vem no formato (N, window_size), que é o que a MLP espera
      (pode ter NaN se allow_missing; a MLP precisa de allow_missing=True)
    - alvo: label 1/-1 vira one-hot, formato (N, 2)
    """
    return TensorDataset(
        torch.from_numpy(inputs),
        torch.from_numpy(to_one_hot(targets)),
    )


def build_splits(
    window_size: int = 1,
    allow_missing: bool = False,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    csv_path: Path = LABELS_CSV,
) -> Splits:
    """Divide as amostras em treino, validação e teste, em ordem cronológica.

    Os primeiros 70% dos dias vão para treino, os 15% seguintes para validação
    e o resto para teste. Nunca embaralhamos o tempo aqui: o modelo treina no
    passado e é avaliado no futuro, como seria na prática. A divisão é por dia
    para que um mesmo pregão não fique em dois conjuntos.
    """
    samples = build_samples(window_size, allow_missing, csv_path)

    n_days = samples.day.max() + 1
    train_end = int(n_days * train_frac)  # 1º dia que já não é treino
    val_end = int(n_days * (train_frac + val_frac))  # 1º dia que já é teste

    is_train = samples.day < train_end
    is_val = (samples.day >= train_end) & (samples.day < val_end)
    is_test = samples.day >= val_end

    return Splits(
        train=to_dataset(samples.inputs[is_train], samples.targets[is_train]),
        val=to_dataset(samples.inputs[is_val], samples.targets[is_val]),
        test=to_dataset(samples.inputs[is_test], samples.targets[is_test]),
    )
