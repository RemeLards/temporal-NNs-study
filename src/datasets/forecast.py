"""Amostras para previsão: últimos N labels -> próximos H labels, como números.

Diferente de `direction.py` (classificador), aqui o alvo não é one-hot: a rede
prevê diretamente o valor de cada um dos próximos H labels, todos de uma vez.

Entrada: N números, os labels dos minutos t-N+1 ... t      (cada um 1, -1 ou 0)
Saída:   H números, os labels dos minutos t+1 ... t+H      (cada um 1, -1 ou 0)

Ex.: window_size = 4, horizon = 4
    entrada [1, -1, -1, 0]  ->  alvo [1, 1, -1, 0]

Regras:
- os H candles do alvo precisam ser todos do mesmo dia e ter label; senão a
  amostra é descartada. Alvos 0 ("ficou igual") são mantidos: agora é uma
  previsão de valor, e 0 é um valor válido;
- a entrada não pode usar candles de outro dia. Com allow_missing=False, uma
  janela que esbarra no começo do dia é descartada; com allow_missing=True,
  ela é mantida e as posições que faltam ficam vazias (NaN), igual ao
  classificador.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from src.utils.paths import LABELS_CSV


@dataclass
class ForecastSamples:
    """Todas as amostras válidas, em ordem cronológica. Um índice = uma amostra."""

    inputs: np.ndarray  # (N_amostras, window_size): labels passados, do mais antigo ao mais recente (NaN = vazio)
    targets: np.ndarray  # (N_amostras, horizon): labels futuros, do mais próximo ao mais distante
    day: np.ndarray  # (N_amostras,): número do dia (0, 1, 2, ...) a que a amostra pertence


@dataclass
class ForecastSplits:
    """Treino, validação e teste. Cada dataset devolve (entrada (N, window_size), alvo (N, horizon))."""

    train: TensorDataset
    val: TensorDataset
    test: TensorDataset


def build_forecast_samples(
    window_size: int,
    horizon: int,
    allow_missing: bool = False,
    csv_path: Path = LABELS_CSV,
) -> ForecastSamples:
    """Lê o CSV com labels e monta as amostras (últimos `window_size` -> próximos `horizon`)."""
    df = pd.read_csv(csv_path, usecols=["datetime", "label"], parse_dates=["datetime"])

    day = df["datetime"].dt.date.to_numpy()
    label = df["label"].to_numpy()  # o pandas lê o label vazio como NaN

    # posição, no CSV, do 1º candle que cada amostra quer prever
    first_target_index = np.arange(window_size, len(label) - horizon + 1)

    # Ex.: com window_size = 4 e horizon = 4, a amostra cujo 1º alvo é o
    # candle 10 usa a entrada [6, 7, 8, 9] e prevê [10, 11, 12, 13]
    input_offsets = np.arange(-window_size, 0)  # [-4, -3, -2, -1]
    target_offsets = np.arange(0, horizon)  # [0, 1, 2, 3]
    input_index = first_target_index[:, np.newaxis] + input_offsets[np.newaxis, :]  # (N_amostras, window_size)
    target_index = first_target_index[:, np.newaxis] + target_offsets[np.newaxis, :]  # (N_amostras, horizon)

    inputs = label[input_index]  # cópia: mexer aqui não altera `label`
    targets = label[target_index]

    # o dia da amostra é o dia do 1º candle a prever
    sample_day = day[first_target_index]

    # candles de entrada de outro dia não podem ser usados: viram vazio
    input_from_other_day = day[input_index] != sample_day[:, np.newaxis]
    inputs[input_from_other_day] = np.nan

    # alvo válido: todos os H candles no mesmo dia e com label
    targets_same_day = (day[target_index] == sample_day[:, np.newaxis]).all(axis=1)
    targets_valid = targets_same_day & ~np.isnan(targets).any(axis=1)

    if allow_missing:
        # basta ter pelo menos 1 candle de entrada com label
        inputs_valid = ~np.isnan(inputs).all(axis=1)
    else:
        # todos os candles de entrada precisam ter label
        inputs_valid = ~np.isnan(inputs).any(axis=1)

    valid = targets_valid & inputs_valid

    # factorize troca cada data por um número sequencial: 1º dia = 0, 2º = 1, ...
    day_number = pd.factorize(sample_day[valid])[0]

    return ForecastSamples(
        inputs=inputs[valid].astype(np.float32),
        targets=targets[valid].astype(np.float32),
        day=day_number,
    )


def to_dataset(inputs: np.ndarray, targets: np.ndarray) -> TensorDataset:
    """Arrays numpy -> Dataset do PyTorch. Os formatos já são os que a MLP espera."""
    return TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets))


def build_forecast_splits(
    window_size: int = 4,
    horizon: int = 4,
    allow_missing: bool = False,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    csv_path: Path = LABELS_CSV,
) -> ForecastSplits:
    """Divide as amostras em treino, validação e teste, em ordem cronológica por dia.

    Mesma divisão do classificador: 70% dos primeiros dias para treino, 15%
    para validação e o resto para teste, sem embaralhar o tempo.
    """
    samples = build_forecast_samples(window_size, horizon, allow_missing, csv_path)

    n_days = samples.day.max() + 1
    train_end = int(n_days * train_frac)  # 1º dia que já não é treino
    val_end = int(n_days * (train_frac + val_frac))  # 1º dia que já é teste

    is_train = samples.day < train_end
    is_val = (samples.day >= train_end) & (samples.day < val_end)
    is_test = samples.day >= val_end

    return ForecastSplits(
        train=to_dataset(samples.inputs[is_train], samples.targets[is_train]),
        val=to_dataset(samples.inputs[is_val], samples.targets[is_val]),
        test=to_dataset(samples.inputs[is_test], samples.targets[is_test]),
    )
