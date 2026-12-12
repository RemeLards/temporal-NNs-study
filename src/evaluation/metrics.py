from dataclasses import dataclass

import torch

from src.datasets.direction import UP


@dataclass
class DirectionResult:
    """Quão bem o modelo acerta "sobe ou desce" em um conjunto de dados."""

    accuracy: float  # fração de acertos do modelo
    baseline: float  # fração de acertos de chutar sempre a classe mais comum

    def __str__(self) -> str:
        return f"acurácia {self.accuracy:.4f} | baseline {self.baseline:.4f}"


def direction_result(targets: torch.Tensor, outputs: torch.Tensor) -> DirectionResult:
    """Compara a classe prevista com a real, ambas no formato one-hot (N, 2).

    A classe prevista é a posição de maior valor na saída (argmax): se a saída
    for [0.48, 0.52], o modelo prevê "subiu".

    O baseline é a referência mínima: se o modelo não passa de chutar sempre a
    classe mais comum, ele não aprendeu nada útil.
    """
    predicted_up = outputs.argmax(dim=1) == UP
    actual_up = targets.argmax(dim=1) == UP

    accuracy = (predicted_up == actual_up).float().mean().item()

    # fração de "sobe" no conjunto; a classe mais comum acerta max(sobe, desce)
    share_up = actual_up.float().mean().item()
    baseline = max(share_up, 1 - share_up)

    return DirectionResult(accuracy, baseline)
