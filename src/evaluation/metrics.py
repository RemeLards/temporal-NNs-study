from dataclasses import dataclass

import torch


@dataclass
class DirectionResult:
    """Quão bem o modelo acerta "sobe ou desce" em um conjunto de dados."""

    accuracy: float  # fração de acertos do modelo
    baseline: float  # fração de acertos de chutar sempre a classe mais comum

    def __str__(self) -> str:
        return f"acurácia {self.accuracy:.4f} | baseline {self.baseline:.4f}"


def direction_result(targets: torch.Tensor, outputs: torch.Tensor) -> DirectionResult:
    """Compara o sinal da saída (positivo = sobe) com o label real (1 ou -1).

    O baseline é a referência mínima: se o modelo não passa de chutar sempre a
    classe mais comum, ele não aprendeu nada útil.
    """
    predicted_up = outputs > 0
    actual_up = targets > 0

    accuracy = (predicted_up == actual_up).float().mean().item()

    # fração de "sobe" no conjunto; a classe mais comum acerta max(sobe, desce)
    share_up = actual_up.float().mean().item()
    baseline = max(share_up, 1 - share_up)

    return DirectionResult(accuracy, baseline)
