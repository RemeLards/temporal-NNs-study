"""MLP mais simples possível: 1 número entra, um one-hot de 2 posições sai.

Entrada: label do candle atual (1 subiu, -1 desceu, 0 igual)
Saída:   [desceu, subiu] para o próximo candle; a maior posição é a previsão
Loss:    MSE contra o alvo one-hot, como baseline

Uso (da raiz do projeto, depois de rodar scripts.make_labels):
    uv run python -m scripts.mlp_naive_classificator
"""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.direction import DOWN, NUM_CLASSES, UP, Splits, build_splits
from src.evaluation.metrics import DirectionResult, direction_result
from src.models.mlp import MLP
from src.training.trainer import EpochLog, fit, predict
from src.utils.seed import set_seed


@dataclass
class TrainConfig:
    """Hiperparâmetros do treino. Os valores aqui são os padrões da linha de comando."""

    num_layers: int = 5  # camadas ocultas da MLP
    epochs: int = 10  # máximo de épocas (o early stopping pode parar antes)
    batch_size: int = 1024  # pares por atualização dos pesos
    lr: float = 1e-3  # learning rate do Adam
    patience: int = 3  # épocas sem melhora na validação até parar
    seed: int = 42  # semente, para o treino ser reproduzível


@dataclass
class InputAnswer:
    """O que o modelo responde para uma entrada, ao lado da frequência real.

    Com MSE e alvo one-hot, a melhor saída possível é a frequência de cada
    classe, então model_up deveria ficar perto de train_share_up.
    """

    current_candle: str
    model_down: float  # posição "desceu" da saída
    model_up: float  # posição "subiu" da saída
    train_share_up: float  # fração de vezes que o próximo subiu no treino, para essa entrada

    def __str__(self) -> str:
        return (
            f"candle atual {self.current_candle:6s} -> "
            f"modelo [desceu {self.model_down:.4f}, subiu {self.model_up:.4f}] | "
            f"subiu no treino {self.train_share_up:.4f}"
        )


@dataclass
class Experiment:
    """Tudo o que vai para o results.json de um treino."""

    config: TrainConfig
    history: list[EpochLog]
    answers: list[InputAnswer]
    val: DirectionResult
    test: DirectionResult


def parse_config() -> TrainConfig:
    """Lê a linha de comando (ex.: --epochs 20) e devolve um TrainConfig."""
    default = TrainConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-layers", type=int, default=default.num_layers)
    parser.add_argument("--epochs", type=int, default=default.epochs)
    parser.add_argument("--batch-size", type=int, default=default.batch_size)
    parser.add_argument("--lr", type=float, default=default.lr)
    parser.add_argument("--patience", type=int, default=default.patience)
    parser.add_argument("--seed", type=int, default=default.seed)
    return TrainConfig(**vars(parser.parse_args()))


@torch.no_grad()
def answers_for_each_input(model: nn.Module, train: TensorDataset, device: torch.device) -> list[InputAnswer]:
    """Com 1 entrada só existem 3 casos; mostra a resposta do modelo em cada um."""
    model.eval()
    inputs, targets = train.tensors
    answers = []

    for value, name in [(1.0, "subiu"), (-1.0, "desceu"), (0.0, "igual")]:
        output = model(torch.tensor([[value]], device=device))[0]  # vetor de 2 posições

        # alvos (one-hot) dos pares cuja entrada vale `value`
        rows = inputs[:, 0] == value
        train_share_up = targets[rows, UP].mean().item()

        answers.append(InputAnswer(name, output[DOWN].item(), output[UP].item(), train_share_up))

    return answers


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> DirectionResult:
    """Acurácia de direção do modelo em um conjunto, contra o baseline."""
    targets, outputs = predict(model, loader, device)
    return direction_result(targets, outputs)


def save(experiment: Experiment, model: nn.Module) -> Path:
    """Salva pesos (model.pt) e resultados (results.json) numa pasta nova com data e hora."""
    folder = Path("experiments") / f"mlp_naive_classificator_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "results.json").write_text(json.dumps(asdict(experiment), indent=2))
    return folder


def main() -> None:
    config = parse_config()
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits: Splits = build_splits()
    print(f"pares -> treino {len(splits.train):,} | val {len(splits.val):,} | teste {len(splits.test):,}")

    # shuffle só no treino: embaralhar os pares ajuda o gradiente, e cada par já
    # carrega seu próprio contexto (val e teste continuam em ordem)
    train_loader = DataLoader(splits.train, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(splits.val, batch_size=config.batch_size)
    test_loader = DataLoader(splits.test, batch_size=config.batch_size)

    # 1 número entra (label atual), 2 saem (uma posição por classe do one-hot)
    model = MLP(input_size=1, output_size=NUM_CLASSES, num_layers=config.num_layers).to(device)
    print(model)

    # loss padrão do fit: MSE
    model, history = fit(
        model, train_loader, val_loader, device,
        epochs=config.epochs, lr=config.lr, patience=config.patience,
    )

    print("\nresposta do modelo para cada entrada:")
    answers = answers_for_each_input(model, splits.train, device)
    for answer in answers:
        print(f"  {answer}")

    val_result = evaluate(model, val_loader, device)
    test_result = evaluate(model, test_loader, device)
    print(f"\n[val]   {val_result}")
    print(f"[teste] {test_result}")

    experiment = Experiment(config, history, answers, val_result, test_result)
    folder = save(experiment, model)
    print(f"\nsalvo em {folder}/")


if __name__ == "__main__":
    main()
