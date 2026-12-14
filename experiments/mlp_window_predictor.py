"""MLP preditora: os últimos N labels entram, os próximos H labels saem de uma vez.

Mesma rede e mesmo treino do mlp_window_classificator; muda só a saída:
em vez de um one-hot [desceu, subiu] do próximo candle, a rede prevê os
valores dos próximos H labels (1, -1 ou 0) diretamente.

Entrada: labels dos últimos N candles (cada um 1 subiu, -1 desceu, 0 igual)
Saída:   H números, o label previsto de t+1, t+2, ..., t+H
Loss:    MSE contra os H labels reais

Compara, passo a passo, com o baseline de prever sempre 0 ("não sei"),
cujo MSE é a variância dos alvos.

Uso (da raiz do projeto, depois de rodar experiments.make_labels):
    uv run python -m experiments.mlp_window_predictor --window-size 4 --horizon 4 --activation gelu
"""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets.forecast import build_forecast_splits
from src.evaluation.metrics import ForecastResult, forecast_result
from src.models.mlp import MLP
from src.training.trainer import EpochLog, fit, predict
from src.utils.seed import set_seed


@dataclass
class TrainConfig:
    """Hiperparâmetros do treino. Os valores aqui são os padrões da linha de comando."""

    window_size: int = 16  # quantos labels anteriores entram na rede
    horizon: int = 4  # quantos labels futuros a rede prevê de uma vez
    allow_missing: bool = False  # aceitar janelas com posições vazias (começo do dia)
    activation: str = "gelu"  # ativação das camadas ocultas: sigmoid, gelu ou relu
    hidden_size: int = 256  # neurônios em cada camada oculta
    num_layers: int = 5  # camadas ocultas da MLP
    epochs: int = 20  # quantas épocas treinar
    batch_size: int = 1024  # amostras por atualização dos pesos
    lr: float = 3e-4  # learning rate inicial do Adam
    min_lr: float = 1e-6  # learning rate da última época (annealing em cosseno até aqui)
    seed: int = 42  # semente, para o treino ser reproduzível


@dataclass
class SplitResult:
    """Resultado em um conjunto (val ou teste): modelo e baseline, passo a passo."""

    model: ForecastResult
    mse_zero_per_step: list[float]  # MSE de prever sempre 0

    def __str__(self) -> str:
        lines = ["passo | MSE modelo | MSE zero | acerto modelo"]
        for step in range(len(self.mse_zero_per_step)):
            lines.append(
                f"t+{step + 1:<3d} | "
                f"{self.model.mse_per_step[step]:10.5f} | "
                f"{self.mse_zero_per_step[step]:8.5f} | "
                f"{self.model.direction_accuracy_per_step[step]:13.4f}"
            )
        return "\n".join(lines)


@dataclass
class Experiment:
    """Tudo o que vai para o results.json de um treino."""

    config: TrainConfig
    history: list[EpochLog]
    val: SplitResult
    test: SplitResult


def parse_config() -> TrainConfig:
    """Lê a linha de comando (ex.: --horizon 8) e devolve um TrainConfig."""
    default = TrainConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-size", type=int, default=default.window_size)
    parser.add_argument("--horizon", type=int, default=default.horizon)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--activation", choices=["sigmoid", "gelu", "relu"], default=default.activation)
    parser.add_argument("--hidden-size", type=int, default=default.hidden_size)
    parser.add_argument("--num-layers", type=int, default=default.num_layers)
    parser.add_argument("--epochs", type=int, default=default.epochs)
    parser.add_argument("--batch-size", type=int, default=default.batch_size)
    parser.add_argument("--lr", type=float, default=default.lr)
    parser.add_argument("--min-lr", type=float, default=default.min_lr)
    parser.add_argument("--seed", type=int, default=default.seed)
    return TrainConfig(**vars(parser.parse_args()))


def activation_class(name: str) -> type[nn.Module]:
    """Nome da linha de comando -> classe da ativação no PyTorch."""
    if name == "sigmoid":
        return nn.Sigmoid
    if name == "gelu":
        return nn.GELU
    if name == "relu":
        return nn.ReLU
    raise ValueError(f"ativação desconhecida: {name}")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> SplitResult:
    """Avalia o modelo e o baseline de prever 0 no conjunto do `loader` (val ou teste)."""
    targets, outputs = predict(model, loader, device)
    zero_predictions = torch.zeros_like(targets)

    return SplitResult(
        model=forecast_result(targets, outputs),
        mse_zero_per_step=forecast_result(targets, zero_predictions).mse_per_step,
    )


def save(experiment: Experiment, model: nn.Module) -> Path:
    """Salva pesos (model.pt) e resultados (results.json) numa pasta nova com data e hora."""
    config = experiment.config
    name = (
        f"mlp_window{config.window_size}_horizon{config.horizon}"
        f"_h{config.hidden_size}x{config.num_layers}_{config.activation}_predictor"
    )
    if config.allow_missing:
        name += "_missing"
    folder = Path("runs") / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "results.json").write_text(json.dumps(asdict(experiment), indent=2))
    return folder


def main() -> None:
    config = parse_config()
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = build_forecast_splits(
        window_size=config.window_size,
        horizon=config.horizon,
        allow_missing=config.allow_missing,
    )
    print(f"amostras -> treino {len(splits.train):,} | val {len(splits.val):,} | teste {len(splits.test):,}")

    # shuffle só no treino: cada amostra já carrega sua própria janela de
    # contexto, então embaralhar não mistura passado e futuro dentro dela
    train_loader = DataLoader(splits.train, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(splits.val, batch_size=config.batch_size)
    test_loader = DataLoader(splits.test, batch_size=config.batch_size)

    # window_size números entram (os últimos labels), horizon saem (os próximos labels)
    model = MLP(
        input_size=config.window_size,
        hidden_size=config.hidden_size,
        output_size=config.horizon,
        num_layers=config.num_layers,
        allow_missing=config.allow_missing,
        activation=activation_class(config.activation),
    ).to(device)
    print(model)

    # loss padrão do fit: MSE, a média sobre os `horizon` passos
    model, history = fit(
        model, train_loader, val_loader, device,
        epochs=config.epochs, lr=config.lr,
        anneal_lr=True, min_lr=config.min_lr,
    )

    val_result = evaluate(model, val_loader, device)
    test_result = evaluate(model, test_loader, device)
    print(f"\n[val]\n{val_result}")
    print(f"\n[teste]\n{test_result}")

    experiment = Experiment(config, history, val_result, test_result)
    folder = save(experiment, model)
    print(f"\nsalvo em {folder}/")


if __name__ == "__main__":
    main()
