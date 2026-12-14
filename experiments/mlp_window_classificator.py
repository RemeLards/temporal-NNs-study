"""MLP com janela: os últimos N labels entram, um one-hot de 2 posições sai.

Entrada: labels dos últimos N candles (cada um 1 subiu, -1 desceu, 0 igual)
Saída:   [desceu, subiu] para o próximo candle; a maior posição é a previsão
Loss:    MSE contra o alvo one-hot, igual ao mlp_naive_classificator

Compara com o baseline de chutar sempre a classe mais comum ("sobe" ou "desce").

Com --allow-missing, janelas que esbarram no começo do dia são mantidas, com
as posições que faltam vazias (NaN), e a MLP aprende a lidar com isso.

Uso (da raiz do projeto, depois de rodar experiments.make_labels):
    uv run python -m experiments.mlp_window_classificator --window-size 16
    uv run python -m experiments.mlp_window_classificator --window-size 16 --allow-missing
    uv run python -m experiments.mlp_window_classificator --model residual --num-layers 10
"""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets.direction import NUM_CLASSES, Splits, build_splits
from src.evaluation.metrics import DirectionResult, direction_result
from src.models.mlp import MLP
from src.models.residual_mlp import ResidualMLP
from src.training.trainer import EpochLog, fit, predict
from src.utils.seed import set_seed


@dataclass
class TrainConfig:
    """Hiperparâmetros do treino. Os valores aqui são os padrões da linha de comando."""

    window_size: int = 16  # quantos labels anteriores entram na rede
    allow_missing: bool = False  # aceitar janelas com posições vazias (começo do dia)
    model: str = "mlp"  # tipo de rede: mlp (comum) ou residual (com skip connections)
    activation: str = "gelu"  # ativação das camadas ocultas: sigmoid, gelu ou relu
    hidden_size: int = 256  # neurônios em cada camada oculta
    num_layers: int = 5  # camadas ocultas da MLP
    layers_per_block: int = 2  # só no modelo residual: quantas camadas cada atalho pula
    dropout: float = 0.2  # probabilidade de desligar cada neurônio no treino (0 = desligado)
    epochs: int = 35  # quantas épocas treinar
    batch_size: int = 1024  # amostras por atualização dos pesos
    lr: float = 3e-5  # learning rate inicial do Adam
    min_lr: float = 1e-7  # learning rate da última época (annealing em cosseno até aqui)
    seed: int = 42  # semente, para o treino ser reproduzível


@dataclass
class Experiment:
    """Tudo o que vai para o results.json de um treino."""

    config: TrainConfig
    history: list[EpochLog]
    val: DirectionResult
    test: DirectionResult


def parse_config() -> TrainConfig:
    """Lê a linha de comando (ex.: --window-size 8) e devolve um TrainConfig."""
    default = TrainConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-size", type=int, default=default.window_size)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--model", choices=["mlp", "residual"], default=default.model)
    parser.add_argument("--activation", choices=["sigmoid", "gelu", "relu"], default=default.activation)
    parser.add_argument("--hidden-size", type=int, default=default.hidden_size)
    parser.add_argument("--num-layers", type=int, default=default.num_layers)
    parser.add_argument("--layers-per-block", type=int, default=default.layers_per_block)
    parser.add_argument("--dropout", type=float, default=default.dropout)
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


def build_model(config: TrainConfig) -> nn.Module:
    """Cria a rede escolhida em config.model.

    window_size números entram (os últimos labels), 2 saem (uma posição por classe).
    """
    if config.model == "mlp":
        return MLP(
            input_size=config.window_size,
            hidden_size=config.hidden_size,
            output_size=NUM_CLASSES,
            num_layers=config.num_layers,
            dropout=config.dropout,
            allow_missing=config.allow_missing,
            activation=activation_class(config.activation),
        )
    if config.model == "residual":
        return ResidualMLP(
            input_size=config.window_size,
            hidden_size=config.hidden_size,
            output_size=NUM_CLASSES,
            num_layers=config.num_layers,
            dropout=config.dropout,
            layers_per_block=config.layers_per_block,
            allow_missing=config.allow_missing,
            activation=activation_class(config.activation),
        )
    raise ValueError(f"modelo desconhecido: {config.model}")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> DirectionResult:
    """Acurácia de direção do modelo em um conjunto, contra a classe mais comum."""
    targets, outputs = predict(model, loader, device)
    return direction_result(targets, outputs)


def save(experiment: Experiment, model: nn.Module) -> Path:
    """Salva pesos (model.pt) e resultados (results.json) numa pasta nova com data e hora."""
    config = experiment.config
    name = f"{config.model}_window{config.window_size}_h{config.hidden_size}x{config.num_layers}_{config.activation}_classificator"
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

    splits: Splits = build_splits(window_size=config.window_size, allow_missing=config.allow_missing)
    print(f"amostras -> treino {len(splits.train):,} | val {len(splits.val):,} | teste {len(splits.test):,}")

    # shuffle só no treino: cada amostra já carrega sua própria janela de
    # contexto, então embaralhar não mistura passado e futuro dentro dela
    train_loader = DataLoader(splits.train, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(splits.val, batch_size=config.batch_size)
    test_loader = DataLoader(splits.test, batch_size=config.batch_size)

    model = build_model(config).to(device)
    print(model)

    # loss padrão do fit: MSE
    model, history = fit(
        model, train_loader, val_loader, device,
        epochs=config.epochs, lr=config.lr,
        anneal_lr=True, min_lr=config.min_lr,
    )

    val_result = evaluate(model, val_loader, device)
    test_result = evaluate(model, test_loader, device)
    print(f"\n[val]   {val_result}")
    print(f"[teste] {test_result}")

    experiment = Experiment(config, history, val_result, test_result)
    folder = save(experiment, model)
    print(f"\nsalvo em {folder}/")


if __name__ == "__main__":
    main()
