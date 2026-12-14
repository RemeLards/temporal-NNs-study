"""Loop de treino genérico: serve para qualquer modelo que receba (inputs) e
devolva saídas no mesmo formato dos alvos.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EpochLog:
    """Losses de uma época, para acompanhar a curva de aprendizado."""

    epoch: int
    lr: float  # learning rate usado nesta época
    train_loss: float
    val_loss: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Passa uma vez pelo treino atualizando os pesos. Devolve a loss média."""
    model.train()  # liga o dropout
    total_loss = 0.0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        loss = loss_fn(model(inputs), targets)

        optimizer.zero_grad()  # limpa os gradientes do batch anterior
        loss.backward()  # calcula os gradientes da loss em relação aos pesos
        optimizer.step()  # atualiza os pesos na direção que diminui a loss

        # loss.item() é a média do batch; multiplicando pelo tamanho dá a soma,
        # assim o último batch (menor) não pesa igual aos outros
        total_loss += loss.item() * len(targets)
        total_samples += len(targets)

    return total_loss / total_samples


@torch.no_grad()  # sem gradiente: mais rápido e usa menos memória
def evaluate_loss(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    """Loss média sem atualizar os pesos."""
    model.eval()  # desliga o dropout
    total_loss = 0.0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        loss = loss_fn(model(inputs), targets)

        total_loss += loss.item() * len(targets)
        total_samples += len(targets)

    return total_loss / total_samples


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Devolve (alvos, saídas do modelo) de todo o loader."""
    model.eval()
    all_targets = []
    all_outputs = []

    for inputs, targets in loader:
        all_outputs.append(model(inputs.to(device)).cpu())  # volta para a CPU para juntar
        all_targets.append(targets)

    return torch.cat(all_targets), torch.cat(all_outputs)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 1e-3,
    loss_fn: nn.Module | None = None,
    anneal_lr: bool = False,
    min_lr: float = 0.0,
) -> tuple[nn.Module, list[EpochLog]]:
    """Treina por `epochs` épocas e devolve o modelo como ficou na última.

    A loss de validação é calculada a cada época só para acompanhar a curva
    (e marcar com * a melhor até agora); ela não interfere no treino.

    Annealing (anneal_lr=True): o learning rate começa em `lr` e desce
    suavemente, em forma de cosseno, até `min_lr` na última época. Passos
    grandes no começo para andar rápido, passos pequenos no fim para ajustar
    fino sem ficar pulando em volta do mínimo.

    loss_fn padrão: MSE.
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    scheduler = None
    if anneal_lr:
        # T_max = quantas épocas até chegar em min_lr
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)

    history: list[EpochLog] = []
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]  # lr desta época (o scheduler muda esse valor)

        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = evaluate_loss(model, val_loader, loss_fn, device)
        history.append(EpochLog(epoch, current_lr, train_loss, val_loss))

        if scheduler is not None:
            scheduler.step()  # baixa o lr para a próxima época

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss

        marker = " *" if improved else ""  # * marca a melhor época até agora
        print(f"época {epoch:3d} | lr {current_lr:.2e} | treino {train_loss:.5f} | val {val_loss:.5f}{marker}")

    return model, history
