import torch
from torch import nn


def dense_layer(in_size: int, out_size: int, dropout: float) -> nn.Sequential:
    """Uma camada completa: Linear -> ReLU -> Dropout.

    - Linear:  y = W x + b, leva `in_size` valores para `out_size` valores
    - ReLU:    zera os negativos; é o que deixa a rede aprender coisas não lineares
    - Dropout: no treino, desliga neurônios ao acaso (p = dropout) para reduzir
               overfitting; na avaliação (model.eval()) não faz nada
    """
    return nn.Sequential(
        nn.Linear(in_size, out_size),
        nn.ReLU(),
        nn.Dropout(dropout),
    )


class MLP(nn.Module):
    """MLP com camadas ocultas todas do mesmo tamanho (10x a entrada).

    input_size  -> quantos valores entram (ex.: tamanho da janela)
    output_size -> quantos valores saem   (ex.: 1 passo à frente, ou 5 passos)
    num_layers  -> quantas camadas ocultas
    dropout     -> probabilidade de dropout em cada camada oculta (0 = desligado)

    Exemplo com input_size=30, output_size=1, num_layers=3:
        30 -> 300 -> 300 -> 300 -> 1
    """

    def __init__(self, input_size: int, output_size: int, num_layers: int = 5, dropout: float = 0.0):
        super().__init__()

        hidden_size = 10 * input_size

        # 1ª camada oculta: sai do tamanho da entrada para o tamanho oculto
        self.input_layer = dense_layer(input_size, hidden_size, dropout)

        # demais camadas ocultas, todas hidden_size -> hidden_size.
        # ModuleList (e não uma lista comum) para o PyTorch enxergar os pesos
        # delas: entram em model.parameters(), vão para a GPU com .to(device) etc.
        self.hidden_layers = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.hidden_layers.append(dense_layer(hidden_size, hidden_size, dropout))

        # sem ativação na saída: é regressão, a saída pode ser qualquer número
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_size)  ->  saída: (batch, output_size)"""
        x = self.input_layer(x)

        for layer in self.hidden_layers:
            x = layer(x)

        return self.output_layer(x)
