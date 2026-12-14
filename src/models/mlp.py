import torch
from torch import nn


def dense_layer(in_size: int, out_size: int, dropout: float, activation: type[nn.Module]) -> nn.Sequential:
    """Uma camada completa: Linear -> ativação -> Dropout.

    - Linear:   y = W x + b, leva `in_size` valores para `out_size` valores
    - ativação: função não linear aplicada em cada neurônio; é o que deixa a
                rede aprender coisas além de retas. Ex.: nn.GELU, nn.ReLU, nn.Tanh
    - Dropout:  no treino, desliga neurônios ao acaso (p = dropout) para reduzir
                overfitting; na avaliação (model.eval()) não faz nada
    """
    return nn.Sequential(
        nn.Linear(in_size, out_size),
        activation(),
        nn.Dropout(dropout),
    )


def encode_missing(x: torch.Tensor) -> torch.Tensor:
    """Troca valores vazios (NaN) por um par (valor, existe).

    Uma rede não sabe lidar com NaN, e não dá para trocar NaN por 0 porque 0
    já é um valor válido (ex.: label "ficou igual"). Então cada posição vira
    dois números:
        valor -> o próprio valor, ou 0 se estiver vazio
        existe -> 1 se o valor existe, 0 se está vazio

    Ex.: [1, NaN, -1]  ->  valores [1, 0, -1] + existe [1, 0, 1]
         saída: [1, 0, -1, 1, 0, 1]

    x: (batch, n)  ->  (batch, 2n)
    """
    exists = ~torch.isnan(x)
    values = torch.nan_to_num(x, nan=0.0)
    return torch.cat([values, exists.float()], dim=1)


class MLP(nn.Module):
    """MLP com camadas ocultas todas do mesmo tamanho.

    input_size    -> quantos valores entram (ex.: tamanho da janela)
    hidden_size   -> neurônios em cada camada oculta
    output_size   -> quantos valores saem   (ex.: 1 passo à frente, ou 5 passos)
    num_layers    -> quantas camadas ocultas
    dropout       -> probabilidade de dropout em cada camada oculta (0 = desligado)
    allow_missing -> se True, a entrada pode ter valores vazios (NaN); veja
                     `encode_missing`. A 1ª camada passa a receber 2x input_size.
    activation    -> classe da ativação das camadas ocultas (padrão nn.GELU).
                     GELU é uma ReLU suave: em vez de cortar os negativos de uma
                     vez, faz uma curva perto do zero e deixa passar um pouco.
                     Evite sigmoide aqui: ela satura e, com várias camadas, o
                     gradiente some antes de chegar nas primeiras.

    Exemplo com input_size=30, hidden_size=300, output_size=1, num_layers=3:
        30 -> 300 -> 300 -> 300 -> 1
    O mesmo com allow_missing=True:
        30 -> (60 após encode_missing) -> 300 -> 300 -> 300 -> 1
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_layers: int = 5,
        dropout: float = 0.0,
        allow_missing: bool = False,
        activation: type[nn.Module] = nn.GELU,
    ):
        super().__init__()

        self.allow_missing = allow_missing

        # com valores vazios, cada posição vira 2 números (valor, existe)
        if allow_missing:
            first_layer_size = 2 * input_size
        else:
            first_layer_size = input_size

        # 1ª camada oculta: sai do tamanho da entrada para o tamanho oculto
        self.input_layer = dense_layer(first_layer_size, hidden_size, dropout, activation)

        # demais camadas ocultas, todas hidden_size -> hidden_size.
        # ModuleList (e não uma lista comum) para o PyTorch enxergar os pesos
        # delas: entram em model.parameters(), vão para a GPU com .to(device) etc.
        self.hidden_layers = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.hidden_layers.append(dense_layer(hidden_size, hidden_size, dropout, activation))

        # sem ativação na saída: é regressão, a saída pode ser qualquer número
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_size), com NaN onde faltar valor se allow_missing
        ->  saída: (batch, output_size)"""
        if self.allow_missing:
            x = encode_missing(x)

        x = self.input_layer(x)

        for layer in self.hidden_layers:
            x = layer(x)

        return self.output_layer(x)
