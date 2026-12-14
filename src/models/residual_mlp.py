"""MLP com conexões residuais (skip connections).

Numa MLP comum, cada camada substitui o vetor pelo resultado dela:
    x = camada(x)

Numa camada residual, ela só soma uma correção ao que já existia:
    x = x + camada(x)

Esse "x +" é o atalho (skip connection): o vetor de entrada passa direto para
a saída da camada. Duas consequências:
- no backward, o gradiente também tem esse caminho direto, então chega nas
  primeiras camadas sem encolher camada a camada. É isso que deixa treinar
  redes com muitas camadas (a MLP comum com 10 camadas travou);
- se uma camada não tiver nada útil a acrescentar, basta ela aprender a
  devolver ~0, e o vetor passa intacto. Camadas a mais não atrapalham.

Para a soma funcionar, entrada e saída de cada bloco precisam ter o mesmo
tamanho, por isso todas as camadas ocultas têm `hidden_size` neurônios.
"""

import torch
from torch import nn

from src.models.mlp import encode_missing


class ResidualBlock(nn.Module):
    """Um bloco com atalho que pula `layers_per_block` camadas.

    Com layers_per_block = 2:

        x ─────────────────────────────────────────────────────────┐ (atalho)
        └→ LayerNorm → Linear → ativação → Linear → ativação → Dropout → (+)

    Tudo o que fica dentro do bloco é o que o atalho pula: mais camadas por
    bloco deixam cada correção mais elaborada, e há menos atalhos na rede.

    LayerNorm: normaliza o vetor (média 0, desvio 1) antes da 1ª Linear. Com o
    atalho, o vetor vai acumulando somas bloco após bloco e pode crescer; a
    normalização mantém a entrada do bloco numa escala estável. É o formato
    usado nos Transformers ("pre-norm").
    """

    def __init__(self, hidden_size: int, layers_per_block: int, dropout: float, activation: type[nn.Module]):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)

        # as camadas que o atalho pula, cada uma Linear -> ativação
        self.layers = nn.ModuleList()
        for _ in range(layers_per_block):
            self.layers.append(nn.Sequential(nn.Linear(hidden_size, hidden_size), activation()))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        correction = self.norm(x)

        for layer in self.layers:
            correction = layer(correction)

        correction = self.dropout(correction)

        return x + correction  # o atalho: a entrada passa direto e recebe a correção


class ResidualMLP(nn.Module):
    """MLP com camadas ocultas residuais, todas do mesmo tamanho.

    Mesmos parâmetros da MLP comum (src/models/mlp.py), para trocar uma pela outra:
    input_size    -> quantos valores entram (ex.: tamanho da janela)
    hidden_size   -> neurônios em cada camada oculta
    output_size   -> quantos valores saem
    num_layers    -> quantas camadas ocultas no total (a profundidade da rede)
    layers_per_block -> quantas camadas cada atalho pula. num_layers precisa
                     ser múltiplo dele; a rede terá num_layers / layers_per_block blocos
    dropout       -> probabilidade de dropout em cada bloco (0 = desligado)
    allow_missing -> se True, a entrada pode ter valores vazios (NaN); veja
                     `encode_missing` em mlp.py
    activation    -> classe da ativação dos blocos (padrão nn.GELU)

    Exemplo com input_size=16, hidden_size=256, output_size=2, num_layers=6,
    layers_per_block=2 (3 blocos de 2 camadas):
        16 -> 256 -> [+bloco 2 camadas] -> [+bloco 2 camadas] -> [+bloco 2 camadas] -> 2
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_layers: int = 6,
        layers_per_block: int = 2,
        dropout: float = 0.0,
        allow_missing: bool = False,
        activation: type[nn.Module] = nn.GELU,
    ):
        super().__init__()

        if num_layers % layers_per_block != 0:
            raise ValueError(
                f"num_layers ({num_layers}) precisa ser múltiplo de layers_per_block ({layers_per_block})"
            )
        num_blocks = num_layers // layers_per_block

        self.allow_missing = allow_missing

        # com valores vazios, cada posição vira 2 números (valor, existe)
        if allow_missing:
            first_layer_size = 2 * input_size
        else:
            first_layer_size = input_size

        # leva a entrada para o tamanho oculto. Sem atalho aqui, porque entrada
        # e saída têm tamanhos diferentes e não dá para somar
        self.input_layer = nn.Linear(first_layer_size, hidden_size)

        # blocos residuais, todos hidden_size -> hidden_size
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(ResidualBlock(hidden_size, layers_per_block, dropout, activation))

        # normaliza uma última vez, já que o último bloco também soma no vetor
        self.final_norm = nn.LayerNorm(hidden_size)

        # sem ativação na saída: é regressão, a saída pode ser qualquer número
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, input_size), com NaN onde faltar valor se allow_missing
        ->  saída: (batch, output_size)"""
        if self.allow_missing:
            x = encode_missing(x)

        x = self.input_layer(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        return self.output_layer(x)
