import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fixa a semente de todas as fontes de aleatoriedade.

    Assim dois treinos com a mesma seed começam com os mesmos pesos e veem os
    batches na mesma ordem, o que permite comparar experimentos.
    """
    random.seed(seed)  # módulo random do Python
    np.random.seed(seed)  # numpy
    torch.manual_seed(seed)  # PyTorch na CPU (pesos iniciais, shuffle do DataLoader)
    torch.cuda.manual_seed_all(seed)  # PyTorch em todas as GPUs
