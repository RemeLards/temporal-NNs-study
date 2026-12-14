# Resultados dos experimentos

Registro dos treinos feitos até 14/12/2026, para comparar com experimentos futuros.
Os pesos e os `results.json` foram apagados; ficou só esta tabela.

## Contexto comum

- **Dados:** mini índice (WIN), candles de 1 minuto, 28/02/2020 a 06/07/2026.
- **Label de cada candle:** fechamento comparado ao do minuto anterior: `1` subiu, `-1` desceu, `0` igual. O 1º candle do dia fica sem label.
- **Divisão:** cronológica por dia, 70% treino / 15% validação / 15% teste. Nenhuma amostra usa candles de outro dia.
- **Loss:** MSE em todos os treinos.
- **Acerto:** acerto da direção (sobe/desce) no **teste**, ignorando alvos `0`. Com ~126 mil amostras no teste, o ruído é de uns ±0,14 ponto.
- **Baseline (chutar sempre a classe mais comum):** 50,30% no teste, 50,13% na validação.
- **Avaliação:** até a rodada "sem early stopping", o modelo avaliado era o da melhor época de validação (early stopping + volta para a melhor época). A partir dela, é o da última época.

## Conclusão até aqui

Todas as configurações param no mesmo teto: **~51,4% de acerto** no próximo minuto, com loss de validação ~0,2498 (o mínimo possível é ~0,25 com classes quase 50/50). De t+2 em diante não há sinal (~50%). Hipótese: o sinal é o *bid-ask bounce* (o fechamento alterna entre bid e ask, então o próximo minuto tende a ir ao contrário do atual). Mudar ativação, épocas, learning rate, formato da saída, janela, largura, profundidade, atalhos e dropout não muda o teto: o limite está na entrada (só a direção dos minutos anteriores).

## 1. Classificador ingênuo (1 entrada)

Entrada: label do candle atual. Saída: próximo candle. MLP 1 → 10 × 5 → saída, lr 1e-3, 10 épocas.

| saída | loss | val | teste |
|---|---|---|---|
| 1 número (0/1) | BCE com logits | 51,82% | 51,64% |
| 1 número (-1/1) | MSE | 51,82% | 51,64% |
| one-hot `[desceu, subiu]` | MSE | 51,72% | 51,62% |

Resposta aprendida: depois de "subiu" prevê "desce", e vice-versa.

## 2. Classificador de janela (one-hot `[desceu, subiu]`)

### Janela 4, MLP 40 × 5, lr 3e-4 → 1e-6, avaliado na melhor época

| ativação | épocas | val | teste |
|---|---|---|---|
| ReLU | 20 (parou cedo) | 51,61% | **51,45%** |
| GELU | 20 (parou cedo) | 51,30% | 51,40% |
| sigmoide | 29 (parou cedo) | 51,42% | 51,24% |
| GELU | 100 | — | 51,24% |
| ReLU | 100 | 51,15% | 51,18% |

### Janela 16, largura 256, GELU, avaliado na melhor época

| rede | camadas | dropout | lr | épocas | val | teste |
|---|---|---|---|---|---|---|
| MLP | 5 | 0 | 3e-4 → 1e-6 | 20 | 51,15% | 51,24% |
| MLP | 10 | 0 | 3e-5 → 1e-7 | 35 | 50,13% | 49,70% (travou: gradiente não chega nas 1ªs camadas) |
| MLP | 5 | 0 | 3e-5 → 1e-7 | 35 | 51,29% | **51,43%** |
| MLP | 5 | 0 | 3e-5 → 1e-7 | 60 | 51,31% | **51,43%** |
| residual (5 blocos × 2) | 10 | 0 | 3e-5 → 1e-7 | 35 | 50,77% | 50,81% (overfitting) |
| residual (5 × 2) | 10 | 0,2 | 3e-5 → 1e-7 | 35 | 51,15% | 51,02% |
| residual (5 × 2) | 10 | 0,2 | 1e-4 → 1e-7 | 35 | 50,98% | 51,07% |
| residual (5 × 2) | 10 | 0,2 | 3e-4 → 1e-7 | 35 | 51,34% | 51,18% |
| residual (5 × 2) | 10 | 0,2 | 1e-3 → 1e-7 | 35 | 51,17% | 51,27% |
| residual (10 × 2) | 20 | 0,2 | 3e-4 → 1e-7 | 35 | 50,92% | 50,86% |

### Janela 16, residual 10 camadas (5 × 2), lr 3e-4 → 1e-7, 50 épocas, sem early stopping, avaliado na **última** época

| dropout | melhor loss de val (época 6) | loss de val na época 50 | val | teste |
|---|---|---|---|---|
| 0,2 | 0,24982 | 0,25173 | 50,24% | 50,39% |
| 0,4 | 0,24980 | 0,25101 | 50,38% | 50,68% |
| 0,6 | **0,24974** (menor de todos) | 0,25031 | 50,62% | 50,83% |

Depois da época 6 a loss de treino continua caindo e a de validação sobe (overfitting); dropout maior só deixa isso mais lento.

## 3. Preditor (próximos 4 labels como números)

Entrada: últimos N labels. Saída: labels de t+1 a t+4 (alvos `0` incluídos). GELU, lr 3e-4 → 1e-6, 20 épocas, avaliado na melhor época. Acerto de direção no teste por passo.

| janela | rede | t+1 | t+2 | t+3 | t+4 |
|---|---|---|---|---|---|
| 4 | 40 × 5, ReLU | **51,43%** | 50,32% | 49,86% | 50,06% |
| 4 | 40 × 5 | 51,27% | 50,45% | 50,05% | 50,23% |
| 8 | 80 × 5 | 51,28% | 50,20% | 49,74% | 50,48% |
| 16 | 160 × 5 | 51,32% | 50,50% | 49,84% | 50,15% |
| 32 | 320 × 5 | 51,12% | 49,88% | 50,00% | 50,31% |
| 64 | 640 × 5 | 51,33% | 50,48% | 50,25% | 50,29% |
| 16 | 256 × 5 | **51,43%** | 50,29% | 50,48% | 50,56% |
| 16 | 512 × 8 | 51,33% | 50,17% | 50,03% | 50,22% |
| 16 | 1024 × 8 | 51,14% | 50,07% | 50,11% | 50,13% |

Em todas, o MSE de t+2 a t+4 é praticamente igual ao de prever sempre 0 (~0,947 no teste). Nem a rede de 7,4 milhões de parâmetros conseguiu baixar a loss de treino (~0,9465), sinal de que a entrada quase não tem informação sobre o futuro.
