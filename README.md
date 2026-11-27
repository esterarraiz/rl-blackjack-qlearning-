# RL-Blackjack: Q-Learning aplicado ao Blackjack

Implementação do algoritmo **Q-Learning** para um agente aprender sozinho a jogar Blackjack (21), reproduzindo o trabalho de Rodrigues Junior e Ottoni (2020). O agente aprende apenas com recompensas e punições, sem nenhuma estratégia pré-programada. A interface exibe a **matriz Q** em tempo real, para visualizar a atualização dos valores.

Trabalho do teste diagnóstico de Aprendizado por Reforço.

- **Vídeo de apresentação:** https://drive.google.com/file/d/1ofx4xtM13r27YFQxF_yqq_9_Ng3j3syc/view?usp=sharing
- **Autora:** Ester

## Referência

RODRIGUES JUNIOR, H. M.; OTTONI, A. L. C. *Aplicação de Aprendizado por Reforço no Blackjack: Estudo de Caso de Estimação de Parâmetros*. In: Congresso Brasileiro de Automática (CBA), 2020.

## Modelagem

| Elemento | Definição |
|---|---|
| Estados | 18, correspondendo à soma das cartas do agente (de 4 a 21) |
| Ações | 2: comprar (hit) ou parar (stand) |
| Matriz Q | 18 × 2, inicializada com zeros |
| Dealer | compra enquanto a soma for 16 ou menos e para com 17 ou mais |
| Ás | vale 11, ou 1 quando 11 faria a soma passar de 21 |

### Recompensas

| Situação | Recompensa |
|---|---|
| Comprar e soma ≤ 21 | +1000 |
| Ganhar ou empatar ao parar | +1000 |
| Comprar e estourar (soma > 21) | −1000 × \|21 − soma\| |
| Perder ao parar | −1000 × \|21 − soma\| |

O empate é tratado como vitória no aprendizado, como no artigo.

### Atualização da matriz Q

```
Q(s,a) = Q(s,a) + α [ r + γ · max Q(s',a') − Q(s,a) ]
```

Nas ações que terminam a rodada (estourar ou parar) não há próximo estado, então o termo futuro vale 0. A escolha das ações segue a política **ε-greedy**.

### Parâmetros (estimados no artigo)

| Parâmetro | Valor |
|---|---|
| α (taxa de aprendizado) | 0,30 |
| γ (fator de desconto) | 0,15 |
| ε (epsilon-greedy) | 0,01 |

## Como executar

Requer Python 3. A interface gráfica usa PyQt6; o modo de terminal não precisa de nenhuma dependência.

```bash
pip install PyQt6
python rl_blackjack.py                 # abre a interface gráfica
python rl_blackjack.py --experimento   # roda o experimento no terminal
```

## Interface

- **Tabela Q:** células em amarelo foram atualizadas na última rodada; células em verde indicam a melhor ação aprendida em cada estado.
- **Parâmetros:** α, γ e ε podem ser alterados na tela.
- **1 episódio:** joga uma rodada e aprende.
- **Treinar lote:** joga N episódios sem zerar a matriz Q (o aprendizado se acumula).
- **Auto:** joga episódios continuamente, para acompanhar o aprendizado acontecendo.
- **Experimento (10 épocas):** repete 10 vezes uma época de 50 episódios, zerando a matriz Q a cada época, e mostra a média de vitórias e empates no log.
- **Zerar Q:** reinicia a matriz e o placar.
- **Log:** mostra cada atualização (valor antigo → novo) e o resultado das rodadas.

## Experimento

Reproduz o método de avaliação da seção 4.1 do artigo: cada **época** tem 50 episódios com a matriz Q começando zerada. Repetem-se 10 épocas e calcula-se a média de vitórias e empates. Como o Blackjack tem muita aleatoriedade e cada época tem poucas rodadas, os resultados variam bastante entre execuções.

| Fonte | Configuração | Média de vitórias + empates |
|---|---|---|
| Artigo | 10 épocas × 100 episódios | 52,7 |
| Esta implementação | 10 épocas × 100 episódios | [preencher com o resultado da sua execução] |

## Estrutura

```
.
├── rl_blackjack.py   # ambiente, agente Q-Learning, interface e experimento
└── README.md
```

## Observações

- O baralho é de 52 cartas, embaralhado a cada rodada.
- A varredura das 64 combinações de α e γ e a análise estatística (ANOVA e Scott-Knott) do artigo não foram implementadas; foram usados diretamente os parâmetros que o artigo estimou.
