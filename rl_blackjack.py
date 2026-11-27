import argparse
import random
import sys

HIT, STAND = 0, 1
ACTION_NAMES = ["Comprar (hit)", "Parar (stand)"]
MIN_SUM, MAX_SUM = 4, 21
N_STATES = MAX_SUM - MIN_SUM + 1  # 18


# --------------------------------------------------------------------------
# Ambiente / regras do Blackjack
# --------------------------------------------------------------------------
def hand_value(cards):
    """Soma da mão. Ás (11) só vale 1 quando 11 estoura o limite de 21."""
    total = sum(cards)
    aces = cards.count(11)
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total


def new_deck():
    deck = ([2, 3, 4, 5, 6, 7, 8, 9] + [10] * 4 + [11]) * 4
    random.shuffle(deck)
    return deck


def state_of(total):
    return total - MIN_SUM


# --------------------------------------------------------------------------
# Agente Q-Learning
# --------------------------------------------------------------------------
class QBlackjack:
    def __init__(self, alpha=0.30, gamma=0.15, epsilon=0.01):
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.reset_q()
        self.reset_stats()

    def reset_q(self):
        self.Q = [[0.0, 0.0] for _ in range(N_STATES)]

    def reset_stats(self):
        self.wins = self.draws = self.losses = 0

    def choose(self, s):
        """Política epsilon-greedy (desempate aleatório)."""
        if random.random() < self.epsilon:
            return random.choice([HIT, STAND])
        q = self.Q[s]
        if q[HIT] == q[STAND]:
            return random.choice([HIT, STAND])
        return HIT if q[HIT] > q[STAND] else STAND

    def _update(self, s, a, r, s_next):
        """Q(s,a) = Q(s,a) + alpha [ r + gamma * max Q(s',a') - Q(s,a) ]"""
        future = max(self.Q[s_next]) if s_next is not None else 0.0
        old = self.Q[s][a]
        new = old + self.alpha * (r + self.gamma * future - old)
        self.Q[s][a] = new
        return old, new

    def play_episode(self):
        """Joga uma rodada e aprende. Retorna um dicionário com o resumo."""
        deck = new_deck()
        agent = [deck.pop(), deck.pop()]
        dealer = [deck.pop(), deck.pop()]
        updates = []  # (estado, ação, recompensa, antigo, novo)
        result = None

        s = state_of(hand_value(agent))
        while True:
            a = self.choose(s)
            if a == HIT:
                agent.append(deck.pop())
                total = hand_value(agent)
                if total > 21:
                    r = -1000 * abs(21 - total)
                    old, new = self._update(s, a, r, None)
                    updates.append((s, a, r, old, new))
                    result = "loss"
                    break
                r = 1000
                s_next = state_of(total)
                old, new = self._update(s, a, r, s_next)
                updates.append((s, a, r, old, new))
                s = s_next
            else:  # STAND -> vez do dealer
                total = hand_value(agent)
                while hand_value(dealer) <= 16:
                    dealer.append(deck.pop())
                d = hand_value(dealer)
                if d > 21 or total > d:
                    result, r = "win", 1000
                elif total == d:
                    result, r = "draw", 1000  # empate conta como vitória no aprendizado
                else:
                    result, r = "loss", -1000 * abs(21 - total)
                old, new = self._update(s, a, r, None)
                updates.append((s, a, r, old, new))
                break

        if result == "win":
            self.wins += 1
        elif result == "draw":
            self.draws += 1
        else:
            self.losses += 1
        return {"result": result, "agent": agent, "dealer": dealer,
                "updates": updates}


def run_experiment(alpha=0.30, gamma=0.15, epsilon=0.01,
                   epochs=10, episodes=50, seed=None):
    """Para cada época: zera Q, joga `episodes` rodadas. Retorna vit+emp por época."""
    if seed is not None:
        random.seed(seed)
    scores = []
    for _ in range(epochs):
        ag = QBlackjack(alpha, gamma, epsilon)
        for _ in range(episodes):
            ag.play_episode()
        scores.append(ag.wins + ag.draws)
    return scores


def cli_experiment():
    print("Experimento RL-Blackjack (10 épocas, Q zerada a cada época)\n")
    for eps_n, label in [(50, "50 episódios/época (Tabela 1 do artigo)"),
                         (100, "100 episódios/época (Tabela 5 do artigo)")]:
        sc = run_experiment(episodes=eps_n)
        print(f"{label}: alpha=0.30 gamma=0.15 epsilon=0.01")
        print("  vitórias+empates por época:", sc)
        print(f"  média: {sum(sc)/len(sc):.1f} de {eps_n}\n")


# --------------------------------------------------------------------------
# Interface gráfica (PyQt6)
# --------------------------------------------------------------------------
def run_gui():
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtGui import QBrush, QColor, QFont
    from PyQt6.QtWidgets import (QApplication, QDoubleSpinBox, QGridLayout,
                                 QGroupBox, QHBoxLayout, QLabel, QPushButton,
                                 QSpinBox, QTableWidget, QTableWidgetItem,
                                 QTextEdit, QVBoxLayout, QWidget, QHeaderView)

    CARD = {11: "A"}

    def fmt(cards):
        return " ".join(CARD.get(c, str(c)) for c in cards)

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("RL-Blackjack — Q-Learning (Rodrigues Jr & Ottoni, 2020)")
            self.resize(900, 720)
            self.agent = QBlackjack()
            self.episode = 0
            self.timer = QTimer(self)
            self.timer.timeout.connect(lambda: self.train(1))

            root = QVBoxLayout(self)

            # Parâmetros
            box = QGroupBox("Parâmetros")
            grid = QGridLayout(box)
            self.sp_alpha = self._dspin(0.30)
            self.sp_gamma = self._dspin(0.15)
            self.sp_eps = self._dspin(0.01)
            for i, (txt, w) in enumerate([("α (taxa de aprendizado)", self.sp_alpha),
                                          ("γ (fator de desconto)", self.sp_gamma),
                                          ("ε (epsilon-greedy)", self.sp_eps)]):
                grid.addWidget(QLabel(txt), 0, i)
                grid.addWidget(w, 1, i)
            self.sp_n = QSpinBox()
            self.sp_n.setRange(1, 100000)
            self.sp_n.setValue(50)
            grid.addWidget(QLabel("Episódios (lote)"), 0, 3)
            grid.addWidget(self.sp_n, 1, 3)
            self.sp_speed = QSpinBox()
            self.sp_speed.setRange(10, 2000)
            self.sp_speed.setValue(300)
            self.sp_speed.setSuffix(" ms")
            grid.addWidget(QLabel("Velocidade (auto)"), 0, 4)
            grid.addWidget(self.sp_speed, 1, 4)
            root.addWidget(box)

            # Botões
            row = QHBoxLayout()
            self.btn_step = QPushButton("1 episódio")
            self.btn_batch = QPushButton("Treinar lote")
            self.btn_auto = QPushButton("▶ Auto")
            self.btn_epoch = QPushButton("Experimento (10 épocas)")
            self.btn_reset = QPushButton("Zerar Q")
            self.btn_step.clicked.connect(lambda: self.train(1))
            self.btn_batch.clicked.connect(lambda: self.train(self.sp_n.value()))
            self.btn_auto.clicked.connect(self.toggle_auto)
            self.btn_epoch.clicked.connect(self.experiment)
            self.btn_reset.clicked.connect(self.reset)
            for b in (self.btn_step, self.btn_batch, self.btn_auto,
                      self.btn_epoch, self.btn_reset):
                row.addWidget(b)
            root.addLayout(row)

            # Placar + última rodada
            self.lbl_score = QLabel()
            self.lbl_score.setFont(QFont("", 11, QFont.Weight.Bold))
            self.lbl_round = QLabel("Nenhuma rodada jogada ainda.")
            self.lbl_round.setWordWrap(True)
            root.addWidget(self.lbl_score)
            root.addWidget(self.lbl_round)

            # Matriz Q
            self.table = QTableWidget(N_STATES, 2)
            self.table.setHorizontalHeaderLabels(ACTION_NAMES)
            self.table.setVerticalHeaderLabels(
                [f"Soma {s}" for s in range(MIN_SUM, MAX_SUM + 1)])
            self.table.horizontalHeader().setSectionResizeMode(
                QHeaderView.ResizeMode.Stretch)
            self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            root.addWidget(QLabel(
                "Matriz Q  (amarelo = atualizado na última rodada; "
                "verde = melhor ação aprendida no estado)"))
            root.addWidget(self.table, 1)

            # Log
            self.log = QTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumHeight(130)
            root.addWidget(self.log)

            self.refresh(set())

        def _dspin(self, v):
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setDecimals(2)
            sp.setSingleStep(0.01)
            sp.setValue(v)
            return sp

        def sync_params(self):
            self.agent.alpha = self.sp_alpha.value()
            self.agent.gamma = self.sp_gamma.value()
            self.agent.epsilon = self.sp_eps.value()

        def train(self, n):
            self.sync_params()
            info = None
            touched = set()
            for _ in range(n):
                info = self.agent.play_episode()
                self.episode += 1
                touched = {(u[0], u[1]) for u in info["updates"]}
                if n == 1 or n <= 5:
                    self.log_round(info)
            if n > 5 and info:
                self.log.append(f"[lote de {n} episódios concluído]")
            self.show_round(info)
            self.refresh(touched)

        def log_round(self, info):
            lines = [f"Ep {self.episode}: agente [{fmt(info['agent'])}]="
                     f"{hand_value(info['agent'])}  dealer [{fmt(info['dealer'])}]="
                     f"{hand_value(info['dealer'])}  -> {info['result']}"]
            for s, a, r, old, new in info["updates"]:
                lines.append(f"   Q(soma {s + MIN_SUM}, {ACTION_NAMES[a]}): "
                             f"{old:.1f} -> {new:.1f}  (r={r})")
            self.log.append("\n".join(lines))

        def show_round(self, info):
            if not info:
                return
            names = {"win": "VITÓRIA", "draw": "EMPATE", "loss": "DERROTA"}
            self.lbl_round.setText(
                f"Última rodada — Agente: [{fmt(info['agent'])}] = "
                f"{hand_value(info['agent'])} | Dealer: [{fmt(info['dealer'])}] = "
                f"{hand_value(info['dealer'])} → {names[info['result']]}")

        def refresh(self, touched):
            ag = self.agent
            total = ag.wins + ag.draws + ag.losses
            self.lbl_score.setText(
                f"Episódios: {total} | Vitórias: {ag.wins} | Empates: {ag.draws} | "
                f"Derrotas: {ag.losses} | Vit+Emp: {ag.wins + ag.draws}")
            black = QBrush(QColor("black"))
            for s in range(N_STATES):
                q = ag.Q[s]
                best = None if q[0] == q[1] else (HIT if q[0] > q[1] else STAND)
                for a in (HIT, STAND):
                    item = QTableWidgetItem(f"{q[a]:.2f}")
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if (s, a) in touched:
                        item.setBackground(QBrush(QColor("#ffe66d")))
                        item.setForeground(black)
                    elif best == a:
                        item.setBackground(QBrush(QColor("#9be59b")))
                        item.setForeground(black)
                    self.table.setItem(s, a, item)

        def toggle_auto(self):
            if self.timer.isActive():
                self.timer.stop()
                self.btn_auto.setText("▶ Auto")
            else:
                self.timer.start(self.sp_speed.value())
                self.btn_auto.setText("⏸ Pausar")

        def reset(self):
            self.timer.stop()
            self.btn_auto.setText("▶ Auto")
            self.sync_params()
            self.agent.reset_q()
            self.agent.reset_stats()
            self.episode = 0
            self.log.clear()
            self.lbl_round.setText("Matriz Q zerada.")
            self.refresh(set())

        def experiment(self):
            self.timer.stop()
            self.btn_auto.setText("▶ Auto")
            self.sync_params()
            sc = run_experiment(self.agent.alpha, self.agent.gamma,
                                self.agent.epsilon, epochs=10, episodes=50)
            self.log.append(
                f"Experimento (α={self.agent.alpha:.2f}, γ={self.agent.gamma:.2f}, "
                f"ε={self.agent.epsilon:.2f}; Q zerada a cada época de 50 episódios)\n"
                f"   Vit+Emp por época: {sc}  |  média = {sum(sc)/len(sc):.1f} / 50")

    app = QApplication(sys.argv)
    w = Window()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", action="store_true",
                    help="roda o experimento no terminal, sem interface")
    args = ap.parse_args()
    if args.experimento:
        cli_experiment()
    else:
        run_gui()
