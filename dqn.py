import json
import random
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import torch as th
import torch.nn as nn
import torch.optim as optim

from env import SlidingTileEnv


# =========================
# Q Network
# =========================
class QNet(nn.Module):
    def __init__(self, state_dim=81, n_actions=4):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# =========================
# Replay Buffer
# =========================
class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s_next, done):
        self.buffer.append((s, a, r, s_next, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, d = zip(*batch)

        s = th.from_numpy(np.array(s, dtype=np.int64))
        s_next = th.from_numpy(np.array(s_next, dtype=np.int64))

        return (
            s,
            th.tensor(a, dtype=th.long),
            th.tensor(r, dtype=th.float32),
            s_next,
            th.tensor(d, dtype=th.float32),
        )

    def __len__(self):
        return len(self.buffer)


# =========================
# Torch one-hot (correct)
# =========================
def one_hot_torch(x):
    # x: (batch, 9)
    return (
        th.nn.functional.one_hot(x.long(), num_classes=9).view(x.shape[0], -1).float()
    )


# =========================
# Training
# =========================
def train():
    env = SlidingTileEnv()
    device = "cpu"

    q_net = QNet().to(device)
    target_net = QNet().to(device)
    target_net.load_state_dict(q_net.state_dict())

    optimizer = optim.Adam(q_net.parameters(), lr=1e-4)
    buffer = ReplayBuffer(100000)

    batch_size = 64
    gamma = 0.99

    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995

    target_update = 5_000
    total_steps = 0

    train_returns = []
    train_lens = []

    start = time.time()

    for episode in range(500):
        state, _ = env.reset()
        episode_reward = 0
        t = 0

        while True:
            t += 1
            total_steps += 1

            # ε-greedy
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                s = th.tensor(state, dtype=th.long).unsqueeze(0).to(device)
                s = one_hot_torch(s)
                with th.no_grad():
                    q_vals = q_net(s)
                action = q_vals.argmax(dim=1).item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

            # Train
            if len(buffer) >= batch_size:
                s, a, r, s_next, d = buffer.sample(batch_size)

                s = s.to(device)
                s_next = s_next.to(device)
                a = a.to(device)
                r = r.to(device)
                d = d.to(device)

                # one-hot encoding
                s = one_hot_torch(s)
                s_next = one_hot_torch(s_next)

                q_vals = q_net(s).gather(1, a.unsqueeze(1)).squeeze()

                with th.no_grad():
                    next_q = target_net(s_next).max(1)[0]
                    target = r + gamma * next_q * (1 - d)

                loss = nn.functional.mse_loss(q_vals, target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Target update
            if total_steps % target_update == 0:
                target_net.load_state_dict(q_net.state_dict())

            if done:
                break

        train_returns.append(episode_reward)
        train_lens.append(t)

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if episode % 10 == 0:
            print(
                f"Ep= {episode:>6} | eps= {epsilon:>5.4f} | len= {t:>5} | ret= {episode_reward:>6.3f} | t= {(time.time() - start):>5.0f}s"
            )

            th.save(
                {
                    "q_net": q_net.state_dict(),
                    "target_net": target_net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                "dqn_checkpoint.pth",
            )

    th.save(
        {
            "q_net": q_net.state_dict(),
            "target_net": target_net.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        "dqn_checkpoint.pth",
    )

    print("Model saved to dqn_checkpoint.pth")

    return {"train_returns": train_returns, "train_lens": train_lens}


# =========================
# Load
# =========================
def load():
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    q_net = QNet().to(device)
    target_net = QNet().to(device)
    optimizer = optim.Adam(q_net.parameters(), lr=1e-4)

    checkpoint = th.load("dqn_checkpoint.pth")

    q_net.load_state_dict(checkpoint["q_net"])
    target_net.load_state_dict(checkpoint["target_net"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    return q_net, target_net, optimizer


def plot_history(history: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    fig.suptitle("DQN on SlidingTileEnv (3x3)", fontsize=14)

    # --- training returns ---
    ax = axes[0]
    returns = np.array(history["train_returns"])

    ax.plot(returns, color="steelblue", linewidth=0.8)
    ax.set_title("Training Return")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.grid(alpha=0.3)

    # --- episode lengths ---
    ax = axes[1]
    lens = np.array(history["train_lens"])

    ax.plot(lens, color="steelblue", linewidth=0.8)
    ax.set_title("Training Length")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Length")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("dqn_training.png", dpi=150)
    plt.show()
    print("Plot saved to dqn_training.png")


# =========================
# Main
# =========================
if __name__ == "__main__":
    history = train()
    plot_history(history)
    try:
        with open("dqn_training_history.json", "w") as f:
            json.dump(history, f, indent=4)
            print("Data successfully saved to dqn_training_history.json")
    except IOError as e:
        print(f"Error saving file: {e}")
