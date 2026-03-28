import json
import pickle
import time
from collections import defaultdict
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from env import SlidingTileEnv

# ----------------------------
# Q-table
# ----------------------------


def make_q_table() -> defaultdict:
    """Q-table keyed by tuple(state), values are np.ndarray of shape (4,)."""
    return defaultdict(lambda: np.zeros(4))


# ----------------------------
# Policy
# ----------------------------


def epsilon_greedy(
    q_table: defaultdict,
    state: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, 4))
    q_values = q_table[tuple(state)]
    # Break ties randomly
    max_q = np.max(q_values)
    best_actions = np.where(q_values == max_q)[0]
    return int(rng.choice(best_actions))


def greedy(q_table: defaultdict, state: np.ndarray) -> int:
    q_values = q_table[tuple(state)]
    max_q = np.max(q_values)
    best_actions = np.where(q_values == max_q)[0]
    return int(np.random.choice(best_actions))


# ----------------------------
# Q-Learning update
# ----------------------------


def qlearning_update(
    q_table: defaultdict,
    state: np.ndarray,
    action: int,
    reward: float,
    next_state: np.ndarray,
    terminated: bool,
    alpha: float,
    gamma: float,
) -> None:
    s = tuple(state)
    s_ = tuple(next_state)

    # Off-policy: bootstrap with max over all next actions
    max_next_q = 0.0 if terminated else float(np.max(q_table[s_]))
    td_target = reward + gamma * max_next_q
    td_error = td_target - q_table[s][action]
    q_table[s][action] += alpha * td_error


# ----------------------------
# Training loop
# ----------------------------


def train(
    env: SlidingTileEnv,
    n_episodes: int = 200_000,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.99995,
    log_interval: int = 1,
    seed: Optional[int] = 0,
    verbose: bool = True,
) -> tuple[defaultdict, dict]:

    rng = np.random.default_rng(seed)
    q_table = make_q_table()

    epsilon = epsilon_start

    train_returns = []
    train_lens = []

    start = time.time()
    for episode in range(1, n_episodes + 1):

        # ---------- episode ----------
        state, _ = env.reset(seed=int(rng.integers(0, 2**31)))
        ep_return = 0.0
        t = 0

        while True:
            t += 1
            action = epsilon_greedy(q_table, state, epsilon, rng)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            s = tuple(state)
            s_ = tuple(next_state)

            max_next_q = 0.0 if terminated else float(np.max(q_table[s_]))
            td_target = reward + gamma * max_next_q
            td_error = td_target - q_table[s][action]
            q_table[s][action] += alpha * td_error

            ep_return += reward
            state = next_state

            if done:
                break

        train_lens.append(t)
        train_returns.append(ep_return)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        if verbose and episode % log_interval == 0:
            print(
                f"Ep= {str(episode):>6} | eps= {epsilon:>5.4f} | len= {train_lens[-1]:>5} | ret= {train_returns[-1]:>6.3f} | t= {(time.time() - start):>5.0f}s"
            )

    history = {"train_returns": train_returns, "train_lens": train_lens}
    return q_table, history


def plot_history(history: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    fig.suptitle("Q-Learning on SlidingTileEnv (3x3)", fontsize=14)

    # --- training returns ---
    ax = axes[0]
    returns = np.array(history["train_returns"])

    ax.plot(returns, color="steelblue", linewidth=0.8)
    ax.set_title("Training Return (smoothed)")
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
    plt.savefig("qlearning_training.png", dpi=150)
    plt.show()
    print("Plot saved to qlearning_training.png")


# ----------------------------
# Save / load
# ----------------------------


def save_q_table(q_table: defaultdict, path: str = "q_table_ql.pkl") -> None:
    with open(path, "wb") as f:
        pickle.dump(dict(q_table), f)
    print(f"Q-table saved to {path}  ({len(q_table):,} states)")


def load_q_table(path: str = "q_table_ql.pkl") -> defaultdict:
    with open(path, "rb") as f:
        data = pickle.load(f)
    q_table = make_q_table()
    q_table.update(data)
    print(f"Q-table loaded from {path}  ({len(q_table):,} states)")
    return q_table


# ----------------------------
# Entry point
# ----------------------------

if __name__ == "__main__":
    env = SlidingTileEnv(size=3, max_steps=1000)

    print("=" * 65)
    print("Q-Learning -- 3x3 Sliding Tile Puzzle")
    print("=" * 65)
    print(f"  State space : 9! / 2 = 181,440 reachable states")
    print(f"  Action space: 4  (Up / Left / Down / Right)")
    print()

    q_table, history = train(
        env,
        n_episodes=1_000,
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        log_interval=10,
        seed=0,
        verbose=True,
    )
    try:
        with open("qlearning_training_history.json", "w") as f:
            json.dump(history, f, indent=4)
            print(f"Data successfully saved to qlearning_training_history.json")
    except IOError as e:
        print(f"Error saving file: {e}")

    save_q_table(q_table, "q_table_ql.pkl")
    plot_history(history)
