import sys
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


class SlidingTileEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, size: int = 3, max_steps: int = 1000):
        super().__init__()

        self.size = size
        self.max_steps = max_steps

        self.goal = np.arange(size**2)

        self.observation_space = gym.spaces.MultiDiscrete([size**2] * (size**2))
        self.action_space = gym.spaces.Discrete(4)
        # 0: Up, 1: Left, 2: Down, 3: Right

        self.state = None
        self.n_steps = 0

    # ----------------------------
    # Utility functions
    # ----------------------------

    def inversion_count(self, state: np.ndarray) -> int:
        arr = [x for x in state if x != 0]
        inv = 0
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                if arr[i] > arr[j]:
                    inv += 1
        return inv

    def is_solvable(self, state: np.ndarray) -> bool:
        inv = self.inversion_count(state)

        if self.size % 2 == 1:
            return inv % 2 == 0
        else:
            zero_idx = np.where(state == 0)[0][0]
            row_from_top = zero_idx // self.size
            row_from_bottom = self.size - row_from_top
            return (inv + row_from_bottom) % 2 == 1

    def is_goal(self, state: np.ndarray) -> bool:
        return np.array_equal(state, self.goal)

    # ----------------------------
    # Core dynamics
    # ----------------------------

    def next_state(self, state: np.ndarray, action: int) -> Tuple[np.ndarray, bool]:
        zero_idx = np.where(state == 0)[0][0]
        row, col = divmod(zero_idx, self.size)

        new_state = state.copy()
        valid = True

        if action == 0:  # Up
            if row > 0:
                swap_idx = (row - 1) * self.size + col
            else:
                valid = False

        elif action == 1:  # Left
            if col > 0:
                swap_idx = row * self.size + (col - 1)
            else:
                valid = False

        elif action == 2:  # Down
            if row < self.size - 1:
                swap_idx = (row + 1) * self.size + col
            else:
                valid = False

        elif action == 3:  # Right
            if col < self.size - 1:
                swap_idx = row * self.size + (col + 1)
            else:
                valid = False

        else:
            raise ValueError("Invalid action")

        if valid:
            new_state[zero_idx], new_state[swap_idx] = (
                new_state[swap_idx],
                new_state[zero_idx],
            )

        return new_state, valid

    # ----------------------------
    # Gym API
    # ----------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:

        super().reset(seed=seed)

        rng = self.np_random

        arr = np.arange(self.size**2)
        rng.shuffle(arr)

        while not self.is_solvable(arr):
            rng.shuffle(arr)

        self.state = arr.copy()
        self.n_steps = 0

        return self.state.copy(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:

        action = int(action)

        self.n_steps += 1

        new_state, valid = self.next_state(self.state, action)
        self.state = new_state

        reward = -0.01
        terminated = False
        truncated = False

        if not valid:
            reward = -0.05  # penalize invalid moves

        if self.is_goal(self.state):
            reward = 10.0
            terminated = True

        if self.n_steps >= self.max_steps:
            truncated = True

        return self.state.copy(), reward, terminated, truncated, {}

    # ----------------------------
    # Rendering
    # ----------------------------

    def render(self, cmap: str = "viridis") -> None:
        state_2d = self.state.reshape((self.size, self.size))

        plt.imshow(state_2d, cmap=cmap)
        plt.axis("off")

        for i in range(self.size + 1):
            plt.plot([-0.5, self.size - 0.5], [i - 0.5, i - 0.5], color="black")
            plt.plot([i - 0.5, i - 0.5], [-0.5, self.size - 0.5], color="black")

        for i in range(self.size):
            for j in range(self.size):
                val = state_2d[i, j]
                if val != 0:
                    plt.text(
                        j,
                        i,
                        str(val),
                        ha="center",
                        va="center",
                        fontsize=16,
                        color="white",
                        weight="bold",
                    )

        plt.title(f"Step: {self.n_steps}")
        plt.show()


if __name__ == "__main__":
    env = SlidingTileEnv(size=3)
    state, _ = env.reset(seed=42)

    env.render()
    for _ in range(5):
        s, r, term, trunc, _ = env.step(env.action_space.sample())
        env.render()
        if term or trunc:
            break
