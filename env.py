import sys
from typing import Any, Self, Dict
import numpy as np
import matplotlib.pyplot as plt

import gymnasium as gym


class SlidingTileEnv(gym.Env):
    def __init__(self, size=3, seed=0):
        self.size = size
        self.goal = np.arange(size**2)
        self.observation_space = gym.spaces.MultiDiscrete([size**2] * (size**2))  # 0 to 8 for each of the 9 tiles in a 3x3 sliding tile problem
        self.action_space = gym.spaces.Discrete(4)  # up, left, down, right
        self.max_steps = 1000
        np.random.seed(seed)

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

        # odd grid (3x3, 5x5, ...)
        if self.size % 2 == 1:
            return inv % 2 == 0

        # even grid (4x4, 6x6, ...)
        else:
            zero_idx = np.where(state == 0)[0]
            row_from_top = zero_idx // self.size
            row_from_bottom = self.size - row_from_top
            return (inv + row_from_bottom) % 2 == 0

    def reset(self) -> tuple[np.ndarray, Dict[str, Any]]:
        arr = np.arange(self.size**2)
        np.random.shuffle(arr)
        while not self.is_solvable(arr):
            np.random.shuffle(arr)

        self.state = np.copy(arr)
        self.n_steps = 0
        return arr, {}

    def is_goal(self, state: np.ndarray) -> bool:
        return np.all(self.goal == state)

    def next_state(self, state: np.ndarray, action: int) -> np.ndarray:
        zero_idx = np.where(state == 0)[0]
        row, col = zero_idx // self.size, zero_idx % self.size

        new_state = np.copy(state)
        if action == 1:  # Left
            new_state[self.size * row + col] = new_state[self.size * row + col - 1]
            new_state[self.size * row + col - 1] = 0

        elif action == 0:  # Up
            new_state[self.size * row + col] = new_state[self.size * (row - 1) + col]
            new_state[self.size * (row - 1) + col] = 0

        elif action == 3:  # Right
            new_state[self.size * row + col] = new_state[self.size * row + col + 1]
            new_state[self.size * row + col + 1] = 0

        elif action == 2:  # Down
            new_state[self.size * row + col] = new_state[self.size * (row + 1) + col]
            new_state[self.size * (row + 1) + col] = 0

        else:
            raise ValueError(
                f"Invalid action. Actions must be from {self.action_space}"
            )

        return new_state

    def step(self, action: float | int) -> tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:

        action = int(action)
        reward = -1.0

        self.n_steps += 1
        truncated = self.n_steps >= self.max_steps
        terminated = False

        self.state = self.next_state(self.state, action)
        if self.is_goal(self.state):
            reward = 50.0
            terminated = True
            truncated = False

        return np.copy(self.state), reward, terminated, truncated, {}

    def render(self, cmap: str = "viridis",) -> None:
        s = self.size
        state_2d = self.state.reshape((self.size, self.size))
        plt.imshow(state_2d, cmap=cmap)
        plt.axis("off")

        for i in range(s + 1):
            plt.plot([-0.5, s - 0.5], [i - 0.5, i - 0.5], color="black", linewidth=2)
            plt.plot([i - 0.5, i - 0.5], [-0.5, s - 0.5], color="black", linewidth=2)

        for i in range(s):
            for j in range(s):
                if state_2d[i, j] != 0:
                    plt.text(
                        j,
                        i,
                        str(state_2d[i, j]),
                        ha="center",
                        va="center",
                        fontsize=16,
                        color="white",
                        weight="bold",
                    )

        plt.title(f"Step: {self.n_steps}", fontsize=14, pad=10)
        plt.show()


if __name__ == "__main__":
    puzzle_size = 3
    env = SlidingTileEnv()
    s, _ = env.reset()
    env.render()
    env.step(1)
    env.render()
