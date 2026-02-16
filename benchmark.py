import sys
from typing import Any, Self
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time
from collections import deque
import heapq
import itertools


class State:
    def __init__(
        self,
        board: tuple[int, ...],
        parent: Self | None = None,
        parent_action: str | None = None,
        g=0,
    ):
        self.board = tuple(board)
        self.parent = parent
        self.parent_action = parent_action
        self.g = g

    def __eq__(self, other: Self):
        return self.board == other.board

    def __getitem__(self, index: int) -> int:
        return self.board[index]

    def __hash__(self) -> int:
        return hash(self.board)


class SlidingTile:
    def __init__(self, size=3, seed=0):
        self.size = size
        self.goal = State(tuple(np.arange(size**2).tolist()))
        np.random.seed(seed)

    def inversion_count(self, state: tuple[int, ...]) -> int:
        arr = [x for x in state if x != 0]
        inv = 0
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                if arr[i] > arr[j]:
                    inv += 1
        return inv

    def is_solvable(self, state: tuple[int, ...]) -> bool:
        inv = self.inversion_count(state)
        s = self.size
        if s % 2 == 1:
            # odd grid (3x3, 5x5, ...)
            return inv % 2 == 0
        else:
            # even grid (4x4, 6x6, ...)
            zero_idx = state.index(0)
            row_from_top = zero_idx // s
            row_from_bottom = s - row_from_top
            return (inv + row_from_bottom) % 2 == 0

    def reset(self) -> State:
        arr = np.arange(self.size**2)
        np.random.shuffle(arr)
        while not self.is_solvable(tuple(arr.tolist())):
            np.random.shuffle(arr)

        return State(tuple(arr.tolist()))

    def is_goal(self, state: State) -> bool:
        return self.goal == state

    def cost(self, state: State, action: str) -> int:
        return 1

    def get_actions(self, state: State) -> list[str]:
        zero_idx = state.board.index(0)
        row, col = zero_idx // self.size, zero_idx % self.size
        actions = ["Up", "Right", "Down", "Left"]
        if col == 0:
            actions.remove("Left")

        if row == 0:
            actions.remove("Up")

        if col == self.size - 1:
            actions.remove("Right")

        if row == self.size - 1:
            actions.remove("Down")

        return actions

    def next_state(self, state: State, action: str) -> State:
        zero_idx = state.board.index(0)
        row, col = zero_idx // self.size, zero_idx % self.size

        new_state = list(state.board)
        if action == "Left":
            new_state[self.size * row + col] = new_state[self.size * row + col - 1]
            new_state[self.size * row + col - 1] = 0

        elif action == "Up":
            new_state[self.size * row + col] = new_state[self.size * (row - 1) + col]
            new_state[self.size * (row - 1) + col] = 0

        elif action == "Right":
            new_state[self.size * row + col] = new_state[self.size * row + col + 1]
            new_state[self.size * row + col + 1] = 0

        elif action == "Down":
            new_state[self.size * row + col] = new_state[self.size * (row + 1) + col]
            new_state[self.size * (row + 1) + col] = 0

        else:
            raise ValueError(
                f"Invalid action. Available actions for the state: {self.get_actions(state)}"
            )
        new_state = State(
            tuple(new_state),
            parent=state,
            parent_action=action,
            g=state.g + self.cost(state, action),
        )
        return new_state

    def heuristic(self, state: State) -> int:
        d = 0
        for i in range(self.size**2):
            if state[i] == 0:
                continue
            goal_pos = self.goal.board.index(state[i])
            d += abs(goal_pos // 3 - i // 3) + abs(goal_pos % 3 - i % 3)
        return d

    def hashable(self, state: State) -> State:
        return state


def reconstruct_path(state: State | None) -> list[str]:
    if state is None:
        return []
    path = []
    while state.parent_action is not None:
        path.append(state.parent_action)
        state = state.parent
        if state is None:
            raise ValueError("State has no parent.")
    path.reverse()
    return path


def bfs(env: SlidingTile) -> tuple[list[str], int, dict[str, Any]]:
    frontier = deque()
    s = env.reset()
    frontier.append(s)
    explored = set()
    info = {
        "explored": 0,
        "frontiers": 1,
        "initial": s,
        "max_frontier_size": 1,
        "max_explored_size": 0,
    }
    while frontier:
        s = frontier.popleft()

        if info["explored"] > 1_000_000:
            print()
            print("Max nodes explored.")
            return reconstruct_path(s), -1, info

        if env.is_goal(s):
            return reconstruct_path(s), s.g, info

        if env.hashable(s) not in explored:
            explored.add(env.hashable(s))
            info["explored"] += 1
            info["max_explored_size"] = max(info["max_explored_size"], len(explored))
            for action in env.get_actions(s):
                s_next = env.next_state(s, action)
                if env.hashable(s_next) not in explored:
                    frontier.append(s_next)
                    info["frontiers"] += 1
                    info["max_frontier_size"] = max(
                        info["max_frontier_size"], len(frontier)
                    )
    else:
        print("No solution found.")
        return reconstruct_path(s), -1, info


def dfs(env: SlidingTile) -> tuple[list[str], int, dict[str, Any]]:
    frontier = deque()
    s = env.reset()
    frontier.append(s)
    explored = set()
    info = {
        "explored": 0,
        "frontiers": 1,
        "initial": s,
        "max_frontier_size": 1,
        "max_explored_size": 0,
    }
    while frontier:
        s = frontier.pop()

        if info["explored"] > 1_000_000:
            print("Max nodes explored.")
            return reconstruct_path(s), -1, info

        if env.is_goal(s):
            return reconstruct_path(s), s.g, info

        if env.hashable(s) not in explored:
            explored.add(env.hashable(s))
            info["explored"] += 1
            info["max_explored_size"] = max(info["max_explored_size"], len(explored))
            for action in env.get_actions(s):
                s_next = env.next_state(s, action)
                if env.hashable(s_next) not in explored:
                    frontier.append(s_next)
                    info["frontiers"] += 1
                    info["max_frontier_size"] = max(
                        info["max_frontier_size"], len(frontier)
                    )
    else:
        print("No solution found.")
        return reconstruct_path(s), -1, info


def ucs(env: SlidingTile) -> tuple[list[str], int, dict[str, Any]]:
    s = env.reset()

    counter = itertools.count()
    frontier = [(0, next(counter), s)]  # (cost, tie-breaker, state)

    explored = set()

    info = {
        "explored": 0,
        "frontiers": 1,
        "initial": s,
        "max_frontier_size": 1,
        "max_explored_size": 0,
    }

    while frontier:
        g, _, s = heapq.heappop(frontier)

        if info["explored"] > 1_000_000:
            print("Max nodes explored.")
            return reconstruct_path(s), -1, info

        if env.is_goal(s):
            return reconstruct_path(s), s.g, info

        if env.hashable(s) not in explored:
            explored.add(env.hashable(s))
            info["explored"] += 1
            info["max_explored_size"] = max(info["max_explored_size"], len(explored))

            for action in env.get_actions(s):
                s_next = env.next_state(s, action)

                if env.hashable(s_next) not in explored:
                    heapq.heappush(
                        frontier,
                        (s_next.g, next(counter), s_next),
                    )
                    info["frontiers"] += 1
                    info["max_frontier_size"] = max(
                        info["max_frontier_size"], len(frontier)
                    )
    else:
        print("No solution found.")
        return reconstruct_path(s), -1, info


def greedybefs(env: SlidingTile) -> tuple[list[str], int, dict[str, Any]]:
    s = env.reset()
    counter = itertools.count()
    frontier = [(env.heuristic(s), next(counter), s)]
    explored = set()
    info = {
        "explored": 0,
        "frontiers": 1,
        "initial": s,
        "max_frontier_size": 1,
        "max_explored_size": 0,
    }
    while frontier:
        h, _, s = heapq.heappop(frontier)
        if env.is_goal(s):
            return reconstruct_path(s), s.g, info

        if info["explored"] > 1_000_000:
            print("Max nodes explored.")
            return reconstruct_path(s), -1, info

        if env.hashable(s) not in explored:
            info["explored"] += 1
            explored.add(env.hashable(s))
            info["max_explored_size"] = max(info["max_explored_size"], len(explored))
            for action in env.get_actions(s):
                s_next = env.next_state(s, action)
                heapq.heappush(frontier, (env.heuristic(s_next), next(counter), s_next))
                info["frontiers"] += 1
                info["max_frontier_size"] = max(
                    info["max_frontier_size"], len(frontier)
                )
    else:
        return reconstruct_path(s), -1, info


def astar(env: SlidingTile) -> tuple[list[str], int, dict[str, Any]]:
    s = env.reset()
    counter = itertools.count()
    frontier = [(env.heuristic(s), next(counter), s)]
    explored = set()
    info = {
        "explored": 0,
        "frontiers": 1,
        "initial": s,
        "max_frontier_size": 1,
        "max_explored_size": 0,
    }
    while frontier:
        f, _, s = heapq.heappop(frontier)
        if env.is_goal(s):
            return reconstruct_path(s), s.g, info

        if info["explored"] > 1_000_000:
            print("Max nodes explored.")
            return reconstruct_path(s), -1, info

        if env.hashable(s) not in explored:
            explored.add(env.hashable(s))
            info["explored"] += 1
            info["max_explored_size"] = max(info["max_explored_size"], len(explored))
            for action in env.get_actions(s):
                s_next = env.next_state(s, action)
                heapq.heappush(
                    frontier, (s_next.g + env.heuristic(s_next), next(counter), s_next)
                )
                info["frontiers"] += 1
                info["max_frontier_size"] = max(
                    info["max_frontier_size"], len(frontier)
                )
    else:
        return reconstruct_path(s), -1, info


def render_puzzle(
    ax,
    state: np.ndarray,
    step: int,
    algo_name: str,
    cmap: str = "viridis",
) -> None:
    ax.clear()
    state = np.array(state)
    s = state.shape[0]

    ax.imshow(state, cmap=cmap)
    ax.axis("off")

    for i in range(s + 1):
        ax.plot([-0.5, s - 0.5], [i - 0.5, i - 0.5], color="black", linewidth=2)
        ax.plot([i - 0.5, i - 0.5], [-0.5, s - 0.5], color="black", linewidth=2)

    for i in range(s):
        for j in range(s):
            if state[i, j] != 0:
                ax.text(
                    j,
                    i,
                    str(state[i, j]),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color="white",
                    weight="bold",
                )

    ax.set_title(f"{algo_name} - Step: {step}", fontsize=14, pad=10)


def animate_solution(
    env: SlidingTile,
    start_state: State,
    path: list[str],
    algo_name: str = "",
    interval: int = 500,
    cmap: str = "viridis",
) -> FuncAnimation:
    states = [start_state]
    current_state = start_state

    for action in path:
        current_state = env.next_state(current_state, action)
        states.append(current_state)

    fig, ax = plt.subplots(figsize=(6, 6))

    def update(frame) -> list[Any]:
        state_np = np.array(states[frame].board).reshape((env.size, env.size))
        render_puzzle(ax, state_np, frame, algo_name, cmap)
        return []

    anim = FuncAnimation(
        fig,
        update,
        frames=len(states),
        interval=interval,
        repeat=True,
        repeat_delay=8000,
    )

    return anim


def print_info(infos):
    pass


def benchmark(algos):
    algo_memory_info = {
        bfs.__name__: {
            "frontier": sys.getsizeof(State),
            "explored": sys.getsizeof(State),
        },
        dfs.__name__: {
            "frontier": sys.getsizeof(State),
            "explored": sys.getsizeof(State),
        },
        ucs.__name__: {
            "frontier": sys.getsizeof(State),
            "explored": sys.getsizeof(State),
        },
        greedybefs.__name__: {
            "frontier": sys.getsizeof((0, 0, State)),
            "explored": sys.getsizeof(State),
        },
        astar.__name__: {
            "frontier": sys.getsizeof((0, 0, State)),
            "explored": sys.getsizeof(State),
        },
    }
    infos = {}
    for algo in algos:
        env = SlidingTile(size=puzzle_size, seed=4)
        start = time.time()
        path, cost, algo_info = algo(env)
        end = time.time()
        infos[algo.__name__] = {
            "path": path,
            "cost": cost,
            "explored": algo_info["explored"],
            "initial": algo_info["initial"],
            "time": end - start,
            "max_memory": (
                algo_info["max_frontier_size"]
                * algo_memory_info[algo.__name__]["frontier"]
                + algo_info["max_explored_size"]
                * algo_memory_info[algo.__name__]["explored"]
            )
            / 1e6,
            "max_frontier_size": algo_info["max_frontier_size"],
            "max_explored_size": algo_info["max_explored_size"],
        }

    print(
        f"{'Algorithm':<15} {'Cost':<12} {'Nodes':<12} {'Time (s)':<12} {'Max Mem (MB)':<15} {'Max Frontier':<15}"
    )
    for algo in algos:
        name = algo.__name__
        print(
            f"{name:<15} {infos[name]['cost']:<12} {infos[name]['explored']:<12} {str(round(infos[name]['time'], 5)):<12} {str(round(infos[name]['max_memory'], 2)):<15} {infos[name]['max_frontier_size']:<15}"
        )

    return infos


if __name__ == "__main__":
    puzzle_size = 3

    algos = [bfs, dfs, ucs, greedybefs, astar]

    infos = benchmark(algos)

    animate = input("\nWatch animations? [Y/n]: ").strip().lower() != "n"
    if not animate:
        exit()

    anim_seconds = 5
    algo_intervals = {}
    for algo in algos:
        algo_intervals[algo.__name__] = (
            anim_seconds * 1000 // len(infos[algo.__name__]["path"])
        )

    for algo in algos:
        env = SlidingTile(size=puzzle_size, seed=4)
        anim = animate_solution(
            env,
            infos[algo.__name__]["initial"],
            infos[algo.__name__]["path"],
            algo_name=algo.__name__,
            interval=algo_intervals[algo.__name__],
            cmap="viridis",
        )
        plt.show()
