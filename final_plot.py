import json

import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    with open("dqn_training_history.json", "r") as f:
        dqn = json.load(f)

    with open("qlearning_training_history.json", "r") as f:
        ql = json.load(f)

    with open("sarsa_training_history.json", "r") as f:
        sarsa = json.load(f)

    plt.plot(dqn["train_returns"], label="DQN")
    plt.plot(ql["train_returns"][:500], label="Q-Learning")
    plt.plot(sarsa["train_returns"][:500], label="SARSA")

    plt.title("Reward Curves")
    plt.grid(True)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.savefig("final_plot.jpg")
    plt.show()
