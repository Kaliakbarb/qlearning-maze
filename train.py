from gridworld import GridWorld
from qlearning import QAgent, greedy_path, train


def main():
    env = GridWorld()
    agent = QAgent()
    rewards = train(env, agent, episodes=500)

    chunk = 50
    for i in range(0, len(rewards), chunk):
        avg = sum(rewards[i:i + chunk]) / len(rewards[i:i + chunk])
        print(f"episodes {i:4d}-{i + chunk - 1:4d}   avg reward {avg:6.2f}")

    path = greedy_path(env, agent)
    print(f"\ngreedy path length: {len(path) - 1} steps")
    print(env.render(path))


if __name__ == "__main__":
    main()
