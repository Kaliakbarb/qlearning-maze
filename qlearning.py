"""Tabular Q-learning with an epsilon-greedy policy."""
import random
from collections import defaultdict

from gridworld import ACTIONS


class QAgent:
    def __init__(self, alpha=0.5, gamma=0.95, epsilon=1.0, epsilon_decay=0.997, epsilon_min=0.05):
        self.q = defaultdict(float)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

    def act(self, state, greedy=False):
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACTIONS)
        qs = [self.q[(state, a)] for a in ACTIONS]
        best = max(qs)
        best_actions = [a for a, v in zip(ACTIONS, qs) if v == best]
        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, done):
        target = reward if done else reward + self.gamma * max(self.q[(next_state, a)] for a in ACTIONS)
        self.q[(state, action)] += self.alpha * (target - self.q[(state, action)])

    def decay(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train(env, agent, episodes=500, max_steps=200):
    rewards = []
    for ep in range(episodes):
        state = env.reset()
        total = 0.0
        for _ in range(max_steps):
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total += reward
            if done:
                break
        agent.decay()
        rewards.append(total)
    return rewards


def greedy_path(env, agent, max_steps=200):
    state = env.reset()
    path = [state]
    for _ in range(max_steps):
        action = agent.act(state, greedy=True)
        state, _, done = env.step(action)
        path.append(state)
        if done:
            break
    return path
