# qlearning-maze

A tabular Q-learning agent that learns to solve a fixed grid maze
through trial and error - no supervised labels, just a `-0.1` step
penalty and a `+10` reward at the goal.

    python train.py

Prints the average reward per 50-episode bucket (watch it climb from
deeply negative to positive as the agent stops bumping into walls and
starts taking the short way), then renders the greedy path it settled
on through the maze.

## How it learns

Standard off-policy TD control: `Q(s,a) += alpha * (r + gamma *
max_a' Q(s',a') - Q(s,a))`, epsilon-greedy exploration decaying from
1.0 down to 0.05 over training so it explores early and exploits
late.
