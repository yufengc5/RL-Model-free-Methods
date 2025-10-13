import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from Grid import RussellGrid
from utils import print_policy
import time

# Q-learning

env = RussellGrid()
env.reset()

# Q-values inicialization
Q = np.zeros([env.observation_space.n, env.action_space.n])*np.random.rand(env.observation_space.n, env.action_space.n)
gamma = 0.999

# You can change these values to see how they affect the results
lr=0.01
#epsilon = 0.2
#epsilon = 1

epsilon_start = 0.2
epsilon_end = 0.01
epsilon = epsilon_start

G = 0

start_train = time.time()
print('Training...')

for episode in range(1, 10001):
    # Uncomment for epsilon decay
    #epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * (episode / 10000))
    # TODO: Implement the Q-learning algorithm that decides actions using the epsilon-greedy policy
    state = env.reset()
    terminated = False
    while not terminated:
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state])
        next_state, reward, terminated, _, _ = env.step(action)

        # Quan l'episodi acaba, no fem la maximització sobre l'estat següent
        Q[state, action] += lr * (reward + (not terminated) * gamma * np.max(Q[next_state]) - Q[state, action])
        state = next_state
        G += reward
    
    # End TODO

    # Every 500 episodes, print the average collected reward during training (stored in variable G)
    if episode % 500 == 0:
        print('Episode {} Total Reward: {}'.format(episode,G/500), 'Epsilon =', epsilon, 'lr =', lr)
        G=0

print('End training...')
end_train = time.time()
print('Training time:', end_train - start_train, 'seconds')

print('Visualizing policy...')
# Create and print policy and V for valid states
policy = np.zeros((env.world_row,env.world_col))
V = np.zeros((env.world_row,env.world_col))
policy[0,3]=-1  # Special value for terminal state
policy[1,3]=-1  # Special value for terminal state
policy[1,1]=-1  # Not defined for non-valid states

state = np.nditer(env.map, flags=['multi_index'])
while not state.finished:
    if env.map[state.multi_index]==0:
        policy[state.multi_index] = np.argmax(Q[env.cell_id(state.multi_index)])
        V[state.multi_index]= np.max(Q[env.cell_id(state.multi_index)])
    state.iternext()

print_policy(policy,V)


print('Visualizing episodes...')
# Let's test your policy!
for i in range(10):
    state = env.reset()
    env.render()
    done = None
    while done != True:
        action = np.argmax(Q[state])
        state, reward, done, _, info = env.step(action)
        env.render()

start_test = time.time()
print('Collecting reward of the policy while testing (no exploration)...')
G=0
# Now let's see how much reward your policy can collect in 1000 episodes
for i in range(1000):
    state = env.reset()
    done = None
    while done != True:
        action = np.argmax(Q[state])
        state, reward, done, _, info = env.step(action)
        G = G + reward
print('Average reward of the policy while testing:', G/1000)

print_policy(policy,V)
end_test = time.time()
print('Testing time:', end_test - start_test, 'seconds')

print(V)
