import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from Grid import RussellGrid
from utils import print_policy
import time

# Q-learning

env = gym.make("Taxi-v3")
state, _ = env.reset()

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
    state, _ = env.reset()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        # Epsilon-greedy
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state])
            
        next_state, reward, terminated, truncated, _ = env.step(action)
            
        # Quan do l'episodi acaba, no fem la maximització sobre l'estat següent
        Q[state, action] += lr * (reward + (not (terminated or truncated)) * gamma * np.max(Q[next_state]) - Q[state, action])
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

print('Visualizing episodes...')
# Let's test your policy!
for i in range(10):
    state, _ = env.reset()
    env.render()
    done = None
    while done != True:
        action = np.argmax(Q[state])
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        env.render()

start_test = time.time()
print('Collecting reward of the policy while testing (no exploration)...')
G=0
# Now let's see how much reward your policy can collect in 1000 episodes
state, _ = env.reset()
done = False
while not done:
    action = np.argmax(Q[state])
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    G += reward
print('Average reward of the policy while testing:', G/1000)

end_test = time.time()
print('Testing time:', end_test - start_test, 'seconds')
