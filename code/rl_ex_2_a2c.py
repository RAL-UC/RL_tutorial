# rl_ex2_a2c.py - Miguel Torres-Torriti (c) 2026.12.01
#
# Inverted pendulum using...
#
#    MuJoCo + SB3's A2C RL agent
#
# This example shows the use of the traditional OpenAI Gym 
# and the SB3 vector environment.  Additional shows the
# results using the multiple workers (multiprocessing
# instances) to avoid the replay buffer and speed update
# computations.
# 
# Use lines tagged:
# #A for traditional environment with single worker.
# #B for multiple worker environment
#
# Remarks: 
#
# Try  n_envs = {1, 4, 8} and 
#      total_timesteps={1_000, 10_000, 25_000, 50_000} 
#
#
import gymnasium as gym
import numpy as np
from stable_baselines3 import A2C
from stable_baselines3.common.env_util import make_vec_env #B

print('Creating the MuJoCo Inverted Pendulum environment...')
env = gym.make('InvertedPendulum-v5', render_mode="human", reset_noise_scale=0.0) #A
#vec_env = make_vec_env('InvertedPendulum-v5', n_envs=8) #B

print('Creating the model for the RL A2C agent...')
model = A2C('MlpPolicy', env, verbose=1) #A
vec_env = model.get_env() #A
#model = A2C('MlpPolicy', vec_env, verbose=1) #B

print('Training the RL A2C agent...')
model.learn(total_timesteps=10_00, progress_bar = True)

print('Saving the trained RL A2C agent...')
model.save('a2c_InvertedPendulum')
del model # remove to demonstrate saving and loading
model = A2C.load('a2c_InvertedPendulum')


print('Testing the RL A2C agent...')
obs = vec_env.reset()
for i in range(1000):
    actions, _states = model.predict(obs, deterministic=True)
    obs, reward, dones, info = vec_env.step(actions)
    vec_env.render("human")

env.close()