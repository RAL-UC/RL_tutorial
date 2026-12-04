# rl_ex3_sac.py - Miguel Torres-Torriti (c) 2026.12.01
#
# Inverted pendulum using...
#
#    MuJoCo + SB3's SAC RL agent
#
# This example shows the use of the traditional OpenAI Gym 
# and the SB3 vector environment and the SAC agent.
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
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env #B

print('Creating the MuJoCo Inverted Pendulum environment...')
#env = gym.make('InvertedPendulum-v5', render_mode="human", reset_noise_scale=0.0) #A
vec_env = make_vec_env('InvertedPendulum-v5', n_envs=8) #B

print('Creating the model for the RL SAC agent...')
#model = SAC('MlpPolicy', env, verbose=1) #A
#vec_env = model.get_env() #A
model = SAC('MlpPolicy', vec_env, verbose=1) #B

print('Training the RL SAC agent...')
model.learn(total_timesteps=50_000, progress_bar = True)

print('Saving the trained RL SAC agent...')
model.save('sac_InvertedPendulum')
del model # remove to demonstrate saving and loading
model = SAC.load('sac_InvertedPendulum')


print('Testing the RL SAC agent...')
obs = vec_env.reset()
for i in range(1000):
    actions, _states = model.predict(obs, deterministic=True)
    obs, reward, dones, info = vec_env.step(actions)
    vec_env.render("human")

env.close()