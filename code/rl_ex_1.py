# rl_ex1.py - Miguel Torres-Torriti (c) 2026.12.01
#
# Inverted pendulum using...
#
#    OpenAI Gym/Gymnasium + MuJoCo + no RL agent 
#
# This example is based on:
#
# https://gymnasium.farama.org/introduction/basic_usage/
#
# This example shows the use of the traditional OpenAI Gym/Gymnasium, 
# how to create the environment, and how to step the environment,
# i.e. execute an action on the environment.
#
# We will not create an RL agent in this example. We will difer 
# agents to the next examples. In the next examples the 
# word "model" is reserved for the RL "agent model", not 
# the "simulation dynamics model".
#
# Use lines tagged:
# #A for CartPole-v1
# #B for InvertedPendulum-v5
#
# Check:
# 
# A: https://gymnasium.farama.org/environments/classic_control/cart_pole/
# B: https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/
#
# ================================================================
# Pre-requisites
# 
# Check:
# 
# 01 https://gymnasium.farama.org/index.html
#
#
# https://gymnasium.farama.org/environments/mujoco/
#
# https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/
#
# Prerequisites
#
# 1. MuJoCo
# https://mujoco.readthedocs.io/en/stable/python.html
# pip install mujoco
#
# 2. Gymnasium
# https://gymnasium.farama.org/environments/mujoco/
# pip install gymnasium[mujoco]
#
# 3. Stable Baselines3 (SB3)
# https://stable-baselines3.readthedocs.io/en/master/guide/install.html 
# pip install 'stable-baselines3[extra]'
#
# SB3 will include Pytorch packages
#
# 01 Gymnasium Basic usage
# https://gymnasium.farama.org/introduction/basic_usage/
#
# 02 SB3 Quick Start
# https://stable-baselines3.readthedocs.io/en/master/guide/quickstart.html
# 
# RL Resources
# https://spinningup.openai.com/en/latest/spinningup/rl_intro2.html
# https://stable-baselines3.readthedocs.io/en/master/guide/rl.html
#

import gymnasium as gym

# Print all the environmets that can be created
gym.pprint_registry()

# Create our training environment - a cart with a pole that needs balancing
# Check actions on lines 99-102 before selecting environment A or B:
env = gym.make("CartPole-v1", render_mode="human") # A 
#env = gym.make('InvertedPendulum-v5', render_mode="human", reset_noise_scale=0.0) # B

# Print the environment spec
print(env.spec)
print(env.metadata)

# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, pole angle, vecocity, etc.
# info: extra debugging information (usually not needed for basic learning)

print(f"Starting observation: {observation}")
# Example output: [ 0.01234567 -0.00987654  0.02345678  0.01456789]
# CartPole-v1: [cart_position, cart_velocity, pole_angle, pole_angular_velocity] #A: See https://gymnasium.farama.org/environments/classic_control/cart_pole/
# InvertedPendulum-v5: [cart_position, pole_angle, cart_velocity, pole_angular_velocity] #B: See https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/
 
episode_over = False
total_reward = 0

attempts = 0
max_attempts = 1000
#while not episode_over:
while attempts<max_attempts:
    # Choose an action: 0 = push cart left, 1 = push cart right
    action = env.action_space.sample()  # Random action for now - real agents will be smarter!
    
    action = 0      # A: Use this for CartPole-v1
    #action = [0.0]  # B: Use this for InvertedPendulum-v5
    
    #Don't try to change the initial state... most ready-to-use #environments do not allow this... 
    #custom_state = np.array([0.6,0.6])
    #observation, info = env.reset(options={'qpos': custom_state})
    #Changing how the environment works may need you to create your
    #own environment... See documentation and third-party environments:
    # https://gymnasium.farama.org/introduction/create_custom_env/
    # https://gymnasium.farama.org/environments/third_party_environments/
    #
    
    # Execute the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)
    #print(info)

    # reward: +1 for each step the pole stays upright
    # terminated: True if pole falls too far (agent failed)
    # truncated: True if we hit the time limit (500 steps)

    # Compare Stable Baselines3 (SB3) uses "predict" to select an
    # action given the trained model... and then "step" of a
    # vectorized environment... more about this on the next examples...
    #
    # actions, _states = model.predict(obs, deterministic=True)
    # obs, reward, dones, info = vec_env.step(actions)
    # vec_env.render("human")

    total_reward += reward
    episode_over = terminated or truncated
   
    attempts = attempts + 1

print(f"Episode finished! Total reward: {total_reward}")
env.close()