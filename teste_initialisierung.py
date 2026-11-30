from multiprocessing.util import info

from QValueCallback import QValueCallback
import gymnasium as gym
import environments
import numpy as np

from stable_baselines3 import SAC


env = gym.make(
    #"ContinuousCartPole-v0",
    "ContinuousFuruta-v0",
    reset_mode="swingup",
)



# ============================================================
# SAC
# ============================================================

model = SAC(
    "MlpPolicy",
    env,

    policy_kwargs=dict(
        net_arch=[64, 64]
    ),

    learning_rate=3e-4,

    batch_size=256,

    buffer_size=100_000,

    learning_starts=5_000,

    gamma=0.99,

    tau=0.005,

    ent_coef="auto",

    verbose=1,
)
actor = model.actor

for name, param in actor.named_parameters():
    print(f"{name:30s} {str(tuple(param.shape)):15s} "
          f"mean={param.mean().item():+.5f} "
          f"std={param.std().item():.5f}")

env.close()