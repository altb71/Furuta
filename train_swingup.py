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


# ============================================================
# Training
# ============================================================


callback = QValueCallback(env)


from stable_baselines3 import SAC

for run in range(5):

    print(f"\n===== Training {run+1} =====")

    # Environment neu erzeugen
    env = gym.make("ContinuousFuruta-v0")

    # NEUES SAC-Modell → zufällige neue Gewichte
    model = SAC(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            net_arch=[256, 256]
            ),
        learning_rate=3e-4,
        buffer_size=100_000,
        batch_size=64,
        gamma=0.99,
        tau=0.005,
        verbose=1,
    )

    # Training
    model.learn(
        total_timesteps=100_000,
        callback=callback
        )
    print("RK4-Aufrufe:", env.unwrapped.rk4_calls)    
    # Modell speichern
    model.save(f"furuta_run100k_{run+1}")

    env.close()

'''
model.learn(
    total_timesteps=100_000,
    callback=callback
)

print("RK4-Aufrufe:", env.get_counts())

# ============================================================
# Speichern
# ============================================================

model.save(
    "furuta_swingup_sac_1"
)
env.close()'''