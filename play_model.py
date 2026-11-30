import gymnasium as gym
import environments
import numpy as np

from stable_baselines3 import SAC


# ============================================================
# Einstellungen
# ============================================================

#MODEL_FILE = "furuta_swingup_sac.zip"#"cartpole_swingup_sac.zip"
MODEL_FILE = "furuta_swingup_finetuned"

N_STEPS = 150


# ============================================================
# Environment und trainiertes Modell laden
# ============================================================

env = gym.make("ContinuousFuruta-v0")

model = SAC.load(MODEL_FILE)


# ============================================================
# Episode starten
# ============================================================


obs, info = env.reset(
    options={
        "initial_state": [
            0.,    # x
            0.0,    # x_dot
            np.pi,    # theta
            0.0     # theta_dot
        ]
    }
)

print("Startzustand:")
print([np.arctan2(obs[0], obs[1]), np.arctan2(obs[3], obs[4])])

print("\nStarte Regelung...\n")


# ============================================================
# Regelkreis
# ============================================================

for k in range(N_STEPS):

    # --------------------------------------------------------
    # SAC berechnet Stellgröße
    # --------------------------------------------------------

    action, _ = model.predict(
        obs,
        deterministic=True
    )
    #action = np.array([0.0], dtype=np.float32)

    # --------------------------------------------------------
    # System einen Zeitschritt weiterrechnen
    # --------------------------------------------------------
    obs, reward, terminated, truncated, info = env.step(action)

    # --------------------------------------------------------
    # Ausgabe
    # --------------------------------------------------------

    theta1 = np.arctan2(obs[0], obs[1])
    theta1_dot = obs[2]
    theta2 = np.arctan2(obs[3], obs[4])
    theta2_dot = obs[5]

    
    u = action[0]
    force = info["force"]

    '''print(
        f"{k:4d} | "
        f"x={x:7.3f} | "
        f"xdot={x_dot:7.3f} | "
        f"theta={theta:7.3f} | "
        f"thetadot={theta_dot:7.3f} | "
        f"u={u:6.3f} | "
        f"F={force:7.3f}"
    )'''
    print(
        f"{k:4d}  "
        f"{theta1:7.3f}  "
        f"{theta1_dot:7.3f}  "
        f"{theta2:7.3f}  "
        f"{theta2_dot:7.3f}  "
        f"{u:6.3f}  "
        f"{force:7.3f}"
    )
    if terminated or truncated:
        print("\nEpisode beendet.")
        break


env.close()