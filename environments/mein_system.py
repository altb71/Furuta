import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register


class MeinSystemEnv(gym.Env):
    """
    Einfaches lineares System 2. Ordnung:

        x[k+1] = A @ x[k] + B @ u[k]

    Zustandsvektor:
        x = [x1, x2]

    Eingangsvektor:
        u = [u]

    Ziel:
        x -> 0
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        # ---------------------------------------------------------
        # Systemmatrix A und Eingangsmatrix B
        # ---------------------------------------------------------

        self.A = np.array([
            [1.0, 0.1],
            [0.0, 1.0]
        ], dtype=np.float32)

        self.B = np.array([
            [0.0],
            [0.1]
        ], dtype=np.float32)

        # Sollzustand
        self.x_ref = np.array(
            [0.0, 0.0],
            dtype=np.float32
        )
        # ---------------------------------------------------------
        # Reward-Gewichte
        # ---------------------------------------------------------

        self.Q = np.diag([1.0, 0.1]).astype(np.float32)
        self.R = np.array([[0.01]], dtype=np.float32)
        # K = [ 7.6045    4.9776 ]
        # ---------------------------------------------------------
        # Action Space
        #
        # Stellgröße u zwischen -1 und +1
        # ---------------------------------------------------------

        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32
        )

        # ---------------------------------------------------------
        # Observation Space
        #
        # x1 und x2 werden hier auf [-10, +10] begrenzt.
        # ---------------------------------------------------------

        self.observation_space = spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32
        )

        # Maximale Anzahl Zeitschritte
        self.max_steps = 200

        self.x = None
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0

        # Zufälliger Anfangszustand
        self.x = self.np_random.uniform(
            low=-1.0,
            high=1.0,
            size=(2,)
        ).astype(np.float32)

        return self.x.copy(), {}

    def step(self, action):

        # Stellgröße
        u = np.asarray(action, dtype=np.float32)

        # Systemdynamik
        self.x = self.A @ self.x + self.B @ u

        self.step_count += 1

        # Regelabweichung
        e = self.x - self.x_ref

        # Kosten
        state_cost = e.T @ self.Q @ e
        control_cost = u.T @ self.R @ u

        # RL maximiert Reward -> negatives Kostenmaß
        reward = -(state_cost + control_cost).item()

        # Episode bei zu großem Zustand abbrechen
        terminated = bool(np.any(np.abs(self.x) > 10.0))

        if terminated:
            reward -= 100.0

        truncated = self.step_count >= self.max_steps

        return (
            self.x.copy(),
            reward,
            terminated,
            truncated,
            {}
        )


# =============================================================
# Environment bei Gymnasium registrieren
# =============================================================

register(
    id="mein_System",
    entry_point=__name__ + ":MeinSystemEnv",
)