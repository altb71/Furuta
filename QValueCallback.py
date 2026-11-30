from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import torch


class QValueCallback(BaseCallback):

    def __init__(self, env, verbose=0):
        super().__init__(verbose)
        self.test_env = env

    def _on_step(self) -> bool:

        # Nur alle 1000 Trainingsschritte ausgeben
        if self.num_timesteps % 1000 != 0:
            return True

        # Beispielzustand
        th1 = 0.1
        th1_dot = 0.0

        th2 = 0.1
        th2_dot = 0.0

        obs = np.array([
            np.sin(th1),
            np.cos(th1),
            th1_dot,
            np.sin(th2),
            np.cos(th2),
            th2_dot
        ], dtype=np.float32)

        # Beispielaktion
        action = np.array([0.0], dtype=np.float32)

        # Tensor erzeugen
        obs_tensor = torch.tensor(
            obs,
            dtype=torch.float32,
            device=self.model.device
        ).unsqueeze(0)

        action_tensor = torch.tensor(
            action,
            dtype=torch.float32,
            device=self.model.device
        ).unsqueeze(0)

        # Q1 und Q2 berechnen
        with torch.no_grad():

            q1, q2 = self.model.critic(
                obs_tensor,
                action_tensor
            )

        print(
            f"Step {self.num_timesteps:7d}: "
            f"Q1={q1.item():8.3f}, "
            f"Q2={q2.item():8.3f}"
        )

        return True