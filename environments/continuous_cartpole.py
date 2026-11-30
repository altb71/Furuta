import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ContinuousCartPoleEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        cart_mass=1.0,
        pole_mass=0.1,
        pole_length=0.5,
        pole_inertia=None,
        gravity=9.81,
        max_force=20.0,
        dt=0.02,
        integrator="rk4",
        max_episode_steps=300,
        reset_mode="random",
    ):

        super().__init__()

        # ====================================================
        # Physikalische Parameter
        # ====================================================

        self.cart_mass = float(cart_mass)
        self.pole_mass = float(pole_mass)
        self.pole_length = float(pole_length)
        self.gravity = float(gravity)
        self.max_force = float(max_force)
        self.dt = float(dt)
        self.reset_mode = reset_mode

        if pole_inertia is None:
            self.pole_inertia = (
                self.pole_mass
                * self.pole_length**2
                / 12.0
            )
        else:
            self.pole_inertia = float(pole_inertia)

        self.integrator = integrator
        self.max_episode_steps = max_episode_steps

        # ====================================================
        # Observation
        #
        # [x, x_dot, sin(theta), cos(theta), theta_dot]
        # ====================================================

        self.observation_space = spaces.Box(
            low=np.array(
                [
                    -5.0,
                    -10.0,
                    -1.0,
                    -1.0,
                    -20.0,
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    5.0,
                    10.0,
                    1.0,
                    1.0,
                    20.0,
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

        # ====================================================
        # Aktion
        #
        # u ∈ [-1,+1]
        # ====================================================

        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.state = None
        self.step_count = 0

    # ========================================================
    # Hilfsfunktion: interner Zustand -> Observation
    # ========================================================

    def get_observation(self):

        x, x_dot, theta, theta_dot = self.state

        return np.array(
            [
                x,
                x_dot,
                np.sin(theta),
                np.cos(theta),
                theta_dot,
            ],
            dtype=np.float32,
        )

    # ========================================================
    # Nichtlineare Dynamik
    # ========================================================

    def dynamics(self, state, force):

        x, x_dot, theta, theta_dot = state

        m = self.pole_mass
        M = self.cart_mass
        r = self.pole_length/2.0
        J = self.pole_inertia
        g = self.gravity

        c = np.cos(theta)
        s = np.sin(theta)

        # M(q)
        mass_matrix = np.array(
            [
                [M + m, -m * r * c],
                [-m * r * c, J + m * r**2],
            ],
            dtype=np.float64,
        )

        # Nichtlineare Terme
        h = np.array(
            [
                m * r * s * theta_dot**2,
                -m * g * r * s,
            ],
            dtype=np.float64,
        )

        rhs = np.array(
            [
                force,
                0.0,
            ],
            dtype=np.float64,
        )

        q_ddot = np.linalg.solve(
            mass_matrix,
            rhs - h,
        )

        return np.array(
            [
                x_dot,
                q_ddot[0],
                theta_dot,
                q_ddot[1],
            ],
            dtype=np.float64,
        )

    # ========================================================
    # RK4
    # ========================================================

    def rk4_step(self, state, force):

        dt = self.dt

        k1 = self.dynamics(state, force)

        k2 = self.dynamics(
            state + 0.5 * dt * k1,
            force,
        )

        k3 = self.dynamics(
            state + 0.5 * dt * k2,
            force,
        )

        k4 = self.dynamics(
            state + dt * k3,
            force,
        )

        return state + (
            dt / 6.0
            * (
                k1
                + 2.0 * k2
                + 2.0 * k3
                + k4
            )
        )

    # ========================================================
    # Reset
    # ========================================================

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.step_count = 0

        # --------------------------------------------------------
        # Expliziter Zustand hat höchste Priorität
        # --------------------------------------------------------

        if options is not None and "initial_state" in options:

            self.state = np.array(
                options["initial_state"],
                dtype=np.float64,
            )

        # --------------------------------------------------------
        # Stabilisierungstraining
        # --------------------------------------------------------

        elif self.reset_mode == "stabilization":

            self.state = np.array(
                [
                    self.np_random.uniform(-0.5, 0.5),
                    self.np_random.uniform(-0.5, 0.5),
                    self.np_random.uniform(-0.30, 0.30),
                    self.np_random.uniform(-1.0, 1.0),
                ],
                dtype=np.float64,
            )

        # --------------------------------------------------------
        # Swing-up Training
        # --------------------------------------------------------

        elif self.reset_mode == "swingup":

            self.state = np.array(
                [
                    self.np_random.uniform(-0.2, 0.2),
                    self.np_random.uniform(-0.2, 0.2),
                    self.np_random.uniform(
                        np.pi - 0.1,
                        np.pi + 0.1
                    ),
                    self.np_random.uniform(-0.1, 0.1),
                ],
                dtype=np.float64,
            )

        # --------------------------------------------------------
        # bisheriges Random-Training
        # --------------------------------------------------------

        else:

            self.state = np.array(
                [
                    self.np_random.uniform(-0.05, 0.05),
                    self.np_random.uniform(-0.05, 0.05),
                    self.np_random.uniform(-0.10, 0.10),
                    self.np_random.uniform(-0.10, 0.10),
                ],
                dtype=np.float64,
            )

        return self.get_observation(), {}

    # ========================================================
    # Step
    # ========================================================

    def step(self, action):

        self.step_count += 1

        # ----------------------------------------------------
        # Aktion
        # ----------------------------------------------------

        u = float(
            np.clip(
                action[0],
                -1.0,
                1.0,
            )
        )

        force = u * self.max_force

        # ----------------------------------------------------
        # Physik
        # ----------------------------------------------------

        if self.integrator == "rk4":

            self.state = self.rk4_step(
                self.state,
                force,
            )

        elif self.integrator == "euler":

            derivative = self.dynamics(
                self.state,
                force,
            )

            self.state += (
                self.dt * derivative
            )

        else:

            raise ValueError(
                f"Unknown integrator: "
                f"{self.integrator}"
            )

        # ====================================================
        # Swing-up Reward
        # ====================================================

        x = self.state[0]
        x_dot = self.state[1]
        theta = self.state[2]
        theta_dot = self.state[3]

        m = self.pole_mass
        l = self.pole_length
        J = self.pole_inertia
        g = self.gravity

        # ----------------------------------------------------
        # Pendelenergie
        #
        # theta = 0 -> aufrecht
        # theta = pi -> unten
        # ----------------------------------------------------
        if self.reset_mode == "stabilization":
            reward = (
            10.0 * np.cos(theta)
            - 2.0 * theta_dot**2
            - 0.5 * x_dot**2
            - 0.1 * x**2
            - 0.001 * force**2
            )
        else:
            kinetic_energy = (
            0.5
            * J
            * theta_dot**2
            )
            potential_energy = (
                m
                * g
                * l
                * (1.0 - np.cos(theta))
            )

            energy = (
                kinetic_energy
                + potential_energy
            )

            # Energie der aufrechten Position
            target_energy = 0.0

            # ----------------------------------------------------
            # Energiefehler
            # ----------------------------------------------------

            energy_error = (
                energy - target_energy
            )

            # ----------------------------------------------------
            # Reward
            # ----------------------------------------------------

            reward = -(
                0.05 * x**2
                + 0.01 * x_dot**2
                + 0.1 * energy_error**2
                + 0.01 * theta_dot**2
                + 0.001 * force**2
            )

            # ----------------------------------------------------
            # Zusätzlicher Bonus für aufrechte Position
            # ----------------------------------------------------

            upright_bonus = (
                10.0
                * (1.0 + np.cos(theta))
                / 2.0
            )

            reward += upright_bonus
        # ----------------------------------------------------
        # Abbruch
        # ----------------------------------------------------

        terminated = False

        if abs(x) > 5.0:
            terminated = True

        truncated = (
            self.step_count
            >= self.max_episode_steps
        )

        info = {
            "force": force,
            "u": u,
            "energy": energy,
            "theta": theta,
        }

        return (
            self.get_observation(),
            float(reward),
            terminated,
            truncated,
            info,
        )