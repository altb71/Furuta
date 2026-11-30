import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ContinuousCartPoleEnv(gym.Env):
    """
    Nichtlineares Cart-Pole mit kontinuierlicher Stellgröße.

    Zustand:
        x = [position, velocity, angle, angular_velocity]

    Winkel:
        theta = 0  -> Pendel steht aufrecht

    Aktion:
        u in [-1, +1]

        Daraus wird:
            F = u * max_force

    Dynamik:
        M(q) q_ddot + h(q, q_dot) = [F, 0]^T

    Die Dynamik wird über die Parameter
        cart_mass
        pole_mass
        pole_length
        pole_inertia
        gravity
    definiert.
    """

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
        max_episode_steps=1000,
        seed=None,
    ):

        super().__init__()

        # ----------------------------------------------------
        # Physikalische Parameter
        # ----------------------------------------------------

        self.cart_mass = float(cart_mass)
        self.pole_mass = float(pole_mass)
        self.pole_length = float(pole_length)
        self.gravity = float(gravity)
        self.max_force = float(max_force)
        self.dt = float(dt)

        # Trägheitsmoment um den Schwerpunkt
        if pole_inertia is None:
            # homogener Stab
            self.pole_inertia = (
                self.pole_mass * self.pole_length**2 / 12.0
            )
        else:
            self.pole_inertia = float(pole_inertia)

        self.integrator = integrator
        self.max_episode_steps = max_episode_steps

        # ----------------------------------------------------
        # Zustandsgrenzen
        # ----------------------------------------------------

        # [x, x_dot, theta, theta_dot]
        self.state_low = np.array(
            [
                -5.0,
                -10.0,
                -np.pi,
                -20.0,
            ],
            dtype=np.float32,
        )

        self.state_high = np.array(
            [
                5.0,
                10.0,
                np.pi,
                20.0,
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=self.state_low,
            high=self.state_high,
            dtype=np.float32,
        )

        # ----------------------------------------------------
        # Kontinuierliche Stellgröße
        # ----------------------------------------------------

        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.state = None
        self.step_count = 0

    # ========================================================
    # Dynamik
    # ========================================================

    def dynamics(self, state, force):
        """
        Berechnet:
            d/dt [x, x_dot, theta, theta_dot]

        für das nichtlineare Cart-Pole.

        theta = 0 entspricht aufrecht.
        """

        x, x_dot, theta, theta_dot = state

        m = self.pole_mass
        M = self.cart_mass
        l = self.pole_length
        J = self.pole_inertia
        g = self.gravity

        c = np.cos(theta)
        s = np.sin(theta)

        # ----------------------------------------------------
        # M(q) q_ddot + h(q,q_dot) = [F, 0]
        #
        # M(q):
        #
        # [ M+m       m*l*c ]
        # [ m*l*c     J+m*l² ]
        # ----------------------------------------------------

        mass_matrix = np.array(
            [
                [M + m, m * l * c],
                [m * l * c, J + m * l**2],
            ],
            dtype=np.float64,
        )

        # Nichtlineare Terme
        h = np.array(
            [
                -m * l * s * theta_dot**2,
                -m * g * l * s,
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

        # q_ddot
        q_ddot = np.linalg.solve(
            mass_matrix,
            rhs - h,
        )

        x_ddot = q_ddot[0]
        theta_ddot = q_ddot[1]

        return np.array(
            [
                x_dot,
                x_ddot,
                theta_dot,
                theta_ddot,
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

        if options is not None and "initial_state" in options:

            self.state = np.array(
                options["initial_state"],
                dtype=np.float64
            )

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

        return self.state.astype(np.float32), {}
    
    def set_initial_condition(self, state):
        """
        Setzt den Startzustand für die Simulation.
        """
        self.state = np.array(state, dtype=np.float64)
        self.step_count = 0
        return self.state.astype(np.float32), {}
    # ========================================================
    # Step
    # ========================================================

    def step(self, action):

        self.step_count += 1

        # Aktion [-1,+1]
        u = float(
            np.clip(
                action[0],
                -1.0,
                1.0,
            )
        )

        # Tatsächliche Kraft
        force = u * self.max_force

        # ----------------------------------------------------
        # Integration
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

            self.state = (
                self.state
                + self.dt * derivative
            )

        else:
            raise ValueError(
                f"Unknown integrator: {self.integrator}"
            )

        # ----------------------------------------------------
        # Reward
        # ----------------------------------------------------

        x = self.state[0]
        x_dot = self.state[1]
        theta = self.state[2]
        theta_dot = self.state[3]

        # Quadratische Kosten
        reward = -(
            1.0 * x**2
            + 0.1 * x_dot**2
            + 10.0 * theta**2
            + 0.1 * theta_dot**2
            + 0.001 * force**2
        )

        # ----------------------------------------------------
        # Abbruchbedingungen
        # ----------------------------------------------------

        terminated = False

        if abs(x) > 5.0:
            terminated = True

        if abs(theta) > np.pi / 2:
            terminated = True

        truncated = (
            self.step_count
            >= self.max_episode_steps
        )

        info = {
            "force": force,
            "u": u,
        }

        return (
            self.state.astype(np.float32),
            float(reward),
            terminated,
            truncated,
            info,
        )