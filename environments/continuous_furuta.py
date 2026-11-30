import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ContinuousFurutaEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        gravity = 9.80665,
        m1  = 122.2e-3,
        J1zz = 11270.84e-9, # from CAD
        J2xx = 0,
        J2yy = 0,
        J2zz = 0,
        l1 = 0.027248,
        L1 = 0.09 - 9e-3/2,
        b1 = 1e-6, # TODO: Measure
        m2 = 28e-3,
        r2 = 9e-3/2,
        L2 = 161e-3,
        b2 = 4.4e-05, # TODO: Measure
        max_episode_steps=300,
        reset_mode="random",
        rk4_calls = 0
    ):
        super().__init__()

        # ====================================================
        # Physikalische Parameter
        # ====================================================

        self.gravity = float(gravity)

        self.m1 = float(m1)
        self.J1zz = float(J1zz)
        self.l1 = float(l1)
        self.L1 = float(L1)
        self.b1 = float(b1)

        self.m2 = float(m2)
        self.r2 = float(r2)
        self.L2 = float(L2)
        self.l2 = float(L2/2)
        self.b2 = float(b2)
        self.J2xx = float(1/2 * m2 * r2**2)
        self.J2yy = float(1/4 * m2 * r2**2 + 1/12 * m2 * L2**2)
        self.J2zz = float(1/4 * m2 * r2**2 + 1/12 * m2 * L2**2)
        self.b2 = 4.4e-05 # from measurement
        self.max_force=0.10
        self.dt=0.02
        self.integrator="rk4"
        self.max_episode_steps=max_episode_steps
        self.reset_mode = reset_mode
        self.rk4_calls = rk4_calls

        # ====================================================
        # Observation
        #
        # [x, x_dot, sin(theta), cos(theta), theta_dot]
        # ====================================================

        self.observation_space = spaces.Box(
            low=np.array(
                [
                    -1.0,
                    -1.0,
                    -20.0,
                    -1.0,
                    -1.0,
                    -20.0,
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    1.0,
                    1.0,
                    20.0,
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

        theta1, theta1_dot, theta2, theta2_dot = self.state

        return np.array(
            [
                np.sin(theta1),
                np.cos(theta1),
                theta1_dot,
                np.sin(theta2),
                np.cos(theta2),
                theta2_dot,
            ],
            dtype=np.float32,
        )

    # ========================================================
    # Nichtlineare Dynamik
    # ========================================================

    def dynamics(self, state, force):

        theta1, theta1_dot, theta2, theta2_dot = state

        m1 = self.m1
        m2 = self.m2
        l1 = self.l1
        l2 = self.l2
        L1 = self.L1
        J1zz = self.J1zz
        J2xx = self.J2xx
        J2yy = self.J2yy
        J2zz = self.J2zz
        g = self.gravity
        b1 = self.b1
        b2 = self.b2
                        

        c2 = -np.cos(theta2)
        s2 = -np.sin(theta2)
        s22 = np.sin(2*theta2)

        # M(q)
        mass_matrix = np.array(
            [
                [J1zz+m1*l1**2+m2*L1**2+(J2yy+m2*l2**2)*s2**2+J2xx*c2**2,  m2*L1*l2*c2],
                [m2*L1*l2*c2,m2*l2**2+J2zz],
            ],
            dtype=np.float64,
        )
        # Nichtlineare Terme
        h = np.array(
            [
                -m2*L1*l2*s2*theta2_dot**2+theta1_dot*theta2_dot*s22*(m2*l2**2+J2yy-J2xx)+b1*theta1_dot,
                0.5*theta1_dot**2*s22*(-m2*l2**2-J2yy+J2xx)+b2*theta2_dot+g*m2*l2*s2],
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
                theta1_dot,
                q_ddot[0],
                theta2_dot,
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

        theta1 = self.state[0]
        theta1_dot = self.state[1]
        theta2 = self.state[2]
        theta2_dot = self.state[3]

        m1 = self.m1
        m2 = self.m2
        l1 = self.l1
        l2 = self.l2
        J1 = self.J1zz
        J2 = self.J2zz
        g = self.gravity

        # ----------------------------------------------------
        # Pendelenergie
        #
        # theta = 0 -> aufrecht
        # theta = pi -> unten
        # ----------------------------------------------------
        if self.reset_mode == "stabilization":
            reward = (
            10.0 * np.cos(theta2)
            - 2.0 * theta2_dot**2
            - 0.5 * theta1_dot**2
            - 0.1 * theta1**2
            - 0.1 * force**2
            )
        else:
            kinetic_energy = (
            0.5
            * J2
            * theta2_dot**2
            )
            potential_energy = (
                m2
                * g
                * l2
                * (np.cos(theta2) - 1.0) # korrigiert, damit die Energie der aufrechten Position 0 ist
            )
            energy = (
                kinetic_energy
                + potential_energy
)
            # Energie der aufrechten Position
            target_energy = 0.0
            # Energiefehler
            energy_error = (
                energy - target_energy
            )
            # ------------- Reward --------------------------------
            reward = -(
                0.05 * theta1**2
                + 0.01 * theta1_dot**2
                + 0.1 * energy_error**2
                + 0.01 * theta2_dot**2
                + 0.001 * force**2
            )
            # --- Zusätzlicher Bonus für aufrechte Position---------
            upright_bonus = (
                10.0
                * (1.0 + np.cos(theta2))
                / 2.0
            )
            reward += upright_bonus
            self.rk4_calls += 1
        # ----------------------------------------------------
        # Abbruch
        # ----------------------------------------------------

        terminated = False

        if abs(theta1) > 15.0:
            terminated = True

        truncated = (
            self.step_count
            >= self.max_episode_steps
        )

        info = {
            "force": force,
            "u": u,
            "energy": energy,
            "theta1": theta1,
            "theta2": theta2,
        }

        return (
            self.get_observation(),
            float(reward),
            terminated,
            truncated,
            info,
        )