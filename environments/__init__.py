from gymnasium.envs.registration import register

'''register(
    id="ContinuousCartPole-v0",
    entry_point="environments.continuous_cartpole:ContinuousCartPoleEnv",
)'''
register(
    id="ContinuousFuruta-v0",
    entry_point="environments.continuous_furuta:ContinuousFurutaEnv",
)

