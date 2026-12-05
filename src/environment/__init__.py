"""
8-Ball Pool RL Environment.

This package provides a physics-based pool simulation for reinforcement learning.

Usage (with GUI):
    from environment import PoolEnvironment

    env = PoolEnvironment()
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step([45.0, 0.5])
    env.render()

Usage (headless for RL training):
    from environment import PoolEnvRL, PoolActorCritic, PoolTrainer

    env = PoolEnvRL()
    model = PoolActorCritic()
    trainer = PoolTrainer(model)
    trainer.train(env, num_episodes=1000)
"""

from .ball import Ball, BallType
from .table import Table, Pocket, Wall
from .physics import PhysicsEngine
from .pool_env import PoolEnvironment, GameState, Player, GameInfo
from .pool_env_rl import PoolEnvRL
from .physics_fast import FastPoolEnv, FastPhysics
from .physics_numba import NumbaPoolEnv
from .pool_agent import PoolActorCritic, PoolTrainer

__all__ = [
    'PoolEnvironment',
    'PoolEnvRL',
    'NumbaPoolEnv',
    'PoolActorCritic',
    'PoolTrainer',
    'Ball',
    'BallType',
    'Table',
    'Pocket',
    'Wall',
    'PhysicsEngine',
    'GameState',
    'Player',
    'GameInfo',
    'FastPoolEnv',
    'FastPhysics',
]
