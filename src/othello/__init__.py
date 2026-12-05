"""
Othello/Reversi RL environment and agent.
"""
from .othello_env import OthelloEnv, Player, OthelloSelfPlay
from .othello_agent import OthelloNet, OthelloTrainer, play_vs_random

__all__ = [
    'OthelloEnv',
    'Player',
    'OthelloSelfPlay',
    'OthelloNet',
    'OthelloTrainer',
    'play_vs_random',
]
