"""
Othello/Reversi environment for RL.
8x8 board, dense rewards from piece flips.
"""
import numpy as np
from typing import Tuple, List, Optional
from enum import IntEnum


class Player(IntEnum):
    BLACK = 1
    WHITE = -1
    EMPTY = 0


class OthelloEnv:
    """
    Othello game environment.

    State: 8x8 board with -1 (white), 0 (empty), 1 (black)
    Actions: 0-63 (row * 8 + col), or 64 for pass

    Rewards:
        - Intermediate: piece differential after each move
        - Terminal: +1 win, -1 loss, 0 draw
    """

    DIRECTIONS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),          (0, 1),
        (1, -1),  (1, 0), (1, 1)
    ]

    def __init__(self, board_size: int = 8):
        self.board_size = board_size
        self.board = np.zeros((board_size, board_size), dtype=np.int8)
        self.current_player = Player.BLACK
        self.done = False
        self.winner = None
        self.move_count = 0
        self.pass_count = 0  # Consecutive passes

    def reset(self) -> np.ndarray:
        """Reset to starting position."""
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int8)

        # Starting position (center 4 pieces)
        mid = self.board_size // 2
        self.board[mid-1, mid-1] = Player.WHITE
        self.board[mid-1, mid] = Player.BLACK
        self.board[mid, mid-1] = Player.BLACK
        self.board[mid, mid] = Player.WHITE

        self.current_player = Player.BLACK
        self.done = False
        self.winner = None
        self.move_count = 0
        self.pass_count = 0

        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """
        Get state representation.
        Returns 3 channels: current player pieces, opponent pieces, valid moves
        """
        if self.current_player == Player.BLACK:
            own = (self.board == Player.BLACK).astype(np.float32)
            opp = (self.board == Player.WHITE).astype(np.float32)
        else:
            own = (self.board == Player.WHITE).astype(np.float32)
            opp = (self.board == Player.BLACK).astype(np.float32)

        # Valid moves channel
        valid = np.zeros((self.board_size, self.board_size), dtype=np.float32)
        for move in self.get_valid_moves():
            if move < 64:
                r, c = move // 8, move % 8
                valid[r, c] = 1.0

        return np.stack([own, opp, valid], axis=0)

    def get_valid_moves(self) -> List[int]:
        """Get list of valid move indices (0-63, or 64 for pass)."""
        moves = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                if self._is_valid_move(r, c):
                    moves.append(r * 8 + c)

        if not moves:
            moves = [64]  # Pass

        return moves

    def _is_valid_move(self, row: int, col: int) -> bool:
        """Check if move is valid."""
        if self.board[row, col] != Player.EMPTY:
            return False

        # Check if move flips any pieces
        for dr, dc in self.DIRECTIONS:
            if self._count_flips(row, col, dr, dc) > 0:
                return True

        return False

    def _count_flips(self, row: int, col: int, dr: int, dc: int) -> int:
        """Count pieces that would be flipped in one direction."""
        r, c = row + dr, col + dc
        count = 0

        # Move along direction while seeing opponent pieces
        while 0 <= r < self.board_size and 0 <= c < self.board_size:
            if self.board[r, c] == -self.current_player:
                count += 1
                r += dr
                c += dc
            elif self.board[r, c] == self.current_player:
                return count  # Found our piece, flips are valid
            else:
                return 0  # Empty square, no flips

        return 0  # Reached edge, no flips

    def _do_flips(self, row: int, col: int):
        """Flip all pieces from a move."""
        for dr, dc in self.DIRECTIONS:
            flips = self._count_flips(row, col, dr, dc)
            if flips > 0:
                r, c = row + dr, col + dc
                for _ in range(flips):
                    self.board[r, c] = self.current_player
                    r += dr
                    c += dc

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take action.

        Args:
            action: 0-63 for board position, 64 for pass

        Returns:
            state, reward, done, info
        """
        valid_moves = self.get_valid_moves()

        # Handle invalid move
        if action not in valid_moves:
            # Return large negative reward for invalid move
            return self._get_state(), -10.0, True, {
                'invalid': True,
                'winner': -self.current_player
            }

        if action == 64:
            # Pass
            self.pass_count += 1
        else:
            # Make move
            row, col = action // 8, action % 8
            self.board[row, col] = self.current_player
            self._do_flips(row, col)
            self.pass_count = 0

        self.move_count += 1

        # No intermediate rewards - only terminal rewards
        reward = 0.0

        # Switch player
        self.current_player = -self.current_player

        # Check if game is over
        if self.pass_count >= 2 or np.sum(self.board == Player.EMPTY) == 0:
            self.done = True
            black_count = np.sum(self.board == Player.BLACK)
            white_count = np.sum(self.board == Player.WHITE)

            if black_count > white_count:
                self.winner = Player.BLACK
            elif white_count > black_count:
                self.winner = Player.WHITE
            else:
                self.winner = None  # Draw

            # Terminal reward (from perspective of player who just moved)
            prev_player = -self.current_player
            if self.winner == prev_player:
                reward += 1.0
            elif self.winner == -prev_player:
                reward -= 1.0
            # Draw: no additional reward

        return self._get_state(), reward, self.done, {
            'winner': self.winner,
            'black': int(np.sum(self.board == Player.BLACK)),
            'white': int(np.sum(self.board == Player.WHITE)),
            'move_count': self.move_count,
        }

    def render(self) -> str:
        """Return string representation of board."""
        symbols = {Player.BLACK: 'X', Player.WHITE: 'O', Player.EMPTY: '.'}
        lines = ['  a b c d e f g h']
        for r in range(self.board_size):
            row_str = f'{r+1} '
            row_str += ' '.join(symbols[self.board[r, c]] for c in range(self.board_size))
            lines.append(row_str)

        black = np.sum(self.board == Player.BLACK)
        white = np.sum(self.board == Player.WHITE)
        lines.append(f'Black: {black}  White: {white}')
        lines.append(f'Current: {"Black" if self.current_player == Player.BLACK else "White"}')

        return '\n'.join(lines)

    def clone(self) -> 'OthelloEnv':
        """Create a copy of the environment."""
        env = OthelloEnv(self.board_size)
        env.board = self.board.copy()
        env.current_player = self.current_player
        env.done = self.done
        env.winner = self.winner
        env.move_count = self.move_count
        env.pass_count = self.pass_count
        return env


class OthelloSelfPlay:
    """
    Self-play environment for training.
    Plays games between two policies.
    """

    def __init__(self):
        self.env = OthelloEnv()

    def play_game(self, policy1, policy2, deterministic: bool = False) -> List[dict]:
        """
        Play a game between two policies.

        Returns list of (state, action, reward, next_state, done) for each player.
        """
        state = self.env.reset()

        trajectories = {Player.BLACK: [], Player.WHITE: []}
        policies = {Player.BLACK: policy1, Player.WHITE: policy2}

        while not self.env.done:
            player = self.env.current_player
            policy = policies[player]

            valid_moves = self.env.get_valid_moves()
            action = policy(state, valid_moves, deterministic)

            next_state, reward, done, info = self.env.step(action)

            trajectories[player].append({
                'state': state.copy(),
                'action': action,
                'reward': reward,
                'next_state': next_state.copy(),
                'done': done,
                'valid_moves': valid_moves,
            })

            state = next_state

        # Adjust final rewards based on game outcome
        winner = self.env.winner
        for player in [Player.BLACK, Player.WHITE]:
            if trajectories[player]:
                if winner == player:
                    trajectories[player][-1]['reward'] += 1.0
                elif winner == -player:
                    trajectories[player][-1]['reward'] -= 1.0

        return trajectories


if __name__ == "__main__":
    # Quick test
    env = OthelloEnv()
    state = env.reset()
    print(env.render())
    print(f"\nState shape: {state.shape}")
    print(f"Valid moves: {env.get_valid_moves()}")

    # Play random game
    import random
    while not env.done:
        moves = env.get_valid_moves()
        action = random.choice(moves)
        state, reward, done, info = env.step(action)
        print(f"\nAction: {action}, Reward: {reward:.2f}")
        print(env.render())

    print(f"\nGame over! Winner: {env.winner}")
