"""Small environments and policies shared by evaluation tests."""
import gymnasium as gym
import numpy as np


class ZeroPolicy:
    def predict(self, obs, deterministic=True):
        if isinstance(obs, dict):
            return np.zeros(6, dtype=np.float32), None
        return np.zeros((len(obs), 1), dtype=np.float32), None


class CameraEpisode(gym.Env):
    """Two frames per step and an identifiable reset frame; auto-reset via SB3."""
    metadata = {"render_modes": ["rgb_array_list"]}
    render_mode = "rgb_array_list"
    camera_fps = 30

    def __init__(self, length, reward):
        self.length = length
        self.reward = reward
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-100., 100., (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.frames = [0]
        return np.zeros(1, dtype=np.float32), {}

    def pop_render_frames(self):
        frames, self.frames = self.frames, []
        return frames

    def step(self, action):
        self.steps += 1
        self.frames.extend([2 * self.steps - 1, 2 * self.steps])
        done = self.steps >= self.length
        info = {"terminal_render_frames": self.frames.copy()} if done else {}
        return np.array([self.steps], dtype=np.float32), self.reward, done, False, info
