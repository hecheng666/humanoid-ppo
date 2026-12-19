"""HumanoidEnv：把 MuJoCo 官方 humanoid.xml 包成 Gymnasium 环境。"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

XML_PATH = Path(__file__).resolve().parent / "humanoid.xml"


class HumanoidEnv(gym.Env):
    """观测 = qpos(28) + qvel(27) = 55 维；动作 = 21 个电机控制量，范围 [-1, 1]。"""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)

        obs_size = self.model.nq + self.model.nv
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32
        )
        self.step_count = 0

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        obs = self._get_obs()
        z = self.data.qpos[2]

        # 奖励：躯干越接近初始站立高度 1.282 m 越高，满分 1
        reward = float(1.0 - 2.0 * abs(z - 1.282))
        terminated = bool(z < 0.9)                 # 摔倒，本回合结束
        truncated = bool(self.step_count >= 1000)  # 满 1000 步（虚拟 5 秒）截断
        return obs, reward, terminated, truncated, {}
