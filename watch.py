"""打开 MuJoCo 窗口，看训练好的 PPO 模型控制 humanoid 能坚持多久（最多 15 秒）。"""
import time
from pathlib import Path

import mujoco.viewer
from stable_baselines3 import PPO

from humanoid_env import HumanoidEnv

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ppo_humanoid.zip"


def main():
    model = PPO.load(str(MODEL_PATH))
    env = HumanoidEnv()
    obs, info = env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        # 镜头一开始就能看到机器人全身
        viewer.cam.lookat[:] = [0.0, 0.0, 0.8]
        viewer.cam.distance = 6.0
        viewer.cam.azimuth = 120.0
        viewer.cam.elevation = -15.0

        start = time.time()
        while viewer.is_running() and time.time() - start < 15:
            step_start = time.time()

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            viewer.sync()

            if terminated or truncated:
                print(f"本回合坚持 {env.step_count} 步，自动重置")
                obs, info = env.reset()

            dt = env.model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
