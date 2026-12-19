"""用 PPO 训练 HumanoidEnv 保持站立，训练后用 5 个回合做确定性评测。"""
from pathlib import Path

from stable_baselines3 import PPO

from humanoid_env import HumanoidEnv

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ppo_humanoid"
TIMESTEPS = 1_000_000


def evaluate(model, env, episodes=5):
    lengths = []
    for ep in range(episodes):
        obs, info = env.reset()
        total_reward = 0.0
        for i in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                lengths.append(i + 1)
                print(f"第 {ep + 1} 回合：坚持 {i + 1} 步，奖励 {total_reward:.2f}")
                break
    print(f"{episodes} 回合平均坚持步数：{sum(lengths) / len(lengths):.1f}")


if __name__ == "__main__":
    env = HumanoidEnv()
    model = PPO("MlpPolicy", env, seed=0, verbose=1, device="cpu")
    model.learn(total_timesteps=TIMESTEPS)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(str(MODEL_PATH))
    print(f"模型已保存到 {MODEL_PATH}.zip")

    model = PPO.load(str(MODEL_PATH))
    evaluate(model, env)
    env.close()
