# MuJoCo Humanoid 站立控制：Gymnasium 封装 + PPO 训练

用 MuJoCo 官方人形模型 `humanoid.xml`，自己封装成 Gymnasium 环境，再用 Stable-Baselines3 的 PPO 算法训练机器人保持站立，并记录训练结果与瓶颈分析。

## 技术栈

- Python 3.13
- MuJoCo 4.2（物理仿真）
- Gymnasium 1.4（环境接口）
- Stable-Baselines3 2.x + PyTorch（PPO 算法）

## 项目结构

```
humanoid-ppo/
├── humanoid.xml          # 官方人形模型：17 个刚体、22 个关节、21 个执行器
├── humanoid_env.py       # Gymnasium 环境封装
├── train.py              # PPO 训练 + 5 回合确定性评测，保存模型
├── watch.py              # 打开 MuJoCo 窗口查看训练好的策略
├── models/ppo_humanoid.zip  # 训练 100 万步得到的模型
├── requirements.txt
└── README.md
```

## 环境设计

| 项目 | 设计 |
|---|---|
| 观测 obs | 55 维 = `qpos`(28) + `qvel`(27)：躯干位置 3 + 四元数 4 + 21 个关节角，以及对应的速度 |
| 动作 action | 21 维，范围 `[-1, 1]`，直接写入 `data.ctrl`（21 个电机控制量） |
| 奖励 reward | `1.0 - 2.0 * abs(z - 1.282)`：躯干高度越接近站立高度 1.282 m 得分越高，满分 1 |
| 回合结束 | 摔倒 `z < 0.9`（terminated）；满 1000 步即虚拟时间 5 秒（truncated） |
| 物理步长 | 0.005 秒（200 Hz） |

## 快速开始

```bash
pip install -r requirements.txt

# 训练 100 万步（CPU 约 12~13 分钟，1300 步/秒），结束后自动评测 5 个回合
python train.py

# 开窗口看训练好的模型（15 秒，摔倒自动重置）
python watch.py
```

## 训练结果

| 训练步数 | 训练 ep_len_mean（平均步数） | 训练 ep_rew_mean（平均奖励） | 确定性评测（步 / 虚拟秒） |
|---|---|---|---|
| 0（不给力矩对照） | — | — | 不到 200 步就摔倒 |
| 30,000 | 131 | 102 | 530 / 2.65 s（单回合，未固定随机种子） |
| 300,000 | 286 | 244 | 244 / 1.22 s（未固定随机种子） |
| 1,000,000 | 323 | 288 | 285 / 1.43 s（seed=0，5 回合结果相同） |

100 万步训练结束时：动作噪声 `std` 从 0.98 降到 0.39，价值预测 `explained_variance` 0.998，`value_loss` 0.33。

## 结果分析：为什么卡在 1.4 秒

这个项目能稳定控制机器人撑 1.4 秒左右，但没能学会站满 5 秒。原因复盘：

1. **任务本身很难**：人形站立是 21 个电机协同控制倒立摆；文献里人形行走通常需要千万步级训练加几千个并行环境，这里是单环境、CPU 上每秒 1300 步。
2. **奖励太简单**：只奖励高度，没有约束身体姿态、晃动速度和关节能耗，策略容易收敛到「撑着晃一会儿就倒」的局部最优。
3. **PPO 更新步子偏大**：日志里 `approx_kl` 约 0.29、`clip_fraction` 约 0.71（一般希望 approx_kl 在 0.02 以内），默认超参不是给人形任务的。

## 下一步改进方向

- 用 `SubprocVecEnv` / `DummyVecEnv` 并行多个环境，提高采样吞吐；
- 调小学习率（如 1e-4）或 `n_epochs`（10 → 3~5），让 PPO 更新更稳；
- 奖励加入躯干竖直程度、关节速度惩罚、动作幅度惩罚；
- 换更简单的环境（如 Hopper）快速验证算法效果，或使用 Isaac Gym 等 GPU 并行仿真。
