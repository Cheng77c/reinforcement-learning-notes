# 深度强化学习（王树森）

整理自王树森《深度强化学习》系列课程（[B 站合集](https://space.bilibili.com/128593710/lists/587785?type=series)，
第 8 讲 TRPO 补充自 [YouTube](https://youtu.be/fcSYiyvPjm4)）。课件权威来源：
[wangshusen/DRL](https://github.com/wangshusen/DRL) 的 Slides。在经典方法论基础上引入深度神经网络做函数近似，
是承接 [`../01_经典强化学习方法论`](../01_经典强化学习方法论) 与 [`../03_PPO_RLHF_DPO_GRPO`](../03_PPO_RLHF_DPO_GRPO) 的中间层。

## 阅读顺序

| 文件 | 内容 |
|---|---|
| `01_基本概念` | 强化学习基本概念：状态、动作、策略、回报、价值函数 |
| `02_价值学习` | DQN、价值学习的基本思路 |
| `03_策略学习` | 策略网络、策略学习的基本思路 |
| `04_Actor-Critic` | Actor-Critic 方法 |
| `05_AlphaGo与基于模型的RL` | AlphaGo 原理、基于模型的强化学习 |
| `06_蒙特卡洛` | 蒙特卡洛方法在深度强化学习中的应用 |
| `07_策略梯度与Baseline` | Baseline、REINFORCE with baseline、A2C 及其异同对比 |
| `08_TRPO` | 置信域策略优化 TRPO 完整推导 |

## 重新编译

需要 XeLaTeX（含 `ctex` 宏包），各 `.tex` 导言区自包含，直接编译即可：

```bash
xelatex 01_基本概念.tex
```
