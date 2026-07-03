# PPO → RLHF → DPO → GRPO：大模型对齐算法

整理自 B 站 [PPO/RLHF 系列](https://space.bilibili.com/675505667/lists/6521383)视频，覆盖从策略梯度方法在
大模型对齐场景下的落地（PPO）到主流对齐算法演进（RLHF、DPO 及变体、GRPO）。课件权威来源：
[ZHAOoops/AI-Notes](https://github.com/ZHAOoops/AI-Notes)。承接
[`../02_深度强化学习_王树森`](../02_深度强化学习_王树森) 的策略梯度基础。

## 阅读顺序

| 文件 | 内容 |
|---|---|
| `00_策略梯度方法体系对比` | **先看这个**：策略梯度算法家族总览、统一模板、逐方法核心公式对比表 |
| `01_PPO讲义` | 策略梯度回顾 → PPO 裁剪代理目标函数 → GAE → Stable-Baselines3 完整实现 |
| `02_从PPO到RLHF讲义` | 经典 RL 到 LLM 的概念映射 → InstructGPT/trl 完整 RLHF 流程 → GSPO → DAPO |
| `03_DPO讲义` | 直接偏好优化（DPO）的推导与训练 |
| `04_DPO变体讲义` | DPO 的缺陷及变体：DPOP、SimPO、LD-DPO、IPO、ORPO、KTO |
| `05_GRPO讲义` | 组相对策略优化 GRPO |
| `06_GRPO_价值与KL补充讲义.md` | GRPO 中 value/critic 的作用与 KL 散度约束的补充说明 |

## 重新编译

需要 XeLaTeX（含 `ctex` 宏包），各 `.tex` 导言区自包含，直接编译即可：

```bash
xelatex 01_PPO讲义.tex
```
