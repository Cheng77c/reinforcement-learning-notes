# GRPO：价值函数与 KL 散度补充讲义

来源上下文：

- 视频：Bilibili `BV1EEP6zTEWu`，标题识别为《【GRPO】零基础也能看懂的GRPO算法》。
- 课件：`/personal/agentpowerpoint/ppo_lecture_notes/AI-Notes/02_RL/GRPO.pdf`，来自 `https://github.com/ZHAOoops/AI-Notes.git`。
- 说明：当前 A100 转写服务器隧道 `127.0.0.1:12222` 未开启，无法完成 large-v3 逐句转写；本文先补足你点名的 value/critic 与 KL 散度部分。

## 1. PPO 里为什么需要 value / critic

PPO 在 RLHF 场景里要更新语言模型策略 \(\pi_\theta\)。一次采样通常是：给定 prompt \(q\)，旧策略 \(\pi_{\theta_{\text{old}}}\) 生成一段回答

\[
o=(o_1,o_2,\ldots,o_T).
\]

奖励模型 \(r_\phi(q,o)\) 往往只对整段回答给一个最终分数。问题是，策略梯度更新发生在每一个 token 上：第 \(t\) 步选择 \(o_t\) 时，模型只看到了 \(q,o_{<t}\)。因此训练时必须回答一个归因问题：

> 最终整段回答得分高或低，到底应该把功劳或责任分给哪些 token 决策？

PPO 用 value / critic 来做这件事。critic 学一个价值函数

\[
V_\psi(q,o_{\le t})
\]

表示“在当前前缀状态下，后面继续生成，预期能得到多少未来回报”。然后用 TD 残差和 GAE 估计每个 token 的优势：

\[
\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t),
\]

\[
A_t^{\text{GAE}}=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}.
\]

这里的 \(A_t\) 才是 PPO 更新每个 token 时真正使用的“这个 token 比平均水平好多少”的信号。

## 2. PPO 里 value 的痛点

在普通强化学习里，critic 已经不容易学；在语言模型 RLHF 里更麻烦。

第一，状态空间极大。状态不是小规模 MDP 里的位置或速度，而是任意 prompt 加任意文本前缀 \(q,o_{\le t}\)。critic 要判断“这个前缀后续大概会得到多少奖励”，难度接近再训练一个大模型。

第二，奖励稀疏。奖励模型通常只在最后给整段回答一个分数，中间 token 没有直接监督。critic 要把末尾奖励反向分配给前面每一步，天然高噪声。

第三，critic 本身代价很大。RLHF 里的 value model 通常也是一个大 Transformer，训练和存储开销都高，还可能引入额外不稳定性。

所以课件中说 PPO 的问题是：

> 我们需要为每个 token 估计 value，计算优势函数；critic model 又大又难学。

这句话背后的意思是：PPO 的优势估计是“逐 token 的”，但奖励信号常常是“整段回答的”。critic 就是在这两者之间做艰难的信用分配。

## 3. GRPO 如何去掉 critic

GRPO 的核心改动是：不再学习 \(V_\psi\)，也不再用 GAE 给每个 token 估计优势，而是对同一个 prompt 采样多条回答，让它们在组内互相比较。

给定一个 prompt \(q\)，旧策略生成 \(G\) 个回答：

\[
\{o_1,o_2,\ldots,o_G\}\sim \pi_{\theta_{\text{old}}}(\cdot\mid q).
\]

奖励模型给每条回答打分：

\[
\{r_1,r_2,\ldots,r_G\}.
\]

GRPO 用组内均值作为 baseline：

\[
\bar r=\frac{1}{G}\sum_{i=1}^G r_i,
\]

并用组内标准差做归一化：

\[
\sigma_r=\sqrt{\frac{1}{G}\sum_{i=1}^G(r_i-\bar r)^2},
\]

\[
A_i=\frac{r_i-\bar r}{\sigma_r+\epsilon}.
\]

这就是 “Group Relative” 的含义：一条回答好不好，不是靠 critic 判断它在绝对意义上的价值，而是看它在同一个 prompt 的一组回答里相对更好还是更差。

如果 \(A_i>0\)，说明第 \(i\) 条回答比组内平均好，应该提高这条回答中 token 的概率；如果 \(A_i<0\)，说明它比组内平均差，应该降低这些 token 的概率。

## 4. GRPO 的优势估计牺牲了什么

GRPO 去掉 critic 后更省、更稳定，但它也做了一个近似：结果监督版本里，整条回答的所有 token 通常共用同一个 \(A_i\)。

也就是说，如果一条回答整体得分高，GRPO 会倾向于提升这条回答里所有 token 的概率；如果整体得分低，则倾向于压低所有 token。它不再像 PPO+GAE 那样试图精细判断“第 7 个 token 是关键贡献，第 20 个 token 是废话”。

这就是 GRPO 的取舍：

- PPO：信用分配更细，但需要昂贵且难训练的 critic。
- GRPO：信用分配更粗，但不需要 critic，训练链路简单很多。

在大语言模型推理任务里，这个取舍通常是可接受的，因为奖励主要评价整段答案质量；用同 prompt 下多回答比较，能给出足够强的相对学习信号。

## 5. PPO 与 GRPO 中 KL 的位置不同

PPO/RLHF 里常见做法是把 KL 惩罚加进奖励：

\[
r_t = r_\phi(q,o_{\le t})-\beta \log
\frac{\pi_{\theta_{\text{old}}}(o_t\mid q,o_{<t})}
{\pi_{\text{ref}}(o_t\mid q,o_{<t})}.
\]

直觉是：奖励模型鼓励模型变好，KL 惩罚防止当前策略离参考模型 \(\pi_{\text{ref}}\) 太远。

GRPO 的课件强调了另一点：

> KL 散度直接加入到 loss 中，而不是加到奖励里面作为惩罚项。

也就是说，GRPO 的目标大致可以理解为两部分：

\[
\text{policy improvement term} - \beta D_{\text{KL}}(\pi_\theta\|\pi_{\text{ref}}).
\]

第一项负责根据组内相对优势提升好回答、压低差回答；第二项负责限制当前策略不要偏离参考模型太远。

## 6. 为什么需要 KL 约束

RLHF/GRPO 里如果只最大化奖励模型分数，模型可能会 reward hacking：找到奖励模型喜欢但人不一定喜欢的模式。例如重复模板、过度自信、格式投机、或者输出分布变得很窄。

KL 约束的作用是给模型加一个“别离原始能力太远”的弹簧。参考模型 \(\pi_{\text{ref}}\) 通常是 SFT 模型或初始策略，它代表了语言流畅性、基本知识和对齐前的合理行为。KL 越大，说明当前模型越偏离参考模型。

在 token 级别，常用的是比较同一个 token 在当前策略和参考策略下的概率：

\[
\log \pi_\theta(o_t\mid q,o_{<t})
\quad\text{vs.}\quad
\log \pi_{\text{ref}}(o_t\mid q,o_{<t}).
\]

如果当前策略把参考模型认为很不可能的 token 大幅抬高，KL 项就会变大。

## 7. GRPO 课件里的 KL 估计器

课件列了三种估计器。设

\[
r=\log \pi_\theta(x)-\log \pi_{\text{ref}}(x),
\]

也就是当前策略与参考策略在样本 \(x\) 上的 log-prob 差。

### k1

\[
k_1 = r.
\]

它的期望可以对应真实 KL，但单样本方差大，而且单个样本值可能为负，不适合直接当稳定的惩罚项。

### k2

\[
k_2=\frac{1}{2}r^2.
\]

它总是非负，方差较低，梯度性质好；但数值上是有偏估计，不等于真实 KL。

### k3

GRPO 原论文使用 Schulman 推荐的 k3 估计器：

\[
k_3=\exp(-r)+r-1.
\]

等价写法是

\[
k_3(x)=
\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)}
-1-\log\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)}.
\]

它有两个优点：数值上无偏，且恒为非负。因为对任意 \(u>0\)，都有

\[
u-1-\log u\ge 0.
\]

这里令 \(u=\pi_{\text{ref}}(x)/\pi_\theta(x)\)，就得到 k3 非负。

## 8. k3 的关键问题：前向数值好，不代表梯度也好

课件最后的重点是：GRPO 把 KL 放进 loss 里，所以不只关心 KL 数值估得准不准，还要关心反向传播的梯度是否对。

k3 的前向值很好，但它的梯度期望与真实 KL 的梯度不一致。课件给出的结论是：

- k2：数值有偏，但梯度与真实 KL 梯度一致。
- k3：数值无偏，但期望梯度不准。

这是很多人第一次看 GRPO KL 时容易漏掉的点：以前如果 KL 只作为日志指标，估计值准就够了；但如果 KL 是 loss 的一部分，梯度才是训练实际执行的东西。

## 9. straight-through k3+ 的直觉

为了解决“前向值”和“反向梯度”不能兼得的问题，可以用 straight-through 技巧：

```python
forward_score = kl_penalty_forward(logprob, ref_logprob, kl_penalty)  # k3
backward_score = 0.5 * (logprob - ref_logprob).square()              # k2
return backward_score - backward_score.detach() + forward_score.detach()
```

这行返回值的含义是：

- 前向传播时，`backward_score - backward_score.detach()` 数值为 0，`forward_score.detach()` 提供 k3 的数值。
- 反向传播时，`forward_score.detach()` 没有梯度，梯度来自 `backward_score`，也就是 k2。

因此它实现了：

\[
\text{forward 使用 k3 的数值，backward 使用 k2 的梯度。}
\]

这就是课件说的 k3+ / straight-through：前向和反向各取所长。

## 10. 一句话总结

GRPO 去掉 value/critic 的本质，是用“同一 prompt 下多回答的组内相对分数”替代“critic 对每个 token 的价值估计”。它降低了训练成本，也避免了难学的 value model，但信用分配更粗。

GRPO 的 KL 部分不能只理解成“加一个惩罚项”。关键在于：当 KL 进入 loss 后，估计器不仅要数值合理，还要梯度合理。k3 前向好但梯度有问题，k2 梯度好但前向有偏，所以 straight-through k3+ 用 k3 做前向、k2 做反向，是一个工程上更稳的折中。
