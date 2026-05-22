# MiniMind 项目实现问题与解决复盘（面试讲述版）

这份文档用于面试时讲述 MiniMind 项目实现过程中最容易遇到、也最能体现工程理解的问题。它不是简单罗列 bug，而是按“问题背景 -> 现象 -> 定位方式 -> 解决方案 -> 面试表述”的方式整理，帮助把项目讲得更真实、更有细节。

建议面试时不要说“我完全没遇到问题”，也不要把问题讲成灾难。更好的表达是：**Decoder-only LLM 的很多模块单独看都不复杂，但训练、推理、缓存、mask、模板协议串起来之后，很容易出现局部正确、整体不对的问题，所以我重点做了链路级验证。**

---

## 1. Decoder-only 实现中最容易出问题的地方

### 问题背景

MiniMind 是 Decoder-only Causal LM。它的核心目标是：当前位置只能看见自己和之前的 token，然后预测下一个 token。

这个目标看起来简单，但真正实现时最容易出问题的地方包括：

- causal mask 维度错误。
- label shift 错位。
- padding token 没有正确 mask。
- RoPE 位置切片错误。
- KV Cache 拼接错误。
- 训练和推理前向路径不一致。
- SFT 阶段误把 user/system token 也算进 loss。

### 典型现象

如果这些地方出错，表面现象通常不是程序直接报错，而是更隐蔽：

- 训练 loss 能下降，但生成效果很差。
- 模型生成时重复、乱序、提前结束。
- 不开 KV Cache 生成正常，开 KV Cache 后结果变差。
- batch 内短样本 padding 多时，loss 波动异常。
- SFT 后模型会复述用户问题，而不是回答问题。
- 单步 forward 看起来 shape 都对，但长文本生成不稳定。

### 定位方式

我会从几个最小样例开始验证：

1. 构造短序列，比如 `A B C D`，检查第 1 个位置是否只预测第 2 个 token。
2. 检查 `logits[..., :-1, :]` 和 `labels[..., 1:]` 是否对齐。
3. 检查 padding 位置的 label 是否是 `-100`。
4. 检查 SFT 中只有 assistant 回复区间参与 loss。
5. 比较开启 KV Cache 和不开 KV Cache 的生成结果是否一致。
6. 打印 attention score mask 后的可见区域，确认未来 token 被遮住。

### 解决方案

项目中最终采用的逻辑是：

- 在 `MiniMindForCausalLM.forward` 中统一做 next-token shift：

```python
x = logits[..., :-1, :]
y = labels[..., 1:]
```

- 在 `PretrainDataset` 中把 padding label 设为 `-100`。
- 在 `SFTDataset.generate_labels` 中只保留 assistant 段的 label，其他位置全部设为 `-100`。
- 在 attention 中使用 causal mask 遮住未来 token。
- 推理时用 `past_key_values` 缓存历史 K/V，并根据缓存长度切 RoPE 的位置编码。

### 面试表述

可以这样讲：

> Decoder-only 最容易出错的不是单个 attention 公式，而是训练和推理的时序对齐。我重点检查了 causal mask、label shift、padding mask、RoPE 位置和 KV Cache。比如 loss 计算时必须用当前位置 logits 预测下一个 token，SFT 还要保证只监督 assistant 回复区间。否则模型可能 loss 下降，但实际生成会复述用户输入或出现错位输出。

---

## 2. Label Shift 错位：loss 下降但模型学错目标

### 问题背景

Causal LM 的训练目标是“用前面的 token 预测下一个 token”。输入和标签通常来自同一段 token，但计算 loss 时必须右移一位。

### 容易犯的错误

错误写法可能是：

```python
loss = CE(logits, labels)
```

这样会让第 `t` 个位置预测第 `t` 个 token，相当于让模型学“看见答案后复述答案”，训练目标就错了。

### 典型现象

- loss 看起来下降得很快。
- 生成时却没有正常续写能力。
- 模型倾向于输出局部重复 token。
- SFT 后回答格式混乱。

### 解决方案

项目中在模型 forward 内统一处理：

```python
logits[..., :-1, :] 预测 labels[..., 1:]
```

这样 Dataset 只需要构造完整 labels，模型内部统一负责 next-token 对齐。

### 面试表述

> 我在实现时把 label shift 放在模型 forward 里统一处理，而不是散落在每个训练脚本里。这样预训练、SFT、蒸馏等阶段都共享同一套 next-token 对齐逻辑，避免不同脚本各自 shift 导致错位。

---

## 3. SFT 标签 mask 错误：模型学会复述用户而不是回答

### 问题背景

SFT 不是让模型学习整段对话，而是让模型在看到 system/user/tool 上下文后，生成 assistant 的回复。

因此，训练 loss 只能作用在 assistant 回复区间。

### 容易犯的错误

直接把完整 conversation 的所有 token 都作为 label：

```text
system token 也算 loss
user token 也算 loss
assistant token 也算 loss
```

这样模型会被训练成“继续生成对话中的任何角色”，甚至学会复述用户问题。

### 典型现象

- 模型回答前会先生成 `user`。
- 模型复述用户问题。
- 多轮对话中角色边界混乱。
- tool response 被模型当成自己应该生成的内容。

### 定位方式

最直接的方法是打印一条 SFT 样本的 token 对齐：

```text
input token -> next token -> label
```

检查 system/user/tool 部分 label 是否为 `-100`，assistant 部分是否保留真实 token id。

项目里 `dataset/lm_dataset.py` 也保留了类似调试打印思路。

### 解决方案

`SFTDataset.generate_labels` 会扫描 token 序列中的 assistant 起止标记：

```text
<|im_start|>assistant
...
<|im_end|>
```

只把 assistant 段内 token 设为监督目标，其他位置设为 `-100`。

### 面试表述

> SFT 阶段我重点处理了 loss mask。因为对话模板里有 system、user、assistant、tool 多种角色，如果所有 token 都参与 loss，模型会学错角色。我通过扫描 assistant 起止 token，只监督 assistant 回复区间，让 user/system/tool 只作为上下文。

---

## 4. Causal Mask 维度错误：模型偷看未来或生成退化

### 问题背景

Decoder-only 模型必须遮住未来 token。mask 的维度通常要能广播到：

```text
[batch, heads, query_len, key_len]
```

但实际实现时，训练和推理的 `query_len`、`key_len` 不一定相等。尤其使用 KV Cache 时，当前只输入新 token，但 key/value 包含历史 token。

### 容易犯的错误

1. 只按完整序列生成 `[T, T]` mask，却没有考虑 cache 后的 `key_len`。
2. mask 加在错误维度上。
3. padding mask 和 causal mask 混用时广播错误。
4. 推理单 token 时仍然套训练时的完整 mask，导致 shape 不匹配。

### 典型现象

- 训练正常，推理报 shape 错误。
- 不使用 cache 正常，使用 cache 后输出异常。
- 模型生成时出现明显未来泄露导致训练 loss 假低。

### 解决方案

项目中 attention 里区分了高效 SDPA 分支和手写分支：

- 能走 `scaled_dot_product_attention` 时交给 PyTorch 处理 causal mask。
- 复杂场景下手动给 scores 加上 causal mask。
- padding mask 单独通过 `attention_mask` 加到 scores 上。

### 面试表述

> causal mask 的难点在于训练和增量推理不是同一个形状。训练时 Q/K 长度通常一致，推理时 Q 可能只有新 token，但 K/V 包含历史缓存。我验证时会分别测 full forward 和 cache forward，确保两条路径的可见 token 范围一致。

---

## 5. RoPE 位置编码错位：不开 cache 正常，开 cache 变差

### 问题背景

RoPE 是加在 Q/K 上的位置编码。训练时一次性输入完整序列，位置从 0 开始。推理时如果使用 KV Cache，每次只输入新增 token，这时新增 token 的位置不能再从 0 开始。

### 容易犯的错误

在每次增量推理时都使用：

```python
freqs_cos[:seq_len]
```

这样每个新 token 都会被当成位置 0、1、2，导致位置编码错位。

### 典型现象

- 不开 KV Cache 生成还可以。
- 开 KV Cache 后长文本明显变差。
- 模型对上下文顺序感知异常。
- 生成内容在中长上下文下更容易重复或跑偏。

### 解决方案

项目中根据历史缓存长度计算 `start_pos`：

```python
start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
position_embeddings = (
    freqs_cos[start_pos:start_pos + seq_length],
    freqs_sin[start_pos:start_pos + seq_length],
)
```

这样增量推理时，新 token 会使用它在完整序列中的真实位置。

### 面试表述

> RoPE 和 KV Cache 必须一起验证。因为 cache 模式下每轮只喂新增 token，如果位置编码还从 0 开始，模型的时序信息就乱了。我用 past length 作为 RoPE 切片起点，保证增量推理和完整前向的位置一致。

---

## 6. KV Cache 拼接错误：生成速度上去了但结果错了

### 问题背景

KV Cache 的目的是推理时不重复计算历史 token。每一层保存历史 K/V，新 token 来时只计算新 token 的 Q/K/V，然后把新 K/V 拼到历史 K/V 后面。

### 容易犯的错误

- 在 head 维而不是时间维拼接。
- K/V 在 repeat 前后形状混乱。
- 每层 cache 顺序错位。
- `past_key_values` 更新后没有传回下一轮。
- attention mask 没有随生成长度增长。

### 典型现象

- 单步生成正常，多步生成异常。
- 第二个 token 之后输出开始混乱。
- batch 生成时不同样本互相影响。
- cache 模式和非 cache 模式输出不一致。

### 解决方案

项目中在 `Attention.forward` 里按时间维拼接：

```python
xk = torch.cat([past_key_value[0], xk], dim=1)
xv = torch.cat([past_key_value[1], xv], dim=1)
```

并在 `generate` 中每轮：

1. 只输入 `input_ids[:, past_len:]`。
2. 保存 `outputs.past_key_values`。
3. 把新 token 拼回 `input_ids`。
4. 同步扩展 `attention_mask`。

### 面试表述

> KV Cache 最怕“速度优化正确，语义结果错误”。我会用同一个 prompt 对比 cache 和非 cache 的前几个 token，确认拼接维度、RoPE 位置、attention mask 都一致。项目里 K/V 是在时间维拼接，并且每轮 generate 都更新 past_key_values。

---

## 7. Padding Mask 处理不完整：batch 训练时短样本污染 loss

### 问题背景

为了组成 batch，不同长度样本会 padding 到相同长度。padding token 只是占位，不能参与 loss，也不应该被其他 token 关注。

### 容易犯的错误

- labels 中 padding 位置没有设为 `-100`。
- attention 中没有遮住 padding token。
- RL 阶段 response mask 没有排除 pad/eos 后的无效区域。

### 典型现象

- batch size 改变后 loss 明显变化。
- max_seq_len 越大，padding 越多，训练越不稳定。
- 模型学会输出 pad/eos 相关异常模式。

### 解决方案

项目中：

- `PretrainDataset` 把 padding label 设为 `-100`。
- SFT 通过 label mask 让非监督位置为 `-100`。
- Attention 中根据 `attention_mask` 对 padding 位置加大负数。
- PPO/GRPO/Agent RL 中额外构造 completion mask，只让有效 response token 参与策略损失。

### 面试表述

> padding 问题在小模型里也很明显，因为大量 padding 会稀释有效训练信号。我处理时分两层：loss 层用 `-100` 忽略 pad，attention 层用 attention_mask 避免关注 pad，RL 阶段还要额外维护 completion mask。

---

## 8. Chat Template 与训练标签不一致：训练格式和推理格式打架

### 问题背景

MiniMind 支持多轮对话、thinking、tool call。所有这些能力都依赖 chat template 的格式一致。

如果训练时使用一种模板，推理时使用另一种模板，模型会看到陌生格式，效果就会明显下降。

### 容易犯的错误

- SFT 数据中 assistant 起始标记和 `generate_labels` 扫描的标记不一致。
- 训练时有 `<think>`，推理时模板不带或位置不同。
- tool call 的 XML 标签训练和解析不一致。
- `add_generation_prompt=True/False` 用错。

### 典型现象

- 模型不按 `<think>` / `</think>` 闭合。
- 工具调用 JSON 格式不稳定。
- 推理时模型继续输出模板标记。
- SFT label mask 扫不到 assistant 段，导致有效 loss 很少。

### 解决方案

项目中把 chat template 放进 tokenizer 配置，并在 Dataset、推理服务、RL rollout 中统一调用：

```python
tokenizer.apply_chat_template(...)
```

SFT 的 label 生成也围绕 tokenizer 的 bos/eos 格式来扫描 assistant 区间。

### 面试表述

> 对话模型里模板就是协议。如果训练和推理协议不一致，模型能力会直接掉。我把 chat template 作为统一入口，Dataset、RL rollout、API 服务都通过 tokenizer 生成 prompt，避免手写字符串导致格式漂移。

---

## 9. LoRA 注入位置与参数冻结：看似在训练，其实没训到目标参数

### 问题背景

LoRA 的目标是冻结基座模型，只训练少量低秩矩阵。如果参数冻结或 optimizer 参数列表写错，训练表面正常，实际可能没有更新 LoRA，或者把全模型也更新了。

### 容易犯的错误

- 注入 LoRA 后忘记冻结原模型参数。
- optimizer 仍然拿 `model.parameters()`，导致全量训练。
- LoRA 参数没有被加入 optimizer。
- 保存时保存了全量模型，而不是 LoRA 权重。
- 合并 LoRA 时矩阵乘法方向写错。

### 典型现象

- 显存占用和全量微调差不多。
- 可训练参数量异常大或为 0。
- 训练 loss 不变。
- 推理加载 LoRA 后效果没有变化。

### 解决方案

项目中 `apply_lora` 给线性层加 `lora` 分支，训练脚本随后：

1. 遍历所有参数。
2. 名字包含 `lora` 的参数 `requires_grad=True`。
3. 其他参数 `requires_grad=False`。
4. optimizer 只接收 `lora_params`。
5. 保存时使用 `save_lora` 只保存 LoRA 权重。

### 面试表述

> LoRA 我重点验证了可训练参数量。因为 LoRA 最容易出现“代码在跑但训练对象错了”的问题。我会打印总参数、LoRA 参数和占比，并确认 optimizer 只包含 LoRA 参数，保存时也只保存增量权重。

---

## 10. MoE 路由不均衡：专家塌缩到少数 expert

### 问题背景

MoE 模型中，每个 token 通过 router 选择 expert。如果不加约束，router 可能把大部分 token 都分到少数 expert，导致其他 expert 学不到东西。

### 典型现象

- 少数 expert 梯度很大，其他 expert 几乎没有更新。
- MoE 总参数增加了，但效果提升不明显。
- DDP 下某些 expert 未被使用，可能导致梯度同步问题。

### 解决方案

项目中 `MOEFeedForward` 做了几件事：

- 对每个 token 计算 expert softmax 分数。
- 取 top-k expert。
- 只对命中的 token 执行对应 expert。
- 训练时计算 `aux_loss`，鼓励 expert 负载均衡。
- 如果某个 expert 当前 batch 没有 token 命中，保留零梯度路径，避免 DDP 图不稳定。

### 面试表述

> MoE 的问题不是只把多个 FFN 堆起来，而是 router 要稳定。项目里我关注了 expert 负载均衡，通过 aux loss 限制路由塌缩，同时对没有 token 命中的 expert 保留零梯度路径，避免分布式训练时图结构不一致。

---

## 11. DPO 中 chosen/rejected 对齐错误：偏好优化方向反了

### 问题背景

DPO 不是普通 CE，它比较 chosen 和 rejected 在策略模型与参考模型下的 log probability 差异。

如果 chosen/rejected 拼接顺序、mask 或 logprob 聚合写错，模型可能反向优化，变得更偏好差答案。

### 容易犯的错误

- chosen/rejected 在 batch 中顺序不一致。
- mask 没有只覆盖 assistant 回复。
- 用平均 logprob 和求和 logprob 混乱。
- reference model 没有冻结。
- beta 太大或学习率太高导致模型遗忘。

### 典型现象

- DPO loss 正常下降，但实际回答变差。
- 模型变短、拒答增多。
- chosen/rejected 评估准确率不升反降。

### 解决方案

项目中：

- `DPODataset` 同时返回 chosen 和 rejected 的输入、标签、mask。
- 训练时先拼接 chosen/rejected，再按 batch 前半和后半拆开。
- 只对 mask 区域求 log probability。
- `ref_model` 复制自同一初始权重并冻结。
- DPO 默认学习率设置得非常小，降低破坏 SFT 能力的风险。

### 面试表述

> DPO 我最关注的是偏好方向不能反。实现时我保证 batch 中 chosen/rejected 的拼接和拆分顺序固定，并且只在 assistant 回复区域计算 logprob。reference model 冻结，策略模型更新，两者的 logratio 差才是 DPO 的有效信号。

---

## 12. PPO / GRPO 中 old logprob、当前 logprob、ref logprob 混淆

### 问题背景

RL 阶段会同时出现多个概率：

- old policy logprob：rollout 时策略的概率。
- current policy logprob：当前更新时策略的概率。
- reference logprob：冻结参考模型的概率，用于 KL 约束。

这三者如果混淆，PPO/GRPO 的 ratio 和 KL 都会错。

### 典型现象

- KL 突然爆炸。
- reward 上升但语言质量下降。
- loss 数值异常小或异常大。
- 模型快速学会投机格式，而不是提升回答质量。

### 解决方案

项目中通过 `RolloutResult` 显式保存：

```python
output_ids
completion_ids
per_token_logps
completions
```

其中 `per_token_logps` 是 rollout 时的 old logprob。更新时再用当前模型重新计算 current logprob，并用 ref model 计算 reference logprob。

### 面试表述

> RL 微调里最容易乱的是三套 logprob。我把 rollout 结果结构化保存，old logprob 固定来自采样当时的策略；更新时重新算 current logprob；KL 单独对 ref model 计算。这样 ratio 和 KL 的语义就不会混。

---

## 13. GRPO 组内优势计算：batch 维度一错，奖励信号就乱

### 问题背景

GRPO 的特点是每个 prompt 生成多条回答，然后在同一个 prompt 的回答组内做 reward 标准化。

### 容易犯的错误

- 把整个 batch 的 reward 一起标准化。
- `num_generations` 展平后没有按 prompt 分组。
- completion mask 没有正确排除 eos 后内容。
- advantage 没有和 token loss 广播对齐。

### 典型现象

- 同一个 prompt 的多个回答没有形成相对比较。
- reward 方差很小，训练信号弱。
- 某些 batch 中 advantage 全接近 0。
- 模型输出长度被错误奖励牵引。

### 解决方案

项目中做：

```python
grouped_rewards = rewards.view(-1, num_generations)
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(num_generations)
std_r = grouped_rewards.std(dim=1).repeat_interleave(num_generations)
advantages = (rewards - mean_r) / (std_r + 1e-4)
```

这样 advantage 是在同一 prompt 的候选回答之间比较出来的。

### 面试表述

> GRPO 的核心是“同题多答、组内比较”。我在实现时特别注意 reward reshape，不能把整个 batch 混在一起标准化，否则不同 prompt 的难度差会污染 advantage。

---

## 14. Rollout 引擎解耦：训练模型和推理服务权重不同步

### 问题背景

PPO/GRPO/Agent RL 需要不断用当前策略生成样本。如果 rollout 用的是外部推理服务，比如 SGLang，训练中的模型权重更新后，推理服务也必须同步。

### 典型现象

- 训练 optimizer 在更新，但 rollout 生成风格不变。
- reward 长期没有变化。
- old logprob 和当前模型 logprob 差异异常。
- 本地 torch rollout 和 SGLang rollout 结果不一致。

### 解决方案

项目中把 rollout 抽象为 `RolloutEngine`：

- `TorchRolloutEngine` 直接引用本地模型。
- `SGLangRolloutEngine` 通过 HTTP 服务生成。
- 每隔一定 step 调用 `update_policy(model)`，把最新权重导出并通知 SGLang reload。

### 面试表述

> RL 训练里 rollout 不是简单 generate，它必须和当前策略一致。为了支持本地 PyTorch 和 SGLang，我把 rollout 抽象成统一接口，并在策略更新后同步 rollout engine 的权重，避免训练模型和采样模型脱节。

---

## 15. Agent 工具调用格式不稳定：模型会调用工具但结果不可解析

### 问题背景

Agent RL 不只要求模型“想调用工具”，还要求输出机器可解析的结构：

```text
<tool_call>
{"name": "calculate_math", "arguments": {"expression": "1+1"}}
</tool_call>
```

### 容易犯的错误

- 标签不闭合。
- JSON 不合法。
- 工具名不存在。
- 参数缺失或类型错误。
- 工具返回被错误计入 policy loss。
- 多轮工具上下文拼接错乱。

### 典型现象

- 模型输出看起来像工具调用，但解析失败。
- 工具执行结果无法回填。
- 模型调用了工具，却没有利用工具结果回答。
- 训练 reward 高低不稳定。

### 解决方案

项目中：

- 使用 `<tool_call>` 标签解析工具调用。
- 用 `CHECK_ARGS` 校验参数。
- 用模拟工具执行结果。
- 把工具返回作为 `tool` 消息重新放入 chat template。
- response mask 区分“模型生成 token”和“环境观察 token”，只让模型生成部分参与 policy loss。
- reward 同时考虑格式、工具数量、参数合法性、最终答案是否命中 gt。

### 面试表述

> Agent 训练最难的是工具调用不是自然语言，必须可解析、可执行、可验证。我把它拆成三层：格式解析、工具执行、结果验证。工具返回是环境观察，不应该当成模型生成来优化，所以训练时还要维护 response mask。

---

## 16. 蒸馏中 teacher/student 词表和 logits 对齐

### 问题背景

知识蒸馏要让 student 的输出分布靠近 teacher。但如果 teacher 和 student 的词表大小或 logits 维度不同，KL loss 就无法直接计算。

### 典型现象

- KL loss shape 报错。
- 蒸馏 loss 很大且不下降。
- 学生模型学不到 teacher 的软分布。

### 解决方案

项目中对 teacher logits 做了维度裁剪：

```python
vocab_size_student = student_logits.size(-1)
teacher_logits = teacher_logits[..., :vocab_size_student]
```

同时只在有效 label mask 区域计算蒸馏 KL，避免 padding 和非监督位置污染 loss。

### 面试表述

> 蒸馏里我关注 teacher/student logits 对齐，以及只在有效监督 token 上算 KL。否则 padding 或模板上下文会把 KL 信号污染掉。

---

## 17. 断点续训与分布式训练：恢复 step 和数据跳过不一致

### 问题背景

训练大模型经常中断。断点续训不仅要恢复模型权重，还要恢复 optimizer、scaler、scheduler、epoch、step 等状态。

### 容易犯的错误

- 只加载模型权重，不加载 optimizer。
- 从 epoch 开头重新跑，导致重复训练一部分 batch。
- GPU 数量变化后 step 没有换算。
- DDP 下每张卡数据顺序不一致。

### 典型现象

- 恢复训练后 loss 突然跳变。
- 学习率重新从初始值开始。
- 日志 step 不连续。
- 数据重复或漏训。

### 解决方案

项目中：

- checkpoint 保存模型、optimizer、scaler、scheduler、epoch、step。
- `SkipBatchSampler` 用来跳过已经训练过的 batch。
- 如果恢复时 world size 改变，会按 GPU 数量换算 step。
- 每个 epoch 设置随机种子和 distributed sampler epoch。

### 面试表述

> 断点续训不是简单 load model。我把 optimizer、scaler、scheduler、epoch、step 都保存下来，并通过 SkipBatchSampler 跳过已经训练过的 batch。这样恢复后学习率、优化器动量和数据进度都是连续的。

---

## 18. 混合精度与梯度累积：loss 缩放和梯度裁剪顺序

### 问题背景

项目支持 `bfloat16/float16` 混合精度和梯度累积。这里容易出现 loss 缩放、梯度裁剪、optimizer step 顺序错误。

### 容易犯的错误

- 梯度累积时忘记 `loss / accumulation_steps`。
- AMP 下未 unscale 就做 grad clip。
- 最后不足一个 accumulation window 的 batch 没有 step。
- `optimizer.zero_grad()` 时机错误。

### 典型现象

- batch size 或 accumulation 改变后训练不等价。
- 梯度爆炸或 loss nan。
- 最后几个 batch 的梯度丢失。

### 解决方案

普通训练脚本中采用：

1. `loss = loss / accumulation_steps`。
2. `scaler.scale(loss).backward()`。
3. 到累积步时 `scaler.unscale_(optimizer)`。
4. 梯度裁剪。
5. `scaler.step(optimizer)`。
6. `scaler.update()`。
7. `optimizer.zero_grad(set_to_none=True)`。
8. epoch 末尾处理不足累积步的剩余梯度。

### 面试表述

> 混合精度和梯度累积的关键是顺序。我会先把 loss 除以累积步数，AMP 反传后在 unscale 之后再做梯度裁剪，并处理 epoch 末尾不足一个累积窗口的梯度，避免最后一段数据白跑。

---

## 19. 推理采样参数：模型不是不会答，而是采样策略不合适

### 问题背景

生成质量不仅取决于模型权重，也取决于采样策略。

### 常见问题

- temperature 太高，输出发散。
- top_p/top_k 太宽，随机性过大。
- repetition penalty 不合适，导致重复或过度惩罚。
- eos 处理错误，导致提前结束或停不下来。
- 多返回序列时 attention mask 没有同步 repeat。

### 解决方案

项目中的 `generate` 支持：

- temperature
- top_k
- top_p
- repetition_penalty
- eos 提前停止
- streamer
- num_return_sequences
- KV Cache

调试时可以先用低随机性参数验证模型基本能力，再逐步打开采样。

### 面试表述

> 我不会只用一次随机采样判断模型好坏。调试时会先用较稳定的采样参数甚至贪心解码看模型是否学到基本格式，再调 temperature、top_p、repetition penalty。否则很容易把采样问题误判成训练问题。

---

## 20. 面试中可以串起来讲的一段完整复盘

可以准备一段 1 到 2 分钟的综合回答：

> 这个项目我觉得最有挑战的是 Decoder-only 模型从训练到推理的链路一致性。单独实现 attention、FFN、loss 都不难，真正容易出问题的是 mask、位置编码、label shift、KV Cache 和 chat template 这些细节串起来之后是否一致。
>
> 比如 Causal LM 的 loss 必须是当前位置预测下一个 token，所以我把 `logits[..., :-1, :]` 和 `labels[..., 1:]` 的 shift 放在模型 forward 里统一处理。SFT 阶段又不能让 user/system token 参与 loss，所以 Dataset 会扫描 assistant 区间，其他 label 都置为 `-100`。
>
> 推理侧我重点验证了 RoPE 和 KV Cache。因为 cache 模式下每次只输入新增 token，如果 RoPE 还从 0 开始切，生成会明显错位。所以项目里用 past length 作为位置编码切片起点，并在 attention 中把历史 K/V 按时间维拼接。
>
> 到 RL 阶段，问题又变成 rollout 和训练概率的一致性。PPO/GRPO 里 old logprob、current logprob、reference logprob 很容易混，所以我把 rollout 结果结构化保存，并通过 RolloutEngine 抽象本地 PyTorch 和 SGLang 后端，策略更新后同步采样模型权重。
>
> 总体上，我不是只看 loss 是否下降，而是用固定样例验证训练标签、attention 可见区域、cache 生成一致性、SFT 角色 mask 和 RL logprob 对齐，保证模块单独正确，也保证整条生成链路正确。

---

## 21. 面试问题速答模板

### Q：项目中实现 Decoder-only 最容易出问题的地方是什么？

答：

> 最容易出问题的是时序对齐，包括 causal mask、label shift、RoPE position、KV Cache 和 padding mask。因为这些地方错了不一定报错，loss 也可能下降，但生成会出问题。我在项目里重点验证了训练 loss 对齐、assistant-only label mask、cache 和非 cache 的生成一致性。

### Q：你怎么确认 SFT 没有训错？

答：

> 我会打印固定样本的 token-label 对齐，确认 system/user/tool 的 label 都是 `-100`，只有 assistant 回复区间参与 loss。同时推理时用同一个 chat template 构造 prompt，保证训练和推理格式一致。

### Q：KV Cache 为什么容易错？

答：

> 因为 cache 模式下 query 是当前新增 token，但 key/value 是历史加当前。K/V 要按时间维拼接，RoPE 位置要从 past length 开始，attention mask 也要随生成长度扩展。任何一个错了，可能不开 cache 正常，开 cache 就跑偏。

### Q：DPO 和 SFT 最大区别是什么？

答：

> SFT 是模仿标准答案，用 CE loss；DPO 是偏好优化，用 chosen/rejected 的 log probability 差异训练策略模型相对参考模型更偏好 chosen。DPO 里最重要的是 chosen/rejected 顺序、assistant mask 和 reference model 冻结。

### Q：PPO/GRPO 里你最关注什么工程问题？

答：

> 我最关注 logprob 的语义。old logprob 来自 rollout 时策略，current logprob 来自当前更新模型，ref logprob 来自冻结参考模型。三者不能混。其次是 completion mask，要确保只优化模型实际生成的有效 token。

### Q：Agent 工具调用训练难点是什么？

答：

> 难点是它不只是自然语言生成，还要输出可解析、可执行的结构化工具调用。项目里通过 tool_call 标签解析 JSON，执行模拟工具，把 tool_response 回填上下文，并用 gt 验证最终答案。训练时还要区分模型生成 token 和工具观察 token，避免把环境返回也算进 policy loss。

---

## 22. 最后建议

面试讲这个项目时，最好围绕三条线展开：

1. **模型线**：Decoder-only Transformer、RoPE、GQA、MoE、KV Cache。
2. **训练线**：Pretrain、SFT、LoRA、DPO、Distillation、PPO/GRPO。
3. **工程线**：mask、label shift、template、一致性验证、checkpoint、rollout engine。

如果面试官追问细节，就回到一个具体问题讲清楚：**现象是什么、为什么会发生、怎么定位、怎么修、怎么验证。** 这样比单纯背 Transformer 结构更有项目真实感。
