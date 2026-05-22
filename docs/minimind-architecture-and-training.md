# MiniMind 架构与训练流程通俗讲解

这份文档用相对通俗的方式串起 MiniMind 的整体架构和实现逻辑。你可以把它当成一张“项目地图”：先知道各模块在整个系统里负责什么，再回到源码里逐层细看。

MiniMind 的核心目标不是把所有细节藏进高级框架，而是用 PyTorch 把一个小型大语言模型从 tokenizer、Transformer 主干、预训练、监督微调、偏好优化、强化学习到工具调用训练完整写出来。因此，项目最值得学习的地方是：同一个模型主干，如何通过不同数据格式和不同 loss，被训练成不同能力。

---

## 1. 整体架构：一条从文本到模型能力的流水线

从全局看，MiniMind 可以拆成五层：

```text
原始文本/对话数据
    ↓
Tokenizer + Chat Template
    ↓
Dataset：把样本变成 input_ids / labels / mask / prompt
    ↓
MiniMindForCausalLM：Decoder-only Transformer 语言模型
    ↓
训练脚本：Pretrain / SFT / LoRA / DPO / PPO / GRPO / Agent RL / Distillation
```

对应代码位置大致是：

- `model/`：模型结构、LoRA、tokenizer 配置。
- `dataset/`：不同训练阶段的数据读取和标签构造。
- `trainer/`：每种训练方式的入口脚本。
- `scripts/`：推理、Web Demo、OpenAI API 服务、权重转换。

项目里最核心的两条主线是：

1. **模型主干不怎么变**：大多数训练阶段都复用 `MiniMindForCausalLM`。
2. **训练目标不断变化**：预训练学“接下一个词”，SFT 学“像助手一样回答”，DPO 学“更偏好好答案”，PPO/GRPO/Agent RL 学“根据奖励改进生成行为”。

---

## 2. Tokenizer 和 Chat Template：把文本变成模型能吃的协议

语言模型本质上只能处理数字 token。Tokenizer 的作用是把文本切成 token id，再把 token id 还原成文本。

MiniMind 使用的是 **BPE + ByteLevel** tokenizer，词表默认约 6400。`trainer/train_tokenizer.py` 中可以看到它还加入了一批特殊标记，例如：

```text
<|im_start|> / <|im_end|>     消息起止
<think> / </think>            思考内容
<tool_call> / </tool_call>    工具调用
<tool_response> / </tool_response> 工具返回
```

这些特殊标记很关键。模型并不是天然知道“用户”“助手”“工具”是什么，而是在训练时反复看到这样的文本格式：

```text
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
<think>
...
</think>

你好，我是 MiniMind。<|im_end|>
```

所以，Chat Template 就像“对话协议说明书”。它负责把结构化消息：

```json
[
  {"role": "user", "content": "你好"},
  {"role": "assistant", "content": "你好，我是 MiniMind。"}
]
```

转换成统一的训练文本。SFT、RL、Agent 工具调用等阶段都依赖 `tokenizer.apply_chat_template(...)`，因此 tokenizer 不是边缘模块，而是贯穿训练和推理的中枢。

---

## 3. 模型主干：一个 Decoder-only Transformer

MiniMind 的主模型在 `model/model_minimind.py`。整体结构可以理解成：

```text
input_ids
  ↓
Embedding
  ↓
N 层 MiniMindBlock
  ↓
RMSNorm
  ↓
lm_head
  ↓
logits：每个位置预测下一个 token 的概率
```

它是标准的 **Decoder-only Causal LM**，也就是 GPT / LLaMA / Qwen 这一类“从左到右预测下一个 token”的模型。

### 3.1 MiniMindConfig：模型的尺寸表

`MiniMindConfig` 保存模型超参数，比如：

- `hidden_size`：每个 token 的隐藏向量维度。
- `num_hidden_layers`：Transformer 层数。
- `num_attention_heads`：Q 的注意力头数。
- `num_key_value_heads`：K/V 的头数，用于 GQA/MQA。
- `vocab_size`：词表大小。
- `max_position_embeddings`：最大位置长度。
- `use_moe`：是否启用 MoE。
- `num_experts` / `num_experts_per_tok`：MoE 专家数量和每个 token 选择几个专家。

可以把 config 理解为“模型蓝图”。训练脚本里传入 `hidden_size`、`num_hidden_layers`、`use_moe` 等参数，本质上就是在选不同大小、不同结构的 MiniMind。

### 3.2 Embedding：把 token id 变成向量

输入的 `input_ids` 是整数，例如 `[1, 523, 98, 2]`。Embedding 层把每个 id 查表成一个向量：

```text
[B, T] -> [B, T, hidden_size]
```

其中 `B` 是 batch size，`T` 是序列长度。

MiniMind 还做了 **weight tying**：`embed_tokens.weight` 和 `lm_head.weight` 共用同一份权重。通俗地说，输入词向量和输出词表投影用同一个词空间，既省参数，也符合语言模型的常见做法。

### 3.3 RMSNorm：让数值更稳定

Transformer 训练时，隐藏状态的数值分布会不断变化。`RMSNorm` 的作用是做归一化，让每层输入更稳定。

MiniMind 使用的是 **Pre-Norm** 结构：

```text
x -> RMSNorm -> Attention -> 残差相加
  -> RMSNorm -> FFN/MoE -> 残差相加
```

Pre-Norm 的好处是深层训练更稳定。

### 3.4 RoPE：把位置信息塞进 Q/K

Transformer 注意力本身不知道 token 的顺序，所以需要位置编码。MiniMind 使用 **RoPE**，也就是旋转位置编码。

流程是：

1. 初始化模型时，预先计算一张 `cos/sin` 表。
2. 每次 forward 时，根据当前位置切出需要的那段。
3. 在 attention 计算前，把 RoPE 应用到 Q 和 K 上。
4. V 不加 RoPE。

RoPE 的直观理解是：不同位置的 token 会用不同角度“旋转”它的 Q/K 向量，这样注意力计算时就能感知相对位置。

项目还保留了 YaRN 风格的 RoPE scaling，用于推理时做长上下文外推。

### 3.5 Attention：让每个 token 看见前文

`Attention.forward` 是模型主干最重要的部分之一。它做的事情可以拆成几步：

```text
x
 ↓
q_proj / k_proj / v_proj
 ↓
拆成多头
 ↓
Q/K 做 RMSNorm + RoPE
 ↓
拼接 past_key_value（推理缓存）
 ↓
计算 causal self-attention
 ↓
o_proj 输出
```

#### Q、K、V 是什么

可以用一个比喻：

- Query：当前位置想找什么信息。
- Key：每个历史位置提供什么索引。
- Value：每个历史位置真正携带的内容。

注意力分数来自 `Q @ K^T`，再经过 softmax 变成权重，用这些权重加权求和 V。

#### Causal Mask 是什么

MiniMind 是从左到右生成，所以第 `t` 个位置只能看 `t` 之前和自己，不能偷看未来 token。Causal mask 就是把未来位置遮住。

#### GQA/MQA 与 repeat_kv

如果 `num_key_value_heads < num_attention_heads`，说明多个 Q 头共享较少的 K/V 头。这能减少 KV cache 开销。计算时，`repeat_kv` 会把 K/V 头复制到和 Q 头数量一致，方便矩阵运算。

#### Flash Attention 分支

代码优先使用 PyTorch 的 `scaled_dot_product_attention`，满足条件时可以走更高效的 attention 实现；遇到 mask、cache 等复杂情况时，回退到手写 attention。

### 3.6 FeedForward：每层里的非线性加工厂

普通 Dense 模式下，MiniMind 使用门控 FFN：

```text
down_proj( act(gate_proj(x)) * up_proj(x) )
```

这和 LLaMA/Qwen 系列常见的 SwiGLU/门控 FFN 思路类似。Attention 负责“看上下文”，FFN 负责“对每个位置做非线性加工”。

### 3.7 MoE：把 FFN 换成多个专家

当 `use_moe=True` 时，`MiniMindBlock` 里的 FFN 会换成 `MOEFeedForward`。

MoE 的逻辑是：

1. router/gate 给每个 token 打分。
2. 每个 token 选择 top-k 个 expert。
3. 只把 token 送进被选中的 expert。
4. 按 router 权重把 expert 输出加权合并。
5. 训练时额外加 `aux_loss`，鼓励不同 expert 负载更均衡。

通俗理解：

- Dense FFN：所有 token 都去同一个加工厂。
- MoE FFN：有多个专家加工厂，每个 token 按需派给其中几个。

MoE 的总参数可能更大，但每个 token 实际激活的参数较少。

### 3.8 MiniMindBlock：一层 Transformer 的完整流程

每层 block 是：

```text
residual = x
x = x + Attention(RMSNorm(x))
x = x + FFN_or_MoE(RMSNorm(x))
```

两个残差连接很重要。它们让模型在深层堆叠时仍然保留原始信息，梯度也更容易传回去。

### 3.9 MiniMindForCausalLM：把主干变成语言模型

`MiniMindModel` 输出隐藏状态，`MiniMindForCausalLM` 在它上面加 `lm_head`，把隐藏状态投影到词表大小：

```text
[B, T, hidden_size] -> [B, T, vocab_size]
```

如果传入 `labels`，它会计算 next-token loss：

```text
logits[..., :-1, :] 预测 labels[..., 1:]
```

也就是说，第 1 个位置预测第 2 个 token，第 2 个位置预测第 3 个 token，以此类推。`labels=-100` 的位置会被忽略，不参与 loss。

### 3.10 generate：模型如何一个 token 一个 token 地说话

自定义 `generate` 支持：

- `temperature`：控制随机性。
- `top_k`：只从概率最高的 k 个 token 中采样。
- `top_p`：只从累计概率达到 p 的候选集合中采样。
- `repetition_penalty`：降低重复 token 的概率。
- `past_key_values`：KV cache，避免每一步重复计算历史上下文。
- `streamer`：边生成边输出。

生成流程是：

```text
输入 prompt
  ↓
模型预测下一个 token 概率
  ↓
采样/贪心选出 next_token
  ↓
拼到 input_ids 后面
  ↓
更新 KV cache
  ↓
直到 eos 或达到 max_new_tokens
```

---

## 4. Dataset：不同训练阶段的关键差异

MiniMind 的训练脚本大多很像：初始化模型、加载数据、forward、算 loss、backward、保存权重。真正决定训练行为的，往往是 Dataset 怎么构造输入和标签。

### 4.1 PretrainDataset：所有正文 token 都是学习目标

预训练数据格式通常是：

```json
{"text": "一段普通文本..."}
```

`PretrainDataset` 做：

1. 取出 `text`。
2. tokenizer 编码。
3. 前后加 BOS/EOS。
4. padding 到固定长度。
5. `labels = input_ids.clone()`。
6. pad 位置设成 `-100`，不算 loss。

这个阶段最朴素：给模型大量文本，让它学习“看到前文，预测下一个 token”。

### 4.2 SFTDataset：只监督 assistant 的回答

SFT 数据格式是多轮对话：

```json
{
  "conversations": [
    {"role": "user", "content": "请解释什么是 Transformer"},
    {"role": "assistant", "content": "Transformer 是一种..."}
  ]
}
```

`SFTDataset` 的核心不是简单复制标签，而是：

1. 用 chat template 把 conversations 转成完整文本。
2. tokenizer 编码。
3. 找出 assistant 回复区间。
4. 只有 assistant 回复 token 的 label 保留为真实 id。
5. system/user/tool 等上下文位置全部设为 `-100`。

为什么这样做？因为用户问题只是上下文，不希望模型“学习生成用户问题”；真正要学的是 assistant 应该如何回答。

### 4.3 DPODataset：一题两答，比较优劣

DPO 数据通常包含：

```json
{
  "chosen": [...较好的对话...],
  "rejected": [...较差的对话...]
}
```

`DPODataset` 会分别构造 chosen 和 rejected 的 token 序列，并生成 mask，只让 assistant 回答区间参与偏好损失。

### 4.4 RLAIFDataset：只给 prompt，答案在线生成

RL 阶段不再直接拿标准答案做监督，而是：

1. 从数据中取对话。
2. 去掉最后一条参考回答。
3. 用 chat template 构造“待生成 prompt”。
4. 训练时让当前策略模型自己生成回答。
5. 再用 reward model 和规则打分。

所以 RL 阶段的 Dataset 输出更像：

```python
{"prompt": "...", "answer": ""}
```

答案不是数据集给的，而是模型 rollout 生成的。

### 4.5 AgentRLDataset：多了 tools 和 gt

Agent RL 的样本会保留：

- `messages`：对话上下文。
- `tools`：可调用工具定义。
- `gt`：用于验证最终结果的标准答案或关键值。

训练时模型可能多轮生成工具调用、接收工具返回、再继续回答。因此 Agent RL 比普通 RL 多了“环境交互”。

---

## 5. 通用训练基础设施

`trainer/trainer_utils.py` 是所有训练脚本共用的地基。

### 5.1 模型初始化

`init_model(...)` 做：

1. 加载 tokenizer。
2. 根据 `MiniMindConfig` 创建 `MiniMindForCausalLM`。
3. 如果 `from_weight != "none"`，加载已有权重。
4. 打印总参数量和可训练参数量。

常见链路是：

```text
pretrain 从 none 开始
full_sft 从 pretrain 开始
dpo / ppo / grpo / agent 从 full_sft 开始
lora 从 full_sft 开始，只训练 LoRA 参数
```

### 5.2 学习率与优化

普通预训练/SFT/DPO/蒸馏脚本使用轻量 cosine 学习率：

```text
lr * (0.1 + 0.45 * (1 + cos(pi * step / total_steps)))
```

优化器基本使用 `AdamW`，并配合：

- 混合精度 `bfloat16/float16`
- 梯度累积
- 梯度裁剪
- DDP 分布式训练
- checkpoint 断点续训
- `torch.compile` 可选加速
- SwanLab/WandB 风格日志

### 5.3 checkpoint

`lm_checkpoint(...)` 会保存两类东西：

1. 推理权重：只保存模型参数，方便后续加载推理。
2. 续训状态：模型、优化器、epoch、step、scaler、scheduler、wandb id 等。

这样训练中断后可以继续跑。

---

## 6. 预训练 Pretrain：先学会语言规律

入口：`trainer/train_pretrain.py`

预训练是整个链路的第一步。它不要求模型会聊天，只要求它通过大量普通文本学习语言统计规律。

### 6.1 数据流

```text
pretrain jsonl text
  ↓
PretrainDataset
  ↓
input_ids / labels
  ↓
model(input_ids, labels=labels)
  ↓
cross entropy loss + MoE aux_loss
```

### 6.2 训练逻辑

每个 batch 中：

1. 把 `input_ids` 和 `labels` 放到 device。
2. 更新当前 step 的学习率。
3. 前向：`res = model(input_ids, labels=labels)`。
4. 总损失：`res.loss + res.aux_loss`。
5. 除以梯度累积步数。
6. 反向传播。
7. 到累积步时做梯度裁剪、优化器更新、清梯度。
8. 定期保存权重和续训 checkpoint。

### 6.3 学到了什么

预训练让模型学会：

- 常见词和短语如何连接。
- 基础语法。
- 一些世界知识。
- 从左到右预测文本的能力。

但它还不一定像“助手”。要让它按指令回答，需要 SFT。

---

## 7. 全量监督微调 Full SFT：把语言模型训练成助手

入口：`trainer/train_full_sft.py`

SFT 的目标是：给定 system/user/tool 上下文，让模型学习 assistant 应该输出什么。

### 7.1 数据流

```text
sft conversations
  ↓
chat_template
  ↓
完整对话文本
  ↓
SFTDataset.generate_labels
  ↓
只保留 assistant 区间 labels
  ↓
model(input_ids, labels=labels)
```

### 7.2 为什么只监督 assistant

如果用户问题也参与 loss，模型会被训练成“继续复述用户问题”。SFT 要训练的是助手行为，所以：

- system/user/tool：作为上下文输入。
- assistant：作为学习目标。

### 7.3 SFT 与预训练的区别

两者都使用交叉熵 next-token loss，但标签 mask 不同：

- 预训练：几乎所有正文 token 都参与 loss。
- SFT：只有 assistant 回复参与 loss。

这就是“同一个模型，同一个 CE loss，因为 label 构造不同，学到的能力不同”。

---

## 8. LoRA 微调：只训练一小撮增量参数

入口：`trainer/train_lora.py`  
实现：`model/model_lora.py`

LoRA 的目标是低成本适配特定领域，比如医疗问答、身份设定、某个私有任务。

### 8.1 LoRA 的直观理解

普通全量微调会改原始线性层权重 `W`。LoRA 不直接大改 `W`，而是增加一个低秩旁路：

```text
原输出：xW
LoRA 输出：xW + xAB
```

其中 `A` 和 `B` 是小矩阵，参数量远小于原始 `W`。

### 8.2 项目中如何实现

`apply_lora(model)` 会遍历模型中的线性层，并给符合条件的 `nn.Linear` 加上 `module.lora`。然后把原 forward 替换成：

```python
return original_linear(x) + lora(x)
```

训练脚本随后：

1. 加载 `full_sft` 基座。
2. 注入 LoRA。
3. 冻结所有非 LoRA 参数。
4. 只把 LoRA 参数交给 optimizer。
5. 数据仍然用 `SFTDataset`。
6. 保存时只保存 LoRA 权重。

### 8.3 LoRA 适合什么

适合：

- 小数据集微调。
- 领域适配。
- 多个任务维护多份小权重。
- 显存/时间有限的场景。

不适合：

- 希望大幅改变模型基础能力。
- 需要从底层重塑语言能力的阶段。

---

## 9. DPO：不用在线 RL，也能做偏好对齐

入口：`trainer/train_dpo.py`

DPO 的数据是一题两答：chosen 比 rejected 更好。它不需要模型在线 rollout，也不需要训练 critic。

### 9.1 DPO 要优化什么

DPO 希望策略模型相对参考模型而言，更偏向 chosen，远离 rejected。

它会比较：

```text
策略模型：logP(chosen) - logP(rejected)
参考模型：logP(chosen) - logP(rejected)
```

如果策略模型比参考模型更能区分好坏答案，loss 就会降低。

### 9.2 项目中的流程

```text
chosen/rejected conversations
  ↓
DPODataset
  ↓
chosen tokens + rejected tokens + mask
  ↓
policy model 计算 log_probs
  ↓
reference model 计算 log_probs（冻结）
  ↓
dpo_loss
  ↓
更新 policy model
```

实现细节：

- `ref_model` 从同一个 `from_weight` 初始化，并冻结。
- `logits_to_log_probs(...)` 从 logits 里取出目标 token 的 log probability。
- `dpo_loss(...)` 按 chosen/rejected 分半计算偏好损失。
- mask 仍然只关注 assistant 回复区间。

### 9.3 DPO 的特点

- 比 PPO 简单，不需要 rollout。
- 依赖高质量偏好数据。
- 学的是“偏好排序”，不是直接模仿标准答案。
- 学习率通常很小，避免破坏 SFT 后的基础能力。

---

## 10. 知识蒸馏 Distillation：让学生模型模仿老师模型

入口：`trainer/train_distillation.py`

蒸馏的目标是把大模型或 MoE 模型的输出分布迁移给小模型。

### 10.1 两种监督信号

蒸馏脚本同时使用：

1. **CE loss**：学生对真实标签的交叉熵。
2. **Distillation KL loss**：学生输出分布靠近教师输出分布。

总损失：

```text
loss = alpha * CE + (1 - alpha) * KL
```

`temperature` 会软化 teacher logits，让学生看到“不只是标准答案 token，其他候选 token 的相对可能性”。

### 10.2 项目中的流程

```text
SFTDataset
  ↓
student forward
  ↓
teacher forward（no_grad, eval）
  ↓
CE(student, labels)
  +
KL(student logits, teacher logits)
  ↓
更新 student
```

典型用法是 MoE teacher 蒸馏 Dense student，或者大 hidden/layer teacher 蒸馏小模型。

---

## 11. PPO：带 Critic 的在线强化学习

入口：`trainer/train_ppo.py`

PPO 是更接近传统 RLHF 的做法：模型先生成回答，然后奖励模型打分，再根据奖励更新策略。

### 11.1 参与者

PPO 里有四个模型/组件：

- **Actor**：当前要训练的策略模型，负责生成回答。
- **Reference Model**：冻结的参考模型，用于 KL 约束，防止 Actor 跑偏。
- **Critic**：价值模型，估计某个 token 位置之后能拿到多少奖励。
- **Reward Model**：外部奖励模型，给最终回答打分。

项目里的 `CriticModel` 继承 `MiniMindForCausalLM`，但加了 `value_head`，输出每个位置的 value。

### 11.2 PPO 训练流程

```text
prompt
  ↓
Actor rollout 生成 response
  ↓
Reward Model + 规则奖励打分
  ↓
Critic 估计 value
  ↓
计算 advantage / returns
  ↓
PPO clipped policy loss
  +
value loss
  +
KL reference penalty
  ↓
更新 Actor 和 Critic
```

### 11.3 奖励如何计算

`calculate_rewards(...)` 混合了：

- 回答长度奖励/惩罚。
- `<think>` 格式和长度奖励/惩罚。
- 重复 n-gram 惩罚。
- reward model 分数。

这属于 RLAIF/RLHF 常见做法：外部模型和人工规则共同塑造训练信号。

### 11.4 PPO 的特点

- 有 critic，训练更完整但更复杂。
- 需要在线生成，训练速度慢。
- 需要 KL 约束，否则模型可能为了奖励钻空子。
- 实现里还包含 mini-batch、多轮 PPO update、early stop KL、value clipping 等稳定技巧。

---

## 12. GRPO / CISPO：不用 Critic 的组内相对优化

入口：`trainer/train_grpo.py`

GRPO 的思路更轻：同一个 prompt 生成多条回答，然后在这一组内部比较谁更好。

### 12.1 核心流程

```text
每个 prompt 生成 num_generations 条回答
  ↓
Reward Model + 规则给每条回答打分
  ↓
同组 reward 标准化
  ↓
得到 advantage
  ↓
用 policy ratio + KL penalty 更新模型
```

和 PPO 相比，GRPO 不训练 critic。它用同组样本的均值和标准差构造 advantage：

```text
advantage = (reward - group_mean) / (group_std + 1e-4)
```

直观理解：不是问“这条回答绝对有多好”，而是问“同一个问题下，这条回答比其他候选好多少”。

### 12.2 项目中的实现重点

- `RLAIFDataset` 只提供 prompt。
- `rollout_engine` 生成多条 completion。
- `compute_per_token_logps` 计算旧策略、当前策略、参考模型的 token logprob。
- `per_token_kl = exp(ref - policy) - (ref - policy) - 1` 做 KL 惩罚。
- `loss_type` 支持 `grpo` 和 `cispo`。

### 12.3 CISPO 是什么

在代码里，`loss_type == "cispo"` 时，会把 ratio 做上界裁剪：

```python
clamped_ratio = torch.clamp(ratio, max=epsilon_high).detach()
```

它比标准 GRPO 的双侧 PPO clip 更偏向稳定控制高 ratio，属于项目中的一种 RLAIF 变体实现。

---

## 13. Rollout Engine：把生成后端抽象出来

入口：`trainer/rollout_engine.py`

PPO、GRPO、Agent RL 都需要“当前模型先生成一批回答”。这个动作叫 rollout。

项目把 rollout 抽象成统一接口：

```python
RolloutResult(
    output_ids,
    completion_ids,
    per_token_logps,
    completions
)
```

支持两种后端：

### 13.1 TorchRolloutEngine

直接用本地 PyTorch 模型 `generate(...)`：

```text
policy_model.generate
  ↓
得到 output_ids
  ↓
回放完整序列计算 per_token_logps
```

简单直接，适合理解和小规模训练。

### 13.2 SGLangRolloutEngine

通过 HTTP 调 SGLang 服务生成，并返回 token logprobs。训练中模型更新后，`update_policy(...)` 会把最新权重保存到共享目录，再通知 SGLang 热更新。

这样做是为了把“训练”和“高性能推理生成”解耦。

---

## 14. Agent RL：训练模型学会多轮工具调用

入口：`trainer/train_agent.py`

Agent RL 是普通 GRPO/RL 的扩展。它不只是生成一段回答，而是可能经历多轮：

```text
用户问题
  ↓
模型生成 <tool_call>
  ↓
环境执行工具
  ↓
把 <tool_response> 加回上下文
  ↓
模型继续生成
  ↓
最终答案
```

### 14.1 工具系统

代码里内置了一组模拟工具：

- `calculate_math`
- `unit_converter`
- `get_current_weather`
- `get_current_time`
- `get_exchange_rate`
- `translate_text`

模型生成的工具调用需要符合：

```text
<tool_call>
{"name": "...", "arguments": {...}}
</tool_call>
```

`parse_tool_calls(...)` 会解析这些 JSON；`execute_tool(...)` 会执行模拟工具并返回结果。

### 14.2 多轮 rollout

`rollout_single(...)` 做：

1. 根据 messages/tools 构造 prompt。
2. 模型生成一段输出。
3. 如果没有 tool_call，结束。
4. 如果有 tool_call，执行工具。
5. 把工具结果作为 `tool` 消息加入 messages。
6. 再次调用 chat template，继续下一轮。
7. 最多执行 `max_turns` 轮。

训练时还要记录：

- 哪些 token 是模型自己生成的，参与 policy loss。
- 哪些 token 是工具观察结果，不参与 policy loss。
- 旧策略 logprob，用于 ratio。

### 14.3 Agent 奖励

Agent RL 的奖励比普通回答更复杂：

- 工具调用标签是否闭合。
- 工具名是否合法。
- 参数是否完整。
- 工具调用数量是否和任务需要匹配。
- 最终答案是否包含 `gt` 中的目标值。
- 是否未完成多轮调用。
- 是否重复输出。

所以 Agent RL 训练的是“会不会按格式调用工具，并利用工具结果完成任务”。

---

## 15. 几种微调方式的对比

| 阶段 | 入口脚本 | 起点权重 | 数据形式 | 核心目标 | 更新什么 |
|---|---|---|---|---|---|
| Full SFT | `train_full_sft.py` | `pretrain` | conversations | 学会按指令回答 | 全部参数 |
| LoRA | `train_lora.py` | `full_sft` | conversations | 低成本领域适配 | LoRA 参数 |
| DPO | `train_dpo.py` | `full_sft` | chosen/rejected | 偏好 chosen、远离 rejected | 策略模型 |
| Distillation | `train_distillation.py` | student/teacher 权重 | conversations | 学生模仿教师分布 | 学生模型 |
| PPO | `train_ppo.py` | `full_sft` | prompts | 奖励驱动在线 RL | Actor + Critic |
| GRPO/CISPO | `train_grpo.py` | `full_sft` | prompts | 组内相对奖励优化 | 策略模型 |
| Agent RL | `train_agent.py` | `full_sft` | messages/tools/gt | 学会多轮工具调用 | 策略模型 |

可以用一句话区分：

- **SFT**：老师给标准答案，模型照着学。
- **LoRA**：不动大模型主体，只加小插件学新任务。
- **DPO**：给好坏答案，让模型更偏好好的。
- **蒸馏**：让小模型模仿大模型的输出分布。
- **PPO**：模型先答，奖励模型评分，再用 actor-critic 更新。
- **GRPO**：同题多答，组内比较，用相对分数更新。
- **Agent RL**：模型不仅要答，还要会调用工具、观察结果、完成任务。

---

## 16. 从零到可用模型的推荐训练顺序

如果按项目主线理解，可以是：

```text
1. train_tokenizer.py（学习用，通常不建议重训）
2. train_pretrain.py
3. train_full_sft.py
4. 可选：
   - train_lora.py：领域适配
   - train_dpo.py：偏好对齐
   - train_distillation.py：模型压缩/迁移
   - train_grpo.py / train_ppo.py：RLAIF
   - train_agent.py：工具调用与 Agent 能力
5. eval_llm.py / scripts/web_demo.py / scripts/serve_openai_api.py 推理服务
```

训练产物通常保存在 `out/`，续训状态保存在 `checkpoints/`。

---

## 17. 读源码时最重要的理解方式

读 MiniMind 不建议一开始就陷入所有训练参数。更好的方式是抓住三个问题：

### 17.1 输入是什么

每个训练阶段先看 Dataset：

- 返回的是 `input_ids/labels`？
- 还是 `chosen/rejected/mask`？
- 还是 `prompt`？
- 哪些 token 参与 loss？

### 17.2 模型输出是什么

`MiniMindForCausalLM` 主要输出：

- `logits`
- `loss`
- `aux_loss`
- `past_key_values`

不同训练脚本只是选择不同输出继续加工。

### 17.3 loss 是什么

训练阶段的本质区别在 loss：

- Pretrain/SFT：交叉熵。
- LoRA：交叉熵，但只更新 LoRA。
- DPO：偏好排序 loss。
- Distillation：CE + KL。
- PPO：policy loss + value loss + KL。
- GRPO/CISPO：组内 advantage policy loss + KL。
- Agent RL：GRPO/CISPO 风格 loss + 工具环境奖励。

只要这三点清楚，项目结构就不会乱。

---

## 18. 一个完整样本如何流过系统

以 SFT 为例：

```text
原始样本：
{"conversations": [{"role": "user", ...}, {"role": "assistant", ...}]}

1. SFTDataset 读取 conversations
2. pre_processing_chat 可能补 system prompt
3. tokenizer.apply_chat_template 转成模板文本
4. tokenizer 编码成 input_ids
5. generate_labels 找 assistant 区间
6. 非 assistant 的 label 置为 -100
7. DataLoader 组成 batch
8. model(input_ids, labels=labels)
9. MiniMindModel 得到 hidden states
10. lm_head 得到 logits
11. logits 右移预测 labels
12. cross entropy 得到 loss
13. 如果是 MoE，加 aux_loss
14. backward + optimizer.step
15. 保存权重
```

以 GRPO 为例：

```text
原始样本：
{"conversations": [...]}

1. RLAIFDataset 构造 prompt
2. rollout_engine 让当前模型生成多条回答
3. reward_model + 规则给每条回答打分
4. 同组 reward 标准化得到 advantage
5. 当前模型、旧策略、参考模型分别提供 logprob
6. 计算 ratio 和 KL penalty
7. 得到 policy loss
8. backward + optimizer.step
9. 更新 rollout engine 中的策略权重
```

---

## 19. 总结

MiniMind 的架构可以概括为：

```text
一个极简 Decoder-only Transformer 主干
  +
一套强约束的 tokenizer/chat template 协议
  +
多个 Dataset 把不同任务转成 token 训练问题
  +
多个训练脚本实现不同优化目标
```

它最适合用来学习“大模型到底怎么从零训练出来”。预训练让模型学语言，SFT 让它像助手，LoRA 让它低成本适配领域，DPO 让它学习偏好，蒸馏让它模仿老师，PPO/GRPO/Agent RL 则让它通过奖励改进行为。

理解这个项目的关键不是背某个公式，而是反复追问：**这一阶段的数据长什么样、哪些 token 算 loss、模型输出如何被转换成训练信号。** 抓住这条线，整个 MiniMind 就会从一堆脚本变成一条清晰的训练流水线。
