# MiniMind 项目系统学习路径

这份文档面向“想把 MiniMind 真正学透”的读者。目标不是只知道如何跑通命令，而是建立一条从整体架构到具体模块、从基础训练到 RL 扩展、从源码阅读到动手实验的系统学习路径。

如果你时间有限，可以先只看这三部分：

1. `model/model_minimind.py`：理解模型主干。
2. `dataset/lm_dataset.py` + `trainer/train_pretrain.py` + `trainer/train_full_sft.py`：理解数据如何进入训练。
3. `scripts/serve_openai_api.py` + `eval_llm.py`：理解模型如何被推理和服务化。

---

## 1. 先建立全局认知

### 1.1 这个项目本质上是什么

MiniMind 不是一个重工程封装的“大模型平台”，而是一个**教学型、白盒型、端到端可复现的极简 LLM 项目**。它有几个很鲜明的特点：

- 重点在“从 0 理解”而不是“调库调用”。
- 核心模型结构直接用 PyTorch 实现，便于你顺着张量流去读。
- 不同训练阶段被拆成独立脚本，而不是隐藏在一个统一 Trainer 框架后面。
- 项目主线非常清楚：`模型定义 -> 数据处理 -> 训练脚本 -> 推理接口 -> 评测/扩展`。

### 1.2 仓库结构怎么理解

```text
minimind/
├── model/        # 模型结构、LoRA、Tokenizer配置
├── dataset/      # 数据集读取与聊天模板数据组织
├── trainer/      # 各训练阶段脚本 + 通用训练工具 + rollout引擎
├── scripts/      # 服务化、Web Demo、模型格式转换、ToolCall评测
├── eval_llm.py   # 本地命令行推理入口
├── README.md     # 项目总说明
└── requirements.txt
```

### 1.3 推荐的全局视角

先不要急着逐行读代码。先把它看成下面这条链路：

```mermaid
flowchart LR
    A["Tokenizer / Chat Template"] --> B["Dataset"]
    B --> C["MiniMind Model"]
    C --> D["Pretrain / SFT / LoRA / DPO / PPO / GRPO / Agent RL"]
    C --> E["eval_llm.py"]
    C --> F["OpenAI API / Web Demo"]
    D --> G["权重导出 / 格式转换 / 评测"]
```

这条链路里最重要的是两个核心问题：

- 数据在什么格式下进入模型？
- 同一个模型主干如何被不同训练目标复用？

---

## 2. 学习前置知识

正式阅读源码前，建议你至少具备下面这些基础：

- Python 基础语法，特别是类、装饰器、上下文管理器。
- PyTorch 基础：`nn.Module`、`forward`、`Dataset`、`DataLoader`、反向传播、混合精度。
- Transformer 基础概念：Embedding、Self-Attention、FFN、RoPE、KV Cache、Causal LM。
- Hugging Face 基础概念：`AutoTokenizer`、`PreTrainedModel`、`GenerationMixin`、chat template。

如果这些知识还不稳，建议先补到“能看懂 Transformer 的前向过程”再来读这个项目，效率会高很多。

---

## 3. 第一阶段：先读主架构，不急着训练

这一阶段的目标是回答一句话：

**MiniMind 的模型主干到底长什么样，它和标准 Decoder-only Transformer 的关系是什么？**

### 3.1 第一站：`model/model_minimind.py`

这是整个项目最重要的文件，建议你花最多时间。

建议阅读顺序如下：

1. `MiniMindConfig`
2. `RMSNorm`
3. `precompute_freqs_cis` / `apply_rotary_pos_emb`
4. `Attention`
5. `FeedForward` / `MOEFeedForward`
6. `MiniMindBlock`
7. `MiniMindModel`
8. `MiniMindForCausalLM`
9. `generate`

### 3.2 阅读时重点看什么

#### A. 配置层

`MiniMindConfig` 里定义了主干的关键超参数：

- `hidden_size`
- `num_hidden_layers`
- `num_attention_heads`
- `num_key_value_heads`
- `max_position_embeddings`
- `use_moe`
- `num_experts`
- `num_experts_per_tok`

你要建立一个意识：**后面的很多训练脚本，其实几乎都只是换训练目标和数据，不会改这个主干。**

#### B. 位置编码与注意力

重点理解这几个函数：

- `precompute_freqs_cis`
- `apply_rotary_pos_emb`
- `repeat_kv`
- `Attention.forward`

你要回答下面几个问题：

- Q、K、V 是怎么投影出来的？
- 为什么需要 `num_key_value_heads` 和 `repeat_kv`？
- RoPE 是在什么阶段作用到 Q/K 上的？
- 推理时 `past_key_value` 是怎么拼接的？
- 为什么有 `flash_attn` 分支和手写 attention 分支？

如果你能把 `Attention.forward` 的张量形状画出来，这一块就基本吃透了。

#### C. MLP 与 MoE

这个项目把 Dense 和 MoE 放在同一个主干里切换：

- `FeedForward` 对应普通 FFN。
- `MOEFeedForward` 对应专家路由版本。

重点看：

- router 如何打分
- `topk` 专家如何选中
- token 如何分发到 expert
- auxiliary loss 如何计算

这里非常适合做一个对比笔记：

- Dense FFN：所有 token 走同一个前馈层。
- MoE FFN：每个 token 只走部分专家，训练时还要约束路由负载均衡。

#### D. 模型封装

`MiniMindModel` 是纯 backbone，输出：

- `hidden_states`
- `presents`
- `aux_loss`

`MiniMindForCausalLM` 在 backbone 上加了：

- `lm_head`
- 语言建模 loss
- 生成接口 `generate`

这部分你要重点理解：

- 为什么 `embed_tokens.weight` 和 `lm_head.weight` 共享
- `labels` 是怎么右移计算 next-token loss 的
- `aux_loss` 为什么要和主 loss 相加
- 自定义 `generate` 如何支持采样、缓存和流式输出

### 3.3 这一阶段的产出

学完这一阶段，建议你自己写出一页笔记，至少包括：

- MiniMind 的一层 Block 结构图
- Attention 的输入输出形状
- Dense 与 MoE 的区别
- `MiniMindModel` 和 `MiniMindForCausalLM` 的职责边界

如果这一步没吃透，后面的训练脚本会看得很碎。

---

## 4. 第二阶段：理解 Tokenizer 与 Prompt 格式

这一阶段的目标是回答：

**模型为什么能理解多轮对话、思考标签和工具调用？**

### 4.1 先看 `trainer/train_tokenizer.py`

虽然 README 明确说不建议重复训练 tokenizer，但这个脚本非常适合学习，因为它把以下事情讲透了：

- BPE tokenizer 如何训练
- 特殊 token 如何设计
- chat template 如何嵌入 tokenizer 配置

重点关注三件事：

1. 特殊 token 设计
2. `chat_template`
3. `open_thinking` / `tool_call` / `tool_response` 的模板支持

### 4.2 你需要理解的核心点

#### A. 词表不只是分词

这里的 tokenizer 不只是“把文本切成 token”，还承担协议设计：

- `<|im_start|>` / `<|im_end|>`：消息边界
- `<think>` / `</think>`：思考过程标记
- `<tool_call>` / `</tool_call>`：工具调用结构
- `<tool_response>` / `</tool_response>`：工具返回结果

也就是说，这个项目把“多轮对话协议”和“模型训练格式”绑定到了 tokenizer/chat template 上。

#### B. Chat Template 是整个项目的隐形中枢

很多人读训练脚本时会困惑：为什么模型知道 system/user/assistant/tool 的角色？

答案在 `chat_template`。

它决定了：

- 多轮消息如何序列化为纯文本
- assistant 的训练 target 在哪里开始
- tool call 如何编码到输入序列
- thinking 如何开启或关闭

后面你会发现，`dataset/lm_dataset.py`、`eval_llm.py`、`serve_openai_api.py`、`train_agent.py` 都依赖这个约定。

### 4.3 这一阶段的建议实践

- 把 `train_tokenizer.py` 中的 `chat_template` 单独复制出来通读一遍。
- 手工构造一段 messages，调用 `tokenizer.apply_chat_template(..., tokenize=False)` 看结果。
- 比较 `open_thinking=True/False` 时 prompt 的差异。

---

## 5. 第三阶段：理解数据如何进入模型

这一阶段的目标是回答：

**项目里不同训练任务的数据长什么样，它们如何变成 `input_ids` 和监督信号？**

### 5.1 核心文件：`dataset/lm_dataset.py`

建议按下面顺序看：

1. `pre_processing_chat`
2. `post_processing_chat`
3. `PretrainDataset`
4. `SFTDataset`
5. `DPODataset`
6. `RLAIFDataset`
7. `AgentRLDataset`

### 5.2 每个 Dataset 的职责

#### A. `PretrainDataset`

最简单，逻辑接近标准 Causal LM：

- 读 `text`
- tokenizer 编码
- 前后加 BOS/EOS
- pad 到固定长度
- pad 部分 label 设为 `-100`

它适合你理解“最原始的语言建模训练长什么样”。

#### B. `SFTDataset`

这是最值得细读的数据类，因为它体现了聊天模型监督训练的核心：

- 先把 `conversations` 通过 chat template 组织成 prompt
- 再生成 `input_ids`
- 最后通过 `generate_labels` 只让 assistant 段参与 loss

重点理解：

- 为什么不是所有 token 都参与监督
- `bos_id` / `eos_id` 如何用来定位 assistant 回复区间
- tool use 数据为什么需要特殊保留

如果你理解了 `SFTDataset.generate_labels`，你就真正理解了“聊天模型监督微调”的标签构造。

#### C. `DPODataset`

这里开始进入偏好学习：

- 同一个样本有 `chosen` 和 `rejected`
- 两者都通过 chat template 编码
- 再分别生成 loss mask

你需要抓住的不是细节代码，而是思想：

- SFT 是“对正确答案做 next-token 拟合”
- DPO 是“让 chosen 比 rejected 更优”

#### D. `RLAIFDataset`

这是 RL 阶段的数据入口，返回的不是标准标签，而是：

- `prompt`
- 空答案占位

因为 RL 训练的回答是在线 rollout 出来的，不是直接从数据集中读标准 token 序列。

#### E. `AgentRLDataset`

和 `RLAIFDataset` 相比，它保留了：

- `messages`
- `tools`
- `gt`

说明 Agent RL 的训练不仅要生成文本，还要在多轮工具调用环境里根据 ground truth 奖励优化。

### 5.3 这一阶段的关键问题

读完后你应该能回答：

- 预训练和 SFT 的 label 构造有什么区别？
- DPO 为什么需要 chosen/rejected 成对样本？
- RL 数据为什么只给 prompt，不直接给 labels？
- Agent RL 里的 `tools` 和 `gt` 各自扮演什么角色？

---

## 6. 第四阶段：理解训练框架的公共骨架

这一阶段的目标是回答：

**为什么这么多训练脚本看起来长得很像？**

### 6.1 核心文件：`trainer/trainer_utils.py`

这个文件是所有训练脚本的“公共地基”。

建议重点看：

- `get_lr`
- `init_distributed_mode`
- `setup_seed`
- `lm_checkpoint`
- `init_model`
- `SkipBatchSampler`
- `LMForRewardModel`

### 6.2 要形成的认知

这个仓库虽然没有统一 Trainer 类，但实际上有统一训练骨架：

1. 初始化分布式环境
2. 构造 `MiniMindConfig`
3. 加载模型和 tokenizer
4. 构造 Dataset / DataLoader
5. 定义 optimizer / scaler / scheduler
6. 前向计算 loss
7. 反向传播与梯度裁剪
8. 定期保存 checkpoint
9. 支持 resume

也就是说，项目设计哲学不是“高度抽象封装”，而是“让每个训练阶段的差异显式暴露出来”。

### 6.3 这里特别值得学的点

#### A. `lm_checkpoint`

这个函数做得比表面上更完整：

- 保存模型权重
- 保存优化器状态
- 保存 epoch/step
- 保存 scaler
- 兼容 DDP
- 支持 world size 变化后的 step 转换

如果你未来要自己写训练脚本，这个函数很有参考价值。

#### B. `init_model`

统一负责：

- 加载 tokenizer
- 构建 `MiniMindForCausalLM`
- 按需从已有权重初始化

后面所有训练脚本几乎都从这里起步。

---

## 7. 第五阶段：先吃透最核心的两条训练主线

如果你只能选两个训练脚本认真读，请优先读：

1. `trainer/train_pretrain.py`
2. `trainer/train_full_sft.py`

这是整个项目最核心、最基础、最值得先掌握的两条线。

### 7.1 预训练：`trainer/train_pretrain.py`

建议你重点看：

- 参数解析
- `PretrainDataset` 如何接入
- 学习率更新逻辑
- 混合精度与梯度累积
- checkpoint 保存逻辑

你会发现它的 loss 非常朴素：

- `res.loss`
- `res.aux_loss`

也就是“语言建模 loss + MoE 辅助 loss”。

学习这一部分时，不要只看脚本流程，要不断回连到模型文件：

- `res.loss` 在哪里计算？
- `res.aux_loss` 在哪里产生？

### 7.2 全量监督微调：`trainer/train_full_sft.py`

这个脚本结构和预训练很像，但最重要的变化有两个：

- 数据从 `PretrainDataset` 换成 `SFTDataset`
- 初始化权重通常来自 `pretrain`

这里是你理解“同一模型主干，不同训练目标”的最佳案例。

建议你做一个对照表：

| 维度 | Pretrain | Full SFT |
|---|---|---|
| 数据类 | `PretrainDataset` | `SFTDataset` |
| 输入内容 | 原始文本 | 多轮对话模板 |
| label | 几乎全序列 | 只监督 assistant 段 |
| 初始化 | 可从零开始 | 常基于预训练权重 |

### 7.3 这阶段必须完成的实践

建议至少做以下一个小实验：

- 打印一条 `SFTDataset` 样本的 `input_ids` 和 `labels`
- 验证只有 assistant 回复区间参与 loss

这个实验会让你对聊天模型训练建立非常直观的理解。

---

## 8. 第六阶段：再扩展到 LoRA 与模型转换

这一阶段的目标是回答：

**为什么项目既支持全量微调，也支持参数高效微调？**

### 8.1 先看 `model/model_lora.py`

这里实现了一个非常“白盒”的 LoRA：

- `LoRA`
- `apply_lora`
- `load_lora`
- `save_lora`
- `merge_lora`

它的教学意义很强，因为没有借助 `peft` 的高层封装。

你要重点理解：

- 低秩增量是如何插到线性层上的
- 为什么这里只给方阵线性层打 LoRA
- 保存 LoRA 权重和保存全量权重有什么不同
- 合并 LoRA 权重的数学本质是什么

### 8.2 再看 `trainer/train_lora.py`

这个脚本的关键点是：

- 先加载基础模型
- 再 `apply_lora(model)`
- 冻结非 LoRA 参数
- 优化器只接收 LoRA 参数

这部分很适合你对比全量 SFT 和 LoRA SFT 的差异。

### 8.3 补充：`scripts/convert_model.py`

这个脚本负责模型格式转换，建议放在 LoRA 后面看，因为此时你更容易理解：

- 原生 PyTorch 权重和 Transformers 权重的映射关系
- 为什么要支持权重导出
- 合并 LoRA 后为什么常常还要导出成新模型

---

## 9. 第七阶段：理解偏好学习与强化学习路线

这一阶段建议按“由浅入深”的顺序来：

1. `trainer/train_dpo.py`
2. `trainer/train_grpo.py`
3. `trainer/train_ppo.py`
4. `trainer/rollout_engine.py`
5. `trainer/train_agent.py`

这是整个项目里最难的一组代码，不建议一上来就啃。

### 9.1 DPO：先理解离线偏好学习

`trainer/train_dpo.py` 是最合适的 RL 前置阅读材料。

重点关注：

- `logits_to_log_probs`
- `dpo_loss`
- policy model 与 ref model 的区别

你只要先抓住一句话：

**DPO 不需要在线采样环境，它利用 chosen/rejected 对，把“更偏好 chosen”转化为优化目标。**

### 9.2 GRPO / PPO：再理解在线采样

`trainer/train_grpo.py` 和 `trainer/train_ppo.py` 开始引入 rollout。

建议阅读重点：

- 如何从 prompt 在线生成 completion
- 如何算 reward
- 如何计算 per-token logprob
- 如何引入 reference model 的 KL 约束

这时你会发现，训练已经不再是单纯的“喂 labels 监督学习”，而是：

- 先采样
- 再打分
- 再更新策略

### 9.3 `trainer/rollout_engine.py` 是 RL 代码的中轴

这个文件很重要，因为它把“生成后端”抽象出来了：

- `TorchRolloutEngine`
- `SGLangRolloutEngine`

你需要理解它解决的问题：

- 训练时需要频繁 rollout
- rollout 可以来自本地模型，也可以来自外部服务
- 无论后端如何变化，训练代码都希望拿到统一的结果：
  - `output_ids`
  - `completion_ids`
  - `per_token_logps`
  - `completions`

这也是整个项目里少数“明显带架构设计味道”的地方。

### 9.4 Agent RL：最后再读 `trainer/train_agent.py`

这是项目里复杂度最高的训练脚本之一。建议你最后再看。

重点不是逐行死抠，而是先抓整体流程：

1. 从数据集中读出 `messages/tools/gt`
2. 按 chat template 构造上下文
3. 模型生成 `<tool_call>`
4. 模拟执行工具
5. 把 tool response 继续拼回上下文
6. 多轮 rollout 后根据 ground truth 与格式质量计算奖励
7. 再用类似 GRPO/CISPO 的方式更新模型

如果你读到这里能明白：

- 为什么 Agent RL 要保存 `response_mask`
- 为什么要区分模型生成 token 和环境观察 token
- 为什么奖励既看 tool 调用格式，也看最终答案命中情况

那你对这个项目的高级部分就已经掌握得很扎实了。

---

## 10. 第八阶段：理解推理、服务化与 Demo

这一阶段的目标是回答：

**训练好的模型是怎么被用起来的？**

推荐顺序：

1. `eval_llm.py`
2. `scripts/chat_api.py`
3. `scripts/serve_openai_api.py`
4. `scripts/web_demo.py`
5. `scripts/eval_toolcall.py`

### 10.1 `eval_llm.py`

这是最简单直接的推理入口。

适合理解：

- 如何加载本地权重
- 如何构造聊天 prompt
- 如何调用 `model.generate`
- 如何测试 `open_thinking`

### 10.2 `scripts/chat_api.py`

这个脚本不是服务端，而是一个 OpenAI API 客户端示例。

你可以把它看成：

- 如何从“客户端视角”调用兼容 OpenAI 的接口
- 如何处理流式输出
- 如何读取 `reasoning_content`

### 10.3 `scripts/serve_openai_api.py`

这是服务化的关键文件。

重点理解：

- 如何把模型包装成 `/v1/chat/completions`
- 如何兼容 OpenAI 风格的请求/响应格式
- 如何解析 `<think>` 与 `<tool_call>`
- 为什么服务层要把文本协议转换成结构化字段

这是从“训练项目”迈向“可接入应用”的关键一步。

### 10.4 `scripts/web_demo.py`

它不是学习模型原理的重点，但非常适合理解：

- thinking 展示如何在前端处理
- tool call 如何在交互层表现
- 一个最小聊天界面需要哪些状态管理

### 10.5 `scripts/eval_toolcall.py`

这个脚本很适合作为功能验证工具：

- 测试模型是否真的学会了 tool call
- 比较 local backend 和 API backend
- 验证多轮 tool use 流程

---

## 11. 推荐的实际学习顺序

如果你想系统推进，我建议按下面顺序学，不要跳。

### 11.1 7 步主路径

1. 读 `README.md`
   目标：建立项目边界感，知道它覆盖哪些训练阶段。

2. 读 `model/model_minimind.py`
   目标：理解模型主干和生成逻辑。

3. 读 `trainer/train_tokenizer.py`
   目标：理解 chat template、thinking、tool call 的协议。

4. 读 `dataset/lm_dataset.py`
   目标：理解不同训练任务的数据与标签构造。

5. 读 `trainer/trainer_utils.py` + `trainer/train_pretrain.py` + `trainer/train_full_sft.py`
   目标：掌握最核心训练闭环。

6. 读 `model/model_lora.py` + `trainer/train_lora.py` + `scripts/convert_model.py`
   目标：掌握参数高效微调与权重导出。

7. 读 `trainer/train_dpo.py` -> `trainer/train_grpo.py` -> `trainer/train_ppo.py` -> `trainer/rollout_engine.py` -> `trainer/train_agent.py`
   目标：从偏好学习一路走到 Agent RL。

### 11.2 最后收尾

最后再看：

- `eval_llm.py`
- `scripts/serve_openai_api.py`
- `scripts/web_demo.py`
- `scripts/eval_toolcall.py`

这样你会更容易把“训练”和“使用”串起来。

---

## 12. 一条更适合初学者的四周学习计划

### 第 1 周：吃透模型主干

- 阅读 `model/model_minimind.py`
- 手画一层 Transformer Block
- 搞清楚 Dense 与 MoE 的切换
- 跑通一次最简单的 `eval_llm.py`

本周目标：

- 能独立讲清楚 MiniMind 的前向过程

### 第 2 周：吃透数据与 SFT

- 阅读 `trainer/train_tokenizer.py`
- 阅读 `dataset/lm_dataset.py`
- 阅读 `trainer/train_pretrain.py`
- 阅读 `trainer/train_full_sft.py`

本周目标：

- 能解释一条对话样本如何变成训练标签

### 第 3 周：吃透微调与模型导出

- 阅读 `model/model_lora.py`
- 阅读 `trainer/train_lora.py`
- 阅读 `scripts/convert_model.py`
- 对比 full SFT 与 LoRA 的训练差异

本周目标：

- 能解释为什么 LoRA 能低成本适配模型

### 第 4 周：吃透偏好学习、RL 与服务化

- 阅读 `trainer/train_dpo.py`
- 阅读 `trainer/rollout_engine.py`
- 阅读 `trainer/train_grpo.py` / `trainer/train_ppo.py`
- 最后阅读 `trainer/train_agent.py`
- 补充阅读 `scripts/serve_openai_api.py`

本周目标：

- 能从系统角度讲清楚模型如何从“文本生成器”变成“可工具调用的 Agent”

---

## 13. 每个阶段最值得自己动手做的实验

为了避免“看懂了但其实没掌握”，建议每个阶段做一个最小实验。

### 实验 1：打印一层 Attention 的张量形状

位置：`model/model_minimind.py`

目标：

- 看清 `q/k/v`、RoPE、KV cache 的形状变化

### 实验 2：手工构造 messages，观察 chat template 输出

位置：`trainer/train_tokenizer.py`

目标：

- 理解多轮对话、thinking、tool call 是如何编码成文本的

### 实验 3：打印一条 SFT 样本的 label mask

位置：`dataset/lm_dataset.py`

目标：

- 确认只有 assistant 回复部分参与监督

### 实验 4：比较 Full SFT 与 LoRA 的可训练参数量

位置：`trainer/train_full_sft.py` 与 `trainer/train_lora.py`

目标：

- 直观看到参数高效微调的意义

### 实验 5：跟踪一次 DPO 的 chosen/rejected loss

位置：`trainer/train_dpo.py`

目标：

- 理解偏好学习不是简单 CE loss

### 实验 6：跟踪一次 GRPO/Agent rollout

位置：`trainer/rollout_engine.py` 与 `trainer/train_agent.py`

目标：

- 理解“先生成、再打分、再更新”的在线训练闭环

---

## 14. 阅读时最容易卡住的几个点

### 14.1 为什么训练脚本这么多，看起来又很像

因为项目有意把不同训练范式拆成独立脚本，保留“显式差异”，方便教学与对比。

### 14.2 为什么很多逻辑绕了一圈又回到 chat template

因为这个项目里，多轮对话、thinking、tool use 本质上都是通过统一文本协议表达的，chat template 是总入口。

### 14.3 为什么 RL 部分一下子复杂很多

因为它比 SFT 多了三件事：

- 在线生成
- 奖励建模
- reference policy / KL 约束

再加上 Agent RL 还引入了工具环境，所以复杂度明显上升。

### 14.4 为什么建议最后再读 Agent RL

因为它同时叠加了：

- 多轮对话
- tool call
- rollout
- reward
- policy optimization

如果前面的 Dense/SFT/DPO/GRPO 没稳，直接读它很容易迷路。

---

## 15. 学完后的自测清单

如果下面这些问题你都能比较顺地回答，说明这个项目你已经学得很扎实了。

- `MiniMindForCausalLM` 和 `MiniMindModel` 的区别是什么？
- MiniMind 的 attention 是如何处理 KV cache 的？
- `use_moe=True` 时，多出来的训练信号是什么？
- `SFTDataset.generate_labels` 为什么只监督 assistant 段？
- LoRA 为什么可以只训练极少参数？
- DPO 的目标和 SFT 的目标本质差别是什么？
- PPO/GRPO 为什么需要 rollout engine？
- Agent RL 里，tool response 为什么要重新拼回上下文？
- OpenAI API 服务层为什么要把 `<think>` / `<tool_call>` 解析成结构化字段？

---

## 16. 最后给你的建议

学习 MiniMind 最好的方式不是“从头看到尾一遍过”，而是：

1. 先顺着主线读，建立全局地图。
2. 再围绕一个核心问题回头精读，比如“数据如何监督 assistant”或“tool call 如何进入训练”。
3. 每读完一块，就做一个极小实验验证理解。

如果你愿意继续深入，下一步最适合做的不是“继续读更多文件”，而是这三件事之一：

1. 给 `SFTDataset` 加调试打印，彻底看懂标签构造。
2. 跟一遍 `train_pretrain.py` 到 `train_full_sft.py` 的完整训练链。
3. 跟一遍 `serve_openai_api.py` 的请求到响应路径，理解它如何把模型包装成可接入服务。

这样学，速度不会最快，但会最扎实。
