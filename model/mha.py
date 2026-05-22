import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def multi_head_attention(
    x: torch.Tensor,
    q_proj: nn.Linear,
    k_proj: nn.Linear,
    v_proj: nn.Linear,
    out_proj: nn.Linear,
    num_heads: int,
    attention_mask: torch.Tensor | None = None,
    causal: bool = True,
    dropout_p: float = 0.0,
    training: bool = False,
):
    """
    实现多头自注意力 Multi-Head Self-Attention。

    参数:
        x:
            输入张量，形状为 [batch_size, seq_len, hidden_size]

        q_proj / k_proj / v_proj:
            三个线性层，分别把输入 x 映射成 Query、Key、Value

        out_proj:
            输出线性层，用于把多个注意力头拼接后的结果重新映射回 hidden_size

        num_heads:
            注意力头数量

        attention_mask:
            可选 mask，通常用于遮住 padding token
            形状可以是 [batch_size, seq_len]
            其中 1 表示有效 token，0 表示需要被遮住的 token

        causal:
            是否使用因果遮罩
            如果是 Causal LM，比如 GPT，需要设为 True
            这样当前位置只能看自己和前面的 token，不能看未来 token

        dropout_p:
            attention score softmax 后的 dropout 概率

        training:
            当前是否处于训练模式
            只有 training=True 时才会启用 dropout

    返回:
        output:
            多头注意力输出，形状为 [batch_size, seq_len, hidden_size]

        attn_weights:
            注意力权重，形状为 [batch_size, num_heads, seq_len, seq_len]
            可用于可视化每个 token 关注了哪些位置
    """

    batch_size, seq_len, hidden_size = x.shape

    # hidden_size 必须能被 num_heads 整除。
    # 比如 hidden_size=768, num_heads=12，则每个头的维度 head_dim=64。
    assert hidden_size % num_heads == 0

    head_dim = hidden_size // num_heads

    # 1. 线性投影得到 Q、K、V
    # 输入 x: [B, T, C]
    # 输出 q/k/v: [B, T, C]
    q = q_proj(x)
    k = k_proj(x)
    v = v_proj(x)

    # 2. 拆成多个头
    # 原始形状: [B, T, C]
    # 变成: [B, T, H, D]
    # 其中 H=num_heads, D=head_dim, C=H*D
    q = q.view(batch_size, seq_len, num_heads, head_dim)
    k = k.view(batch_size, seq_len, num_heads, head_dim)
    v = v.view(batch_size, seq_len, num_heads, head_dim)

    # 3. 调整维度顺序，方便做矩阵乘法
    # 从 [B, T, H, D] 变成 [B, H, T, D]
    # 这样每个 head 都可以独立计算注意力
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # 4. 计算注意力分数
    # q: [B, H, T, D]
    # k.transpose(-2, -1): [B, H, D, T]
    # scores: [B, H, T, T]
    #
    # scores[b, h, i, j] 表示：
    # 第 b 个样本中，第 h 个注意力头里，第 i 个 token 对第 j 个 token 的关注程度
    scores = torch.matmul(q, k.transpose(-2, -1))

    # 5. 缩放
    # 如果不除以 sqrt(head_dim)，当 head_dim 较大时，点积结果会变大，
    # softmax 后容易变得过于尖锐，训练不稳定。
    scores = scores / math.sqrt(head_dim)

    # 6. causal mask：遮住未来 token
    # 对于 Causal LM，第 i 个 token 不能看到第 i+1、i+2... 个 token。
    if causal:
        # 生成一个上三角矩阵：
        # [[False, True,  True ],
        #  [False, False, True ],
        #  [False, False, False]]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )

        # 被 mask 的位置填成负无穷。
        # softmax 后这些位置的概率会接近 0。
        scores = scores.masked_fill(causal_mask, float("-inf"))

    # 7. padding mask：遮住 padding token
    # attention_mask: [B, T]
    # 1 表示有效 token，0 表示 padding
    if attention_mask is not None:
        # 变成 [B, 1, 1, T]
        # 这样可以广播到 scores 的 [B, H, T, T]
        padding_mask = attention_mask[:, None, None, :].to(torch.bool)

        # padding_mask 为 False 的位置，说明是 padding token，需要遮住
        scores = scores.masked_fill(~padding_mask, float("-inf"))

    # 8. softmax 得到注意力权重
    # attn_weights: [B, H, T, T]
    # 每一行表示当前位置对所有历史位置的关注概率，总和为 1
    attn_weights = F.softmax(scores, dim=-1)

    # 9. dropout
    # 训练时随机丢弃一部分注意力连接，起到正则化作用
    attn_weights = F.dropout(attn_weights, p=dropout_p, training=training)

    # 10. 用注意力权重加权 Value
    # attn_weights: [B, H, T, T]
    # v:            [B, H, T, D]
    # context:      [B, H, T, D]
    context = torch.matmul(attn_weights, v)

    # 11. 把多个头重新拼接起来
    # [B, H, T, D] -> [B, T, H, D]
    context = context.transpose(1, 2)

    # contiguous 是为了保证内存连续，方便 view
    # [B, T, H, D] -> [B, T, C]
    context = context.contiguous().view(batch_size, seq_len, hidden_size)

    # 12. 输出投影
    # 多个 head 拼接后，再经过一个线性层融合信息
    output = out_proj(context)

    return output, attn_weights
