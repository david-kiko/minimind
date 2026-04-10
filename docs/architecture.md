# MiniMind 架构总览

## 1. 主模块总览

训练流水线的 5 大模块和依赖关系：

```mermaid
graph TB
    ENTRY["入口层<br/>train_pretrain.py 等"]
    UTILS["工具层<br/>trainer_utils.py"]
    MODEL["模型层<br/>model_minimind.py"]
    DATA["数据层<br/>lm_dataset.py"]
    RL["RL引擎<br/>rollout_engine.py"]

    ENTRY --> UTILS
    ENTRY --> DATA
    UTILS --> MODEL
    ENTRY -. "RL训练时" .-> RL

    classDef entry fill:#4A90D9,stroke:#2C5F8A,color:#fff
    classDef util fill:#F5A623,stroke:#C77D00,color:#fff
    classDef model fill:#7B68EE,stroke:#4B3BA8,color:#fff
    classDef data fill:#50C878,stroke:#2E8B57,color:#fff
    classDef rl fill:#E74C3C,stroke:#A93226,color:#fff

    class ENTRY entry
    class UTILS util
    class MODEL model
    class DATA data
    class RL rl
```

---

## 2. 入口层 — 训练阶段一览

各训练阶段按复杂度递进，每个都是独立的入口脚本：

```mermaid
graph LR
    subgraph 基础训练
        T1["train_pretrain.py<br/>预训练"]
        T2["train_full_sft.py<br/>监督微调"]
        T3["train_lora.py<br/>LoRA微调"]
    end

    subgraph 偏好对齐
        T4["train_dpo.py<br/>DPO"]
        T5["train_ppo.py<br/>PPO"]
        T6["train_grpo.py<br/>GRPO"]
    end

    subgraph 高级训练
        T7["train_agent.py<br/>Agent RL"]
        T8["train_distillation.py<br/>知识蒸馏"]
    end

    T1 -->|续训| T2
    T2 -->|高效微调| T3
    T2 -->|偏好优化| T4
    T2 -->|RL对齐| T5
    T2 -->|RL对齐| T6
    T6 -->|工具调用| T7

    classDef base fill:#4A90D9,stroke:#2C5F8A,color:#fff
    classDef align fill:#F5A623,stroke:#C77D00,color:#fff
    classDef adv fill:#E74C3C,stroke:#A93226,color:#fff

    class T1,T2,T3 base
    class T4,T5,T6 align
    class T7,T8 adv
```

---

## 3. 工具层 — trainer_utils.py

所有训练脚本共用的基础设施：

```mermaid
graph TB
    subgraph trainer_utils.py
        IM["init_model()<br/>初始化模型+Tokenizer"]
        LR["get_lr()<br/>余弦学习率调度"]
        CKP["lm_checkpoint()<br/>断点保存/恢复"]
        DIST["init_distributed_mode()<br/>多卡分布式初始化"]
        SEED["setup_seed()<br/>随机种子"]
        PARAMS["get_model_params()<br/>参数量统计"]
    end

    IM --> |"创建"| MODEL["MiniMindForCausalLM"]
    IM --> |"加载"| TOKENIZER["Tokenizer"]

    classDef util fill:#F5A623,stroke:#C77D00,color:#fff
    classDef target fill:#7B68EE,stroke:#4B3BA8,color:#fff

    class IM,LR,CKP,DIST,SEED,PARAMS util
    class MODEL,TOKENIZER target
```

---

## 4. 模型层 — model_minimind.py

训练脚本中 `model(input_ids, labels=labels)` 这一行，背后是整个 Transformer 的前向传播。本节展开这一行的完整调用链。

### 结构总览

```mermaid
graph TB
    LM["MiniMindForCausalLM<br/>语言模型（训练+生成）"]
    LM --> CORE["MiniMindModel<br/>Transformer 主体"]
    LM --> HEAD["LM Head<br/>输出投影到词表"]

    CORE --> EMB["Embedding<br/>词嵌入"]
    CORE --> BLOCKS["MiniMindBlock × N<br/>Transformer 层堆叠"]

    BLOCKS --> ATTN["Attention<br/>多头注意力 + RoPE + GQA"]
    BLOCKS --> NORM["RMSNorm<br/>归一化"]
    BLOCKS --> FFN["FeedForward<br/>前馈网络 SiLU + Gate"]

    BLOCKS -. "use_moe=1" .-> MOE["MOEFeedForward<br/>混合专家网络"]

    MOE --> ROUTER["Router<br/>专家选择门控"]
    MOE --> EXPERTS["Expert × K<br/>多个FFN专家"]

    classDef top fill:#7B68EE,stroke:#4B3BA8,color:#fff
    classDef mid fill:#9B89F6,stroke:#7B68EE,color:#fff
    classDef leaf fill:#C4B5FD,stroke:#9B89F6,color:#2C2C2C
    classDef moe fill:#E74C3C,stroke:#A93226,color:#fff

    class LM top
    class CORE,HEAD,EMB,BLOCKS mid
    class ATTN,NORM,FFN leaf
    class MOE,ROUTER,EXPERTS moe
```

### 4.1 完整前向传播调用链

```
model(input_ids, labels=labels)          ← train_epoch 里的这一行
  │
  │  MiniMindForCausalLM.forward()
  │  文件: model_minimind.py:238-246
  │
  ├─ self.model(input_ids)               ← ① Transformer 主体
  │   │
  │   │  MiniMindModel.forward()
  │   │  文件: model_minimind.py:208-227
  │   │
  │   ├─ embed_tokens(input_ids)         ← ② 词嵌入：token ID → 向量
  │   │
  │   ├─ freqs_cos, freqs_sin            ← ③ 预计算的 RoPE 位置编码
  │   │
  │   ├─ for layer in layers:            ← ④ 循环 N 层 MiniMindBlock
  │   │   │
  │   │   │  MiniMindBlock.forward()
  │   │   │  文件: model_minimind.py:185-193
  │   │   │
  │   │   ├─ residual = hidden_states
  │   │   ├─ RMSNorm(hidden_states)      ← ⑤ Pre-Norm 归一化
  │   │   ├─ Attention(x, pos_emb)       ← ⑥ 多头注意力（详见 4.2）
  │   │   ├─ hidden_states += residual   ← ⑦ 残差连接
  │   │   ├─ RMSNorm(hidden_states)      ← ⑤ Pre-Norm 归一化
  │   │   ├─ FeedForward(x) / MOEFeedForward(x)  ← ⑧ 前馈网络（详见 4.3）
  │   │   └─ hidden_states += residual   ← ⑦ 残差连接
  │   │
  │   ├─ RMSNorm(hidden_states)          ← ⑤ 最终归一化
  │   └─ return hidden_states, aux_loss
  │
  ├─ lm_head(hidden_states)              ← ⑨ 投影到词表大小 [vocab_size]
  │
  └─ CrossEntropyLoss(logits, labels)    ← ⑩ 计算 loss（详见 4.4）
     return {loss, aux_loss, logits}
```

---

### 4.2 ⑥ Attention — 多头注意力机制

> 文件：`model/model_minimind.py:90-133`

```python
class Attention(nn.Module):
    def forward(self, x, position_embeddings, ...):
        # ① 线性投影：生成 Q、K、V
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # shape: [batch, seq_len, num_heads, head_dim]

        # ② QK-Norm（稳定训练）
        xq, xk = self.q_norm(xq), self.k_norm(xk)

        # ③ 应用 RoPE 位置编码
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        # ④ GQA: 复制 K、V 以匹配 Q 的头数
        xk = repeat_kv(xk, n_rep)
        xv = repeat_kv(xv, n_rep)

        # ⑤ 计算注意力
        scores = (Q @ K^T) / sqrt(head_dim)      # 注意力分数
        scores += causal_mask                     # 因果掩码（看不到未来token）
        attn_weights = softmax(scores)            # 注意力权重
        output = attn_weights @ V                 # 加权求和

        # ⑥ 输出投影
        output = self.o_proj(output)
        return output
```

**核心公式：**

```
Attention(Q, K, V) = softmax(Q × K^T / √d_k + mask) × V
```

| 步骤 | 操作 | 说明 |
|---|---|---|
| Q/K/V 投影 | `q_proj`, `k_proj`, `v_proj` | 把输入映射到查询/键/值空间 |
| QK-Norm | `q_norm`, `k_norm` | 对 Q、K 做 RMSNorm，稳定训练 |
| RoPE 位置编码 | `apply_rotary_pos_emb` | 让模型感知 token 的位置信息 |
| GQA | `repeat_kv` | K、V 的头数少于 Q，通过复制匹配，节省显存 |
| 因果掩码 | `causal_mask` | 上三角矩阵，遮住未来 token（自回归必须） |
| Flash Attention | `scaled_dot_product_attention` | PyTorch 原生融合算子，更快更省显存 |

**RoPE（旋转位置编码）的作用：**

让模型知道每个 token 的位置。通过在 Q、K 上乘以位置相关的旋转矩阵，使得内积自然包含相对位置信息：

```
q_m = q × cos(mθ) + rotate_half(q) × sin(mθ)
k_n = k × cos(nθ) + rotate_half(k) × sin(nθ)

q_m · k_n 包含 cos((m-n)θ)，即相对位置 m-n 的信息
```

---

### 4.3 ⑧ FeedForward — 前馈网络

> 文件：`model/model_minimind.py:135-145`

```python
class FeedForward(nn.Module):
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

**结构（SwiGLU 变体，同 LLaMA）：**

```
         x
        / \
   gate_proj  up_proj
       |        |
     SiLU       |
       \       /
        × (逐元素)
          |
      down_proj
          |
        output
```

**公式：**

```
FFN(x) = down_proj(SiLU(gate_proj(x)) ⊙ up_proj(x))
```

- `gate_proj` 和 `up_proj`：把维度从 `hidden_size` 扩展到 `intermediate_size`（约 3~4 倍）
- `down_proj`：把维度缩回 `hidden_size`
- `SiLU` 激活函数：`SiLU(x) = x × sigmoid(x)`
- `⊙`：逐元素乘法（gate 机制）

**MoE 版本（MOEFeedForward）：**

当 `use_moe=True` 时，把单个 FFN 替换为多个"专家"FFN：

```python
class MOEFeedForward(nn.Module):
    def forward(self, x):
        scores = softmax(gate(x))              # Router: 计算每个专家的权重
        topk_weight, topk_idx = topk(scores, k=num_experts_per_tok)  # 选 Top-K 专家
        y = Σ(weight_i × expert_i(x))          # 加权组合各专家输出

        # 负载均衡损失（防止所有 token 都涌向同一个专家）
        aux_loss = (load × scores.mean(0)).sum() * num_experts * coef
        return y, aux_loss
```

```
              x
              |
           Router (gate)
          / | | \
        E0 E1 E2 E3     ← 4个专家FFN
         ↑
      Top-K 选择（如选1个）
              |
          加权输出
```

---

### 4.4 ⑤ RMSNorm — 归一化

> 文件：`model/model_minimind.py:49-59`

```python
class RMSNorm(torch.nn.Module):
    def forward(self, x):
        return self.weight * (x / sqrt(mean(x^2) + eps))
```

**公式：**

```
RMSNorm(x) = x / √(mean(x²) + ε) × γ
```

- 与 LayerNorm 的区别：不需要减均值，只除均方根，计算更快
- `γ` 是可学习的缩放参数（初始化为 1）
- `ε` 是防除零小量（1e-6）

---

### 4.5 ⑩ Loss 计算

> 文件：`model/model_minimind.py:243-245`

```python
if labels is not None:
    x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
    loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
```

**这里就是 input_ids 和 labels 错位的地方：**

```
logits:   [BOS] [今] [天] [天] [气] [真] [好] [EOS]   ← logits[..., :-1, :]
labels:   [今]  [天] [天] [气] [真] [好] [EOS] [PAD]   ← labels[..., 1:]

对比:
  logits[0] (BOS位置的输出) vs labels[0] (今) → 预测"今"对不对
  logits[1] (今位置的输出) vs labels[1] (天) → 预测"天"对不对
  ...
```

`ignore_index=-100` 使得 PAD 位置不参与 loss 计算。

**aux_loss 的汇总：**

在 `MiniMindModel.forward()` 中，所有 MoE 层的辅助损失求和：

```python
aux_loss = sum([layer.mlp.aux_loss for layer in layers if isinstance(layer.mlp, MOEFeedForward)])
```

最终训练脚本里：`total_loss = loss + aux_loss`

---

### 4.6 参数共享

```python
# model_minimind.py:236
self.model.embed_tokens.weight = self.lm_head.weight
```

Embedding 层和 LM Head 共享权重，即输入和输出使用同一个词向量矩阵。好处：
- 减少参数量（不需要两份 vocab_size × hidden_size 的矩阵）
- 理论上让输入表示和输出表示更一致

---

## 5. 数据层 — lm_dataset.py

各阶段对应不同的 Dataset 类，输出格式也不同：

```mermaid
graph TB
    TOK["Tokenizer<br/>文本 ↔ Token ID"]

    subgraph 数据集类
        PD["PretrainDataset<br/>预训练"]
        SFTD["SFTDataset<br/>监督微调"]
        DPOD["DPODataset<br/>偏好优化"]
        RLD["RLAIFDataset<br/>RL训练"]
        AGD["AgentRLDataset<br/>Agent RL"]
    end

    PD --> |"输出"| OUT1["(input_ids, labels)<br/>完整文本，每个token都计算loss"]
    SFTD --> |"输出"| OUT2["(input_ids, labels)<br/>对话格式，仅回答部分计算loss"]
    DPOD --> |"输出"| OUT3["(chosen_ids, rejected_ids)<br/>偏好对，好坏回答对比"]
    RLD --> |"输出"| OUT4["(prompt, response)<br/>用于生成rollout"]
    AGD --> |"输出"| OUT5["(messages, tools)<br/>含工具定义的多轮对话"]

    TOK --> PD & SFTD & DPOD & RLD & AGD

    classDef ds fill:#50C878,stroke:#2E8B57,color:#fff
    classDef out fill:#87CEEB,stroke:#4682B4,color:#2C2C2C
    classDef tok fill:#F5A623,stroke:#C77D00,color:#fff

    class PD,SFTD,DPOD,RLD,AGD ds
    class OUT1,OUT2,OUT3,OUT4,OUT5 out
    class TOK tok
```

---

## 6. RL引擎 — rollout_engine.py

RL 训练中用于生成模型回复的推理后端：

```mermaid
graph TB
    BASE["RolloutEngine<br/>抽象基类"]

    TORCH["TorchRolloutEngine<br/>PyTorch原生推理"]
    SGLANG["SGLangRolloutEngine<br/>SGLang服务化推理"]

    BASE --> TORCH
    BASE --> SGLANG

    TORCH --> |"用于"| PPO["train_ppo.py"]
    TORCH --> |"用于"| GRPO["train_grpo.py"]
    TORCH --> |"用于"| AGENT["train_agent.py"]

    SGLANG -. "可选替代" .-> PPO

    classDef base fill:#E74C3C,stroke:#A93226,color:#fff
    classDef impl fill:#F5A623,stroke:#C77D00,color:#fff
    classDef consumer fill:#4A90D9,stroke:#2C5F8A,color:#fff

    class BASE base
    class TORCH,SGLANG impl
    class PPO,GRPO,AGENT consumer
```

---

## 预训练主线调用链

### 调用总览

```
train_pretrain.py
  → init_distributed_mode()     # 初始化分布式
  → setup_seed()                # 设置随机种子
  → init_model()                # 创建 MiniMindForCausalLM + Tokenizer
      → MiniMindConfig()
      → MiniMindForCausalLM()
      → load_state_dict()       # 可选，加载已有权重
  → PretrainDataset()           # 加载预训练数据
  → AdamW()                     # 优化器
  → train_epoch()               # 训练循环
      → get_lr()                # 每步计算学习率
      → model(input_ids, labels) # 前向传播
      → loss.backward()         # 反向传播
      → optimizer.step()        # 更新参数
      → lm_checkpoint()         # 定期保存
```

---

### 1. init_distributed_mode()

> 文件：`trainer/trainer_utils.py:44-51`

```python
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0                                    # 非DDP模式，返回0表示单卡

    dist.init_process_group(backend="nccl")         # 初始化NCCL通信后端（GPU间梯度同步）
    local_rank = int(os.environ["LOCAL_RANK"])      # 获取当前进程绑定的GPU编号
    torch.cuda.set_device(local_rank)               # 将当前进程绑定到对应GPU
    return local_rank
```

**逻辑：**
- 检查环境变量 `RANK` 是否存在（由 `torchrun` 自动设置）
- 不存在 → 单卡模式，直接返回 0
- 存在 → 多卡模式：初始化 NCCL 进程组 → 读取 `LOCAL_RANK` → 绑定 GPU → 返回 GPU 编号
- 后续代码根据返回值决定是否使用 `DistributedDataParallel` 和 `DistributedSampler`

**启动方式对比：**
```bash
# 单卡（RANK=-1，不初始化分布式）
python train_pretrain.py

# 8卡（torchrun自动设置 RANK=0~7, LOCAL_RANK=0~7, WORLD_SIZE=8）
torchrun --nproc_per_node=8 train_pretrain.py

# 只用指定卡（如 0、2、3 号卡）
CUDA_VISIBLE_DEVICES=0,2,3 torchrun --nproc_per_node=3 train_pretrain.py
```

torchrun 的作用等同于手动开多个终端分别设置环境变量：
```bash
# 终端0
RANK=0 LOCAL_RANK=0 WORLD_SIZE=2 python train_pretrain.py

# 终端1
RANK=1 LOCAL_RANK=1 WORLD_SIZE=2 python train_pretrain.py
```
torchrun 只是把这个过程自动化了，外加进程监控和容错（某进程挂掉自动杀掉其他进程，避免死锁）。

#### 1.1 数据不冲突 — DistributedSampler

```python
train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
```

8 卡训练时，每张卡自动分到互不重叠的数据子集：

```
假设 10000 条数据, 8 张卡:

卡0: 样本    0 ~ 1249
卡1: 样本 1250 ~ 2499
卡2: 样本 2500 ~ 3749
...
卡7: 样本 8750 ~ 9999
```

每个 epoch 开始前调用 `train_sampler.set_epoch(epoch)`，改变打乱顺序但仍然互不重叠。

等效 batch_size：
```
单卡: batch_size = 32，总 step = ceil(10000/32) = 313
8卡:  每卡各取 32，每卡数据量 = 10000/8 = 1250，每卡 step = ceil(1250/32) ≈ 40
      等效 batch_size = 32 × 8 = 256
```

#### 1.2 多卡权重同步机制

**每张卡都有完整的模型副本**，不是分卡训不同权重。同步的是梯度，不是权重。

每一步的完整流程：

```
       前 向 传 播              反 向 传 播               更 新 权 重
       (各卡独立)              (梯度同步，必须等)          (各卡独立，但梯度相同)

卡0: ████████ ─┐         ┌─ ████████████ ─┐        ┌─ ████████
卡1: ██████████ ─┤       ├─ ████████ ─────┤        ├─ ████████
卡2: ██████ ─────┤       ├─ █████████████─┤        ├─ ████████
卡3: ████████ ───┘       └─ ██████████ ───┘        └─ ████████
                   等齐           等齐
               ↑ 快的要等      ↑ AllReduce取平均    ↑ 各自用相同的梯度更新
```

具体过程：

```
初始状态: 8张卡的模型权重完全相同（复制一份）

step 1:
  卡0: 用自己的32条数据前向 → 反向 → 得到梯度 G₀
  卡1: 用自己的32条数据前向 → 反向 → 得到梯度 G₁
  ...
  卡7: 用自己的32条数据前向 → 反向 → 得到梯度 G₇
                    ↓
        AllReduce (NCCL 自动做): 把 8 张卡的梯度取平均
        G_avg = (G₀ + G₁ + ... + G₇) / 8
                    ↓
  每张卡用 G_avg 更新各自的权重
  → 8张卡更新后的权重仍然完全相同
                    ↓
step 2: 重复上述过程...
```

关键点：
- 每张卡：**完整的模型** + **不同的数据** + **相同的梯度**
- 梯度同步是 `loss.backward()` 期间 DDP 自动插入的 AllReduce，代码里看不到
- 每步结束后所有卡的权重完全一致，不存在合并的过程
- 效果等同于用 `batch_size × 卡数` 的 batch 在单卡上训练，但速度快很多
- 快的卡在反向传播阶段会等慢的卡，不会出现某张卡提前进入下一个 step 或 epoch 的情况

---

### 2. setup_seed()

> 文件：`trainer/trainer_utils.py:54-61`

```python
def setup_seed(seed: int):
    random.seed(seed)                           # Python 内置随机（数据打乱等）
    np.random.seed(seed)                        # NumPy 随机
    torch.manual_seed(seed)                     # PyTorch CPU 随机（权重初始化、Dropout）
    torch.cuda.manual_seed(seed)                # 当前 GPU 随机
    torch.cuda.manual_seed_all(seed)            # 所有 GPU 随机
    torch.backends.cudnn.deterministic = True   # 强制 cuDNN 使用确定性算法
    torch.backends.cudnn.benchmark = False      # 关闭 cuDNN 自动调优
```

**逻辑：**
- 固定所有随机源，确保实验可复现
- 调用方式：`setup_seed(42 + rank)` 多卡时每张卡种子不同，保证数据增强多样性
- 每个 epoch 开头调用：`setup_seed(42 + epoch)` 保证数据打乱顺序不同但可复现

---

### 3. init_model()

> 文件：`trainer/trainer_utils.py:119-131`

```python
def init_model(lm_config, from_weight='pretrain', tokenizer_path='../model', save_dir='../out', device='cuda'):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)     # ① 加载分词器
    model = MiniMindForCausalLM(lm_config)                        # ② 创建模型（随机初始化）

    if from_weight != 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=device)
        model.load_state_dict(weights, strict=False)              # ③ 加载已有权重（可选）

    get_model_params(model, lm_config)                            # ④ 打印参数量
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer
```

**逻辑：**
1. 加载 tokenizer（从 `model/` 目录读取 `tokenizer.json`）
2. 根据 `lm_config` 随机初始化模型
3. 如果 `from_weight` 不是 `none`，加载已有权重文件（如 `out/pretrain_768.pth`）
4. 统计并打印模型总参数量和可训练参数量
5. 模型移到 GPU，返回 `(model, tokenizer)`

**权重文件命名规则：** `{save_dir}/{from_weight}_{hidden_size}[_moe].pth`
- 例：`out/pretrain_768.pth`（dense）、`out/pretrain_768_moe.pth`（MoE）

---

### 4. PretrainDataset

> 文件：`dataset/lm_dataset.py:37-55`

```python
class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json', data_files=data_path, split='train')  # 加载JSONL

    def __getitem__(self, index):
        sample = self.samples[index]
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False,
                                max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [bos_token_id] + tokens + [eos_token_id]    # 加首尾特殊token
        input_ids = tokens + [pad_token_id] * (max_length - len(tokens))  # 右侧补齐
        labels = input_ids.clone()
        labels[input_ids == pad_token_id] = -100              # pad位置不计算loss
        return input_ids, labels
```

**逻辑：**
1. 从 JSONL 文件加载所有样本（每行一个 `{"text": "..."}` 字段）
2. 对每条文本：tokenize → 截断到 `max_length - 2` → 前后加 BOS/EOS → 右侧补 PAD
3. labels 和 input_ids 一模一样，但 PAD 位置设为 `-100`（CrossEntropyLoss 自动忽略）

**为什么截断到 `max_length - 2`？**

前后各需要加一个特殊 token（BOS + EOS），所以文本本身最多只能占 `max_length - 2` 个位置。超出部分直接丢弃，不会拆成多条。

**为什么要丢弃而不是保留完整长度？**

因为模型输入长度固定（默认 340），所有样本必须对齐成相同长度才能组成 batch。`max_length` 越大，长文本保留越完整，但显存占用越高（与序列长度平方成正比）。可通过参数调整：
```bash
python train_pretrain.py --max_seq_len 1024
```

**示例（max_length=8）：**
```
原文: "你好世界"（4个token）
tokens:   [BOS, 你, 好, 世, 界, EOS, PAD, PAD]
input_ids:[ 1,  120, 85, 42, 78,  2,   0,   0]
labels:   [ 1,  120, 85, 42, 78,  2, -100,-100]
                                  ↑ pad位置loss=-100，不参与梯度计算

原文: "今天天气真好我想出去玩"（假设10个token，超过max_length-2=6）
截断后:   [BOS, 今, 天, 天, 气, 真, 好, EOS]  ← 超出部分直接丢弃
```

**为什么 input_ids 和 labels 看起来一模一样？**

预训练是自回归方式：用前面的 token 预测下一个 token。错位逻辑不在 Dataset 里，而在模型的 loss 计算内部：

```
input_ids: [BOS, 今,  天,  天,  气,  真,  好,  EOS]
               ↓    ↓    ↓    ↓    ↓    ↓    ↓
模型预测:    [今,  天,  天,  气,  真,  好,  EOS, ???]

labels:    [今,  天,  天,  气,  真,  好,  EOS, PAD]  ← 真实下一个token
             ↑                                              ↑
          用 BOS 预测 "今"                          用"好"预测 EOS
```

- `input_ids`：模型的输入（已知的前文）
- `labels`：模型应该预测的目标（每个位置的真实下一个 token）
- PAD 位置设为 `-100`：告诉 CrossEntropyLoss "这些位置不算 loss"

#### 4.1 实例化与使用

```python
# 实例化数据集
train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)

# 交给 DataLoader，自动处理 batching / shuffle / 多进程加载
loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=8, pin_memory=True)

# 训练循环中迭代
for step, (input_ids, labels) in enumerate(loader):
    # input_ids: [batch_size, max_length]
    # labels:    [batch_size, max_length]
```

**三个对象的职责分工：**

| 对象 | 职责 | 产出 |
|---|---|---|
| `DistributedSampler` | 决定取哪些样本（多卡时不重叠） | 索引列表 `[3, 17, 42, ...]` |
| `DataLoader` | 从 sampler 拿索引，去 dataset 取数据，组 batch | batch tensor（CPU 上） |
| `PretrainDataset` | 单条数据的 tokenize / 补齐 / labels 生成 | `(input_ids, labels)` |

三者通过组合协作，不存在继承关系。DataLoader 内部同时持有 sampler 和 dataset，从 sampler 拿索引，再用索引去 dataset 取数据。

**DataLoader 如何调用 `__getitem__`？**

Python 中 `a[b]` 会自动翻译为 `a.__getitem__(b)`，这是 Python 的魔术方法。DataLoader 拿到索引后，对每个索引执行 `train_ds[index]`，即调用 `PretrainDataset.__getitem__(index)`：

```python
DataLoader 拿到索引列表 [3, 17, 42]
  → train_ds[3]   → PretrainDataset.__getitem__(3)  → (input_ids, labels)
  → train_ds[17]  → PretrainDataset.__getitem__(17)  → (input_ids, labels)
  → train_ds[42]  → PretrainDataset.__getitem__(42)  → (input_ids, labels)
  → collate 成一个 batch tensor
```

**DataLoader 如何知道每张卡该取哪些数据？**

DataLoader 本身不知道多卡的存在，它只管"给什么索引取什么数据"。卡的信息在 DistributedSampler 内部通过 `dist.get_rank()` 自动获取，每张卡只产出属于自己的那份索引：

```python
# PyTorch 源码简化版
class DistributedSampler:
    def __init__(self, dataset):
        self.rank = dist.get_rank()              # 当前是哪张卡
        self.world_size = dist.get_world_size()  # 总共几张卡
        self.num_samples = len(dataset) // self.world_size

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        shuffle(indices)
        return iter(indices[self.rank : self.rank + self.num_samples])
```

所以每张卡的进程各自创建了自己的 sampler，因为 `dist.get_rank()` 返回值不同，拿到的索引自然不同。

**`__init__` 和 `__iter__` 的调用时机：**

- `__init__`：在 `DistributedSampler(train_ds)` 创建时调用，只执行一次
- `__iter__`：在 `for batch in loader` 开始迭代时触发，每个 epoch 执行一次

本项目里 DataLoader 每 epoch 重新创建，配合 `set_epoch(epoch)` 改变打乱顺序：

```python
for epoch in range(epochs):
    train_sampler.set_epoch(epoch)           # 换种子，改变打乱顺序
    batch_sampler = SkipBatchSampler(train_sampler, ...)
    loader = DataLoader(...)                 # 每 epoch 新建 loader
    for step, batch in enumerate(loader):    # 触发 sampler.__iter__()
        ...
```

**数据什么时候搬到 GPU？**

DataLoader 产出的 batch 还在 CPU 上，搬到 GPU 是在训练循环里手动做的：

```python
for step, (input_ids, labels) in enumerate(loader):  # 数据在 CPU
    input_ids = input_ids.to(args.device)             # 搬到当前进程绑定的 GPU
    labels = labels.to(args.device)
```

`args.device` 在初始化时根据 `LOCAL_RANK` 设置成了对应的 GPU，所以每张卡的数据各走各的。

#### 4.2 批次大小与批次数

```
每个批次的样本数 = args.batch_size（默认 32）
总批次数 = ceil(样本总数 / batch_size)

例: 10000 条数据, batch_size=32
    总批次数 = ceil(10000 / 32) = 313 个 batch
    最后一个 batch 可能不足 32 个样本
```

#### 4.3 Epoch 的含义

- 一个 epoch = 把整个数据集从头到尾过一遍
- `epochs=2` 意味着所有数据完整训练 2 遍
- 每个 epoch 的数据打乱顺序不同（`setup_seed(42 + epoch)` 换种子）

---

### 5. train_epoch() — 训练循环核心

> 文件：`trainer/train_pretrain.py:23-80`

#### 5.0 整体流程图

```mermaid
graph TD
    START["for step, (input_ids, labels) in loader"] --> TO_GPU["数据搬到 GPU<br/>input_ids.to(device)<br/>labels.to(device)"]
    TO_GPU --> LR["① 计算学习率<br/>get_lr(current_step, total_steps, lr)<br/>余弦退火调度"]
    LR --> FORWARD["② 前向传播（混合精度）<br/>model(input_ids, labels)<br/>→ loss = ce_loss + aux_loss<br/>→ loss /= accumulation_steps"]
    FORWARD --> BACKWARD["③ 反向传播<br/>scaler.scale(loss).backward()"]
    BACKWARD --> CHECK{"step % accum_steps<br/>== 0?"}
    CHECK -->|"否，累积梯度"| NEXT_STEP["继续下一个 step"]
    CHECK -->|"是，更新参数"| UNSCALE["scaler.unscale_(optimizer)<br/>还原梯度缩放"]
    UNSCALE --> CLIP["clip_grad_norm_(params, grad_clip)<br/>梯度裁剪，防止爆炸"]
    CLIP --> STEP["scaler.step(optimizer)<br/>更新模型参数"]
    STEP --> UPDATE["scaler.update()<br/>更新缩放因子"]
    UPDATE --> ZERO["optimizer.zero_grad()<br/>清空梯度"]
    ZERO --> LOG{"step % log_interval<br/>== 0?"}
    LOG -->|"是"| PRINT["⑤ 打印日志<br/>loss, lr, eta"]
    LOG -->|"否"| SAVE{"step % save_interval<br/>== 0?"}
    PRINT --> SAVE
    SAVE -->|"是"| CKPT["⑥ 保存模型<br/>lm_checkpoint()"]
    SAVE -->|"否"| NEXT_STEP
    CKPT --> NEXT_STEP

    classDef process fill:#4A90D9,stroke:#2C5F8A,color:#fff
    classDef decision fill:#F5A623,stroke:#C77D00,color:#fff
    classDef action fill:#50C878,stroke:#2E8B57,color:#fff

    class TO_GPU,LR,FORWARD,BACKWARD,UNSCALE,CLIP,STEP,UPDATE,ZERO,PRINT,CKPT process
    class CHECK,LOG,SAVE decision
    class START,NEXT_STEP action
```

#### 5.1 ① 计算学习率（余弦退火）

> 文件：`trainer/trainer_utils.py:40-41`

每个 step 开始时，根据当前训练进度计算学习率：

```python
lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
for param_group in optimizer.param_groups:
    param_group['lr'] = lr
```

**公式：**

```
            lr × (0.1 + 0.45 × (1 + cos(π × current_step / total_steps)))
```

**参数说明：**

| 参数 | 含义 | 示例值 |
|---|---|---|
| `lr` | 初始学习率（`args.learning_rate`） | 5e-4 |
| `current_step` | 当前是第几步（跨 epoch 累计） | `epoch * iters + step` |
| `total_steps` | 总训练步数 | `epochs * iters` |

**为什么是 `epoch * iters + step`？**

学习率是跨所有 epoch 连续计算的，不是每个 epoch 重新开始：
```
epoch 0: step 0, 1, 2, ..., 312      → current_step = 0 ~ 312
epoch 1: step 0, 1, 2, ..., 312      → current_step = 313 ~ 625
                                        ↑ 紧接上一个 epoch 继续计数
```

**学习率变化：**

```
训练进度    current_step/total_steps    cos值    学习率
─────────────────────────────────────────────────────────
0%          0.0                         +1.0     lr × 1.0    (满学习率)
25%         0.25                         0.0     lr × 0.55
50%         0.5                         -1.0     lr × 0.1    (降到最低)
75%         0.75                         0.0     lr × 0.55
100%        1.0                         -1.0     lr × 0.1    (保持最低)
```

曲线形状：
```
lr ┤ 1.0 ─────╮
   │ 0.55\     ╲
   │      \     ╲
   │ 0.1   ──────╲────────
   └─────────────────→ 训练进度
   0    25%  50%  75% 100%
```

**设置方式：** 计算完后直接写入 optimizer 的 param_groups，后续 `optimizer.step()` 自动使用该学习率。

**学习率在哪里使用？**

学习率在前向传播和反向传播阶段都不参与，只在 `optimizer.step()` 更新权重时使用：

```
① 计算学习率 → 存入 optimizer          ← get_lr()
② 前向传播 → 算 loss                   ← 跟学习率无关
③ 反向传播 → 算梯度                    ← 跟学习率无关
④ optimizer.step() → 更新权重           ← 学习率在这里生效
    θ_new = θ_old - lr × (修正后的梯度 + λ × θ_old)
```

学习率越大，每步权重调整幅度越大（学得快但不稳定）；学习率越小，调整幅度越小（学得慢但更精确）。余弦退火就是让训练初期学得快、后期逐渐放慢。

---

#### 5.2 ② 前向传播（混合精度）

```python
with autocast_ctx:
    res = model(input_ids, labels=labels)
    loss = res.loss + res.aux_loss
    loss = loss / args.accumulation_steps
```

**涉及公式：**

**语言模型 Loss（交叉熵）：**

```
ce_loss = -Σ log P(y_t | y_<t, θ)
```

对于每个位置 t，用前面的 token 预测下一个 token，计算预测概率的负对数似然。模型内部自动完成 input_ids 和 labels 的错位对齐。

**MoE 辅助 Loss（仅在 use_moe=True 时）：**

```
aux_loss = load_balancing_loss
```

MoE 架构需要额外的负载均衡损失，防止所有 token 都涌向同一个专家。dense 模型下 `aux_loss = 0`。

**总 Loss：**

```
loss = ce_loss + aux_loss
loss = loss / accumulation_steps    ← 梯度累积时除以步数，保证平均梯度一致
```

---

#### 5.3 ③ 反向传播

```python
scaler.scale(loss).backward()
```

**作用：** 计算 loss 对所有模型参数的梯度（∂loss/∂θ）。

**`scaler.scale()` 的作用：**

混合精度训练时，梯度用 float16 计算，数值范围小，容易出现梯度下溢（变成 0）。scaler 给 loss 乘一个大的缩放因子，让梯度也跟着放大，避免下溢。后面更新参数时再缩回来。

---

#### 5.4 ④ 参数更新（每 accumulation_steps 步执行一次）

```python
if step % args.accumulation_steps == 0:
    scaler.unscale_(optimizer)                                    # a. 还原梯度
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip) # b. 梯度裁剪
    scaler.step(optimizer)                                        # c. 更新参数
    scaler.update()                                               # d. 更新缩放因子
    optimizer.zero_grad(set_to_none=True)                         # e. 清空梯度
```

**a. scaler.unscale_(optimizer)**

把之前放大的梯度缩回来：`grad = grad / scale_factor`

**b. clip_grad_norm_（梯度裁剪）**

```
如果 ||grad|| > grad_clip:
    grad = grad × (grad_clip / ||grad||)
```

防止梯度爆炸。`grad_clip` 默认 1.0，即梯度范数超过 1 时按比例缩小。

**c. scaler.step(optimizer)**

AdamW 优化器更新参数，核心公式：

```
m_t = β₁ × m_{t-1} + (1 - β₁) × g_t          ← 一阶动量（梯度的指数移动平均）
v_t = β₂ × v_{t-1} + (1 - β₂) × g_t²         ← 二阶动量（梯度平方的指数移动平均）
m̂_t = m_t / (1 - β₁^t)                         ← 偏差修正
v̂_t = v_t / (1 - β₂^t)                         ← 偏差修正
θ_t = θ_{t-1} - lr × m̂_t / (√v̂_t + ε)        ← 参数更新

加上权重衰减（AdamW 特有）：
θ_t = θ_{t-1} - lr × (m̂_t / (√v̂_t + ε) + λ × θ_{t-1})
```

| 符号 | 含义 | 默认值 |
|---|---|---|
| `lr` | 学习率（由 get_lr 动态计算） | 5e-4 |
| `β₁` | 一阶动量衰减率 | 0.9 |
| `β₂` | 二阶动量衰减率 | 0.999 |
| `ε` | 防除零小量 | 1e-8 |
| `λ` | 权重衰减系数 | 0.01 |
| `g_t` | 当前梯度 | 由 backward() 计算 |

**d. scaler.update()**

根据本轮梯度是否出现 inf/nan 来调整缩放因子：
- 梯度正常 → 增大 scale_factor（允许更大的缩放）
- 梯度异常 → 减小 scale_factor（缩小范围避免溢出）

**e. optimizer.zero_grad()**

清空所有参数的梯度，为下个 step 的梯度累积做准备。`set_to_none=True` 比 `set_to_zero=True` 更省显存。

---

#### 5.5 ⑤ 定期打印日志

```python
if step % args.log_interval == 0:
    Logger(f'Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), loss: {loss:.4f}, ...')
```

每 `log_interval`（默认 100）步打印一次，包含：
- `loss`：总损失（ce_loss + aux_loss × accum_steps）
- `logits_loss`：纯交叉熵损失
- `aux_loss`：MoE 辅助损失
- `lr`：当前学习率
- `epoch_time`：预估剩余时间

---

#### 5.6 ⑥ 定期保存模型

```python
if (step % args.save_interval == 0) and is_main_process():
    torch.save(state_dict, ckp_path)
    lm_checkpoint(...)
```

每 `save_interval`（默认 1000）步保存一次，只在主进程保存（多卡时避免写冲突）。详见第 7 节 lm_checkpoint()。

---

#### 5.7 梯度累积机制

当 GPU 显存不够大，无法使用大 batch_size 时，通过梯度累积模拟大 batch：

```
accumulation_steps = 4, 实际 batch_size = 8
等效 batch_size = 8 × 4 = 32

step 1: forward → loss/4 → backward (累积梯度，不更新)
step 2: forward → loss/4 → backward (累积梯度，不更新)
step 3: forward → loss/4 → backward (累积梯度，不更新)
step 4: forward → loss/4 → backward → unscale → clip → step → zero_grad
        ↑ 4个step的梯度累加后一次性更新，等效于 batch_size=32 的单步更新
```

loss 提前除以 `accumulation_steps`，保证累积后的平均梯度和不除时一致。

---

### 6. lm_checkpoint() — 断点保存/恢复

> 文件：`trainer/trainer_utils.py:63-116`

**两种模式：**

**保存模式（传入 model）：**
```python
def lm_checkpoint(lm_config, model=None, optimizer=None, epoch=0, step=0, ...):
    # ① 保存模型权重（原子写入，防中断损坏）
    state_dict = {k: v.half().cpu() for k, v in raw_model.state_dict().items()}
    torch.save(state_dict, ckp_path)                      # out/pretrain_768.pth

    # ② 保存完整训练状态（用于断点续训）
    resume_data = {
        'model': state_dict,                              # 模型权重
        'optimizer': optimizer.state_dict(),               # 优化器动量等状态
        'epoch': epoch,                                    # 当前 epoch
        'step': step,                                      # 当前 step
        'world_size': dist.get_world_size(),               # GPU数量
        'scaler': scaler.state_dict(),                     # 梯度缩放器状态
        'wandb_id': wandb_id,                              # wandb会话ID
    }
    torch.save(resume_data, resume_path)                   # checkpoints/pretrain_768_resume.pth
```

**加载模式（model=None）：**
```python
    # 读取断点文件，恢复训练状态
    ckp_data = torch.load(resume_path, map_location='cpu')
    return ckp_data   # 包含 model, optimizer, epoch, step, scaler, wandb_id 等
```

**保存文件说明：**
| 文件 | 内容 | 用途 |
|---|---|---|
| `out/pretrain_768.pth` | 模型权重（FP16） | 推理 / 作为下一阶段训练的基础权重 |
| `checkpoints/pretrain_768_resume.pth` | 完整训练状态 | 断点续训（恢复 epoch、step、optimizer 状态） |

---

### 7. SkipBatchSampler — 断点续训跳批

> 文件：`trainer/trainer_utils.py:134-157`

```python
class SkipBatchSampler(Sampler):
    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:    # 还没跳够，丢弃这个batch
                    skipped += 1
                    batch = []
                    continue
                yield batch                        # 跳够了，正常产出batch
                batch = []
```

**逻辑：**
- 断点续训时，前 `skip_batches` 个 batch 直接丢弃
- 例：上次训到 step 500，恢复后跳过前 500 个 batch，从 step 501 继续
- 避免重复训练已经训过的数据

---

### 8. 入口主流程（__main__）

> 文件：`trainer/train_pretrain.py:82-170`

完整的 9 步执行流程：

```
步骤1: 解析命令行参数（argparse）
    ↓
步骤2: init_distributed_mode() → 多卡探测与绑定
        setup_seed(42 + rank) → 固定随机种子
    ↓
步骤3: MiniMindConfig(hidden_size, num_hidden_layers, use_moe)
        lm_checkpoint(load模式) → 检查断点文件（如果 --from_resume 1）
    ↓
步骤4: 设置混合精度 autocast_ctx（bfloat16 或 float16）
    ↓
步骤5: 初始化 wandb（可选，需 --use_wandb）
    ↓
步骤6: init_model() → 创建模型 + tokenizer
        PretrainDataset() → 加载数据
        AdamW() → 创建优化器
        GradScaler() → FP16 梯度缩放器（bfloat16 不启用）
    ↓
步骤7: 从断点恢复 model/optimizer/scaler 状态（如果有 ckp_data）
    ↓
步骤8: torch.compile() + DistributedDataParallel 包装（可选）
    ↓
步骤9: for epoch in range(epochs):
            打乱数据 → SkipBatchSampler（跳过已训batch）
            train_epoch() → 训练一个epoch
```
