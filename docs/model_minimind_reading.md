# MiniMind 模型阅读笔记（`model_minimind.py`）

读法：**先建立一条整体逻辑**，再按调用顺序进入每一步；下面「二」中的每一节都回答三件事——**在整体里负责什么**、**输入输出是什么**、**和前后怎么接**。

默认心算示例：**H=768，8 Q 头 / 4 KV 头，head_dim=96，L=8，MoE 关闭时 FFN 为 SwiGLU**。

---

## 一、整体逻辑（先建立心智模型）

### 1.1 这条代码在解决什么问题

MiniMind 实现的是**因果语言建模（Causal LM）**：对每个位置 \(t\)，用 **\(0..t-1\) 的 token** 预测 **位置 \(t\)** 的 token 分布。训练时用交叉熵；若开启 MoE，再叠加**路由负载均衡**辅助项，避免所有 token 只走少数专家。

一句话：**嵌入 → 多层「自注意力 + 前馈」→ 归一化 → 词表线性层 →（训练）对齐后的 CE +（可选）MoE aux。**

### 1.2 模块层级（自顶向下一张图）

整张源码可以看成下面一棵树；**先记住这层关系**，再进子模块。

```mermaid
flowchart TB
  root["MiniMindForCausalLM<br/>对外：forward / generate"]
  root --> m["MiniMindModel<br/>Transformer 主体"]
  root --> lh["lm_head<br/>hidden → vocab logits"]
  root --> tie["embed_tokens.weight 与 lm_head.weight 绑定"]
  m --> emb["embed_tokens + dropout"]
  m --> rope["buffer: freqs_cos / freqs_sin<br/>按序列切片供各层共用"]
  m --> stack["ModuleList: L × MiniMindBlock"]
  m --> fn["最终 RMSNorm"]
  m --> aux["各层 MoE aux_loss 求和"]
  stack --> blk["每个 MiniMindBlock：<br/>Attn 子层 + FFN 或 MOEFeedForward"]
```

**接口记忆**：

- **`MiniMindModel` 输出**：`hidden_states`、`presents`（KV cache 列表）、`aux_loss`（MoE 层累加）。
- **`MiniMindForCausalLM` 输出**：在 `hidden` 上接 `lm_head` 得 `logits`；若传 `labels`，再算 `loss`（CE）并带上 `aux_loss`。

### 1.3 端到端数据流（一条线）

```mermaid
flowchart LR
  ids["input_ids [B,S]"]
  lab["labels [B,S] 可选"]
  ids --> hid["hidden [B,S,H]"]
  hid --> log["logits [B,S,V]"]
  lab -.->|"shift 对齐"| loss["loss = CE + aux"]
  log --> loss
```

- **训练**：`logits[..., :-1]` 与 `labels[..., 1:]` 对齐；`ignore_index=-100` 不参与 CE。
- **推理**：主要用 `generate`：逐步扩长 `input_ids`，可配合 `past_key_values` 增量解码。

### 1.4 损失由哪两部分组成

| 部分 | 作用 | 梯度指向 |
|------|------|----------|
| **CE** | 下一 token 预测 | 嵌入、各层、lm_head 等主网络 |
| **aux_loss**（仅 MoE 且 coef>0） | 让路由分布与真实选中频率不要差太离谱 | **gate**（及仍参与主 CE 的共享部分） |

推理或 `router_aux_loss_coef=0` 时，aux 为**与 logits 同 device 的标量 0 张量**，便于 `loss + aux_loss` 与日志 `.item()`。

---

## 二、分步逻辑（由外到内，与 forward 顺序一致）

下面每一步都先一句话定位，再展开。

### 步 1：`MiniMindForCausalLM` — 包装「主体 + 词表头 + 损失」

- **在整体里**：把 `MiniMindModel` 的隐状态映射成词表 logits，并在有 `labels` 时算 CE。
- **要点**：`lm_head` 与 `embed_tokens` 共享权重（tie）；`logits_to_keep` 可只算序列尾部以省算力（推理场景）。

```mermaid
flowchart TB
  hs["hidden_states [B,S,H]"]
  hs --> lm["lm_head → logits [B,S,V]"]
  lm --> ce["labels 存在时：<br/>CE shift，ignore -100"]
```

---

### 步 2：`MiniMindModel` — 嵌入、位置编码表、逐层堆叠

- **在整体里**：把 token id 变成向量，再经 **L 个 Block**，最后 **RMSNorm**；同时汇总 **MoE aux_loss**。
- **RoPE 怎么用**：初始化时 `precompute_freqs_cis` 生成整表 `freqs_cos/sin`；forward 里按 **`[start_pos : start_pos+S]`** 切片，与当前段长度对齐，并与 **KV cache 长度**一致（增量解码）。

```mermaid
flowchart LR
  ids2["input_ids"]
  ids2 --> e2["Embedding"]
  e2 --> h2["hidden [B,S,H]"]
  cos2["cos/sin 切片 [S,D]"]
  h2 --> layers2["for layer in layers"]
  cos2 --> layers2
  layers2 --> n2["norm"]
```

---

### 步 3：`MiniMindBlock` — 一个「注意力子层 + FFN 子层」，各带残差

- **在整体里**：标准 **Pre-LN**：先 RMSNorm 再子层，输出与**子层输入前的残差**相加；FFN 侧再来一遍。
- **结构**：`input_layernorm → Attention → +残差 → post_attention_layernorm → FFN/MoE → +残差`。

```mermaid
flowchart TB
  x0["x"]
  x0 --> n1["LN"]
  n1 --> a["Attn"]
  a --> r1["+"]
  x0 --> r1
  r1 --> n2["LN"]
  n2 --> f["FFN 或 MoE"]
  f --> r2["+"]
  r1 --> r2
```

---

### 步 4：`Attention` — 「线性拆头 → RoPE → GQA 对齐 → 注意力 → 合并投影」

- **在整体里**：把 `[B,S,H]` 变成多头 Q/K/V，加上**相对位置（RoPE）**，再做**因果**注意力，最后 **`o_proj`** 回到 `H` 维。

**内部顺序（与代码一致）**：

1. **q_proj / k_proj / v_proj**：得到 Q 全头、K/V 仅 **n_kv** 头（GQA）。
2. **RMSNorm（per-head）** 在 q、k 上（代码里的 `q_norm`/`k_norm`）。
3. **apply_rotary_pos_emb**：只旋 Q、K；**V 不旋**。
4. **可选 past**：与历史 K/V 在序列维 **concat**（推理缓存）。
5. **repeat_kv**：K/V 扩到与 Q 相同头数。
6. **Flash 或手写**：得到 `[B,H,S,D]`，合并维后经 **`o_proj`**。

**RoPE 表（`precompute_freqs_cis`）在整体中的角色**：训练前算好 `[max_pos, head_dim]` 的 cos/sin；可选 **YaRN** 在「预计算长度 > 原始训练长度」时对频率做分段缩放，利于长上下文外推。

```mermaid
flowchart TB
  subgraph s4["Attention 内部数据路径"]
    p["Q,K,V 投影"]
    p --> rms["q/k RMSNorm"]
    rms --> rp["RoPE 到 q,k"]
    rp --> past["可选 concat past KV"]
    past --> gqa["repeat_kv"]
    gqa --> att["SDPA 或 softmax(QK^T)V + mask"]
    att --> op["o_proj"]
  end
```

**两种 mask 不要混**：**因果 mask** 在注意力里；**padding mask** 若传入 `attention_mask` 则作用在 attention logits。**`labels=-100`** 只影响 **CE**，不自动改注意力。

---

### 步 5：`FeedForward` vs `MOEFeedForward` — 子层如何把 H 维变过去再变回来

- **Dense（SwiGLU）**：`down( SiLU(gate(x)) * up(x) )`，见代码注释中的形状链。
- **MoE（若 `use_moe`）**：
  - **路由**：`gate` → softmax → **topk** → 每 token 选中专家及权重。
  - **计算**：按专家循环，只对选中行做对应 `FeedForward`，**index_add_** 写回。
  - **aux_loss**：`load`（选中频率）与 `scores.mean(0)`（路由平均概率）对齐，乘 `num_experts * coef`；标量张量反传 **gate**。

```mermaid
flowchart TB
  subgraph moe["MoE 与主干的衔接"]
    xf["token 展平 [B*S,H]"]
    xf --> g2["gate → softmax"]
    g2 --> tk["topk"]
    tk --> ex["仅激活专家前向 + 加权累加"]
    g2 --> ax["aux_loss 负载项"]
  end
```

---

### 步 6：`precompute_freqs_cis` / YaRN — 何时参与、和 forward 的关系

- **何时跑**：模型 `__init__` 时注册 buffer，**不在每一步 forward 里重算整张表**。
- **和 forward 的关系**：forward 只 **切片** `freqs_cos/sin`；**YaRN** 是否在表里生效，取决于预计算时的 `end` 与配置里的 `original_max_position_embeddings` 等（见源码注释中的条件与 ramp）。

---

## 三、附录：预训练常见形状速查

| 位置 | 典型形状（例：B=32, S=340） |
|------|------------------------------|
| `hidden_states` | `[32, 340, 768]` |
| RoPE 切片 `cos/sin` | `[340, 96]` |
| 注意力内部（合并头后） | `[32, 8, 340, 96]` → 再合并为 `[32, 340, 768]` |
| MoE `scores` / `x_flat` | `[10880, 4]` / `[10880, 768]` |

---

## 四、延伸阅读

- 训练：`trainer/train_pretrain.py` 中总损失 `CE + aux_loss`。
- 推理与权重路径：`eval_llm.py`（`--load_from` 与 `--save_dir` 分工）。

细节以 **`model/model_minimind.py` 内注释**为准；本文只提供**整体→分步**的阅读顺序。
