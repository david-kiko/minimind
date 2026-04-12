import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    # RoPE逆频率公式（向量化）: freqs_i = 1 / (rope_base^(2i/dim)), i=0..(dim/2-1)
    # 默认 dim=96 时，freqs 为一维长度48；后续与位置t做 outer 得到 [end,48]，再扩展为 cos/sin 的 [end,96]
    # 其中 [: (dim // 2)] 是切片，表示“取前 dim//2 个元素”（这里用于确保频率数量为半维）
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        # 整体思路：维度数量不变（仍是 dim）；通过重分配各频率维的“转速”来提升长上下文稳定性。
        # 不是让高频转得更快，而是对高频更强地“降速/压频”，减少长距离外推时的位置失真。
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        # 仅当“当前预计算长度 end”超过“原始训练长度 orig_max”时才启用 YaRN 缩放。
        # 例如配置为 orig_max=2048、end=32768，则这里会进入分支；若 end<=2048 则不缩放。
        if end / orig_max > 1.0:
            # low/high 的数学定义（先定义 inv_dim）:
            #   inv_dim(beta) = (dim * ln(orig_max / (beta * 2π))) / (2 * ln(rope_base))
            #   low  = max(floor(inv_dim(beta_fast)), 0)
            #   high = min(ceil(inv_dim(beta_slow)), dim//2 - 1)
            # inv_dim(beta) 把频率阈值(beta)映射到“第几个频率维索引”（范围约在 [0, dim//2-1]）。
            # low/high 定义了线性过渡区间：
            # - 索引 < low  : ramp≈0，频率基本不变
            # - low~high    : ramp 从 0 线性增至 1，频率平滑过渡
            # - 索引 > high : ramp≈1，频率约按 1/factor 缩小（高频压得更多）
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            # 对每个频率维 i 计算 γ(i)：在 [low, high] 区间线性从 0 -> 1，区间外分别钳到 0/1
            # 这就是 YaRN 里的 linear ramp（对应公式中的 γ）。
            # 防御性处理：把 γ(i) 强制裁剪到 [0,1]，并用 max(high-low, 0.001) 避免 high≈low 时分母过小。
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            # YaRN 核心缩放公式（逐维）:
            #   f'(i) = f(i) * ((1 - γ(i)) + γ(i) / s), 其中 s=factor
            # 代码对应:
            #   (1 - ramp)      -> (1 - γ(i))
            #   ramp / factor   -> γ(i)/s
            # 所以当 γ=0 时不缩放；γ=1 时变为 f(i)/factor；中间值做平滑插值。
            freqs = freqs * (1 - ramp + ramp / factor)
        # 例子（默认训练 max_seq_len=340，但 RoPE 表预计算到 32k）:
        # - 输入长度 1000（>340 但 <32k）时，会直接使用已预计算的 cos/sin 切片 [0:1000]。
        # - 是否缩放不取决于“本次输入是 1000 还是 340”，而取决于“预计算 end 是否超过 orig_max”。
        #   若 end=32768 且 orig_max=2048，则已经按 YaRN 规则生成整张 RoPE 表，1000 位置自然使用该表对应部分。
    # 位置索引向量 t，形状 [end]，取值 0..end-1；device 与 freqs 保持一致，避免跨设备计算错误。
    # 默认配置下 end=32768，因此 t 默认形状为 [32768]。
    t = torch.arange(end, device=freqs.device)
    # 外积（outer）：若 t=[m]、freqs=[n]，则输出 [m,n]，并满足 out[i,j] = t[i] * freqs[j]。
    # 这里得到每个“位置 i”与每个“频率维 j”的角度矩阵，形状 [end, dim//2]。
    # 默认 dim=96 => dim//2=48，因此默认形状为 [32768, 48]。
    freqs = torch.outer(t, freqs).float()
    # cos/sin 后再沿最后一维复制拼接（48->96），得到最终 RoPE 查表 [end, dim]。
    # 默认形状分别为 freqs_cos=[32768, 96], freqs_sin=[32768, 96]。
    # 先对角度矩阵逐元素取 cos/sin（[end, dim//2]），再在最后一维复制拼接到 [end, dim]，
    # 以对齐 q/k 的 head_dim；两段 cos/sin 相同：配合 apply_rotary_pos_emb 的「第 i 与第 i+D/2 维成对」Neox/LLaMA 布局。
    # attn_factor 为统一缩放系数（默认 1.0）。
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """RoPE（Neox/LLaMA 写法）：将 head_dim 两半视作若干 (x,y) 对，对每个对做同一 θ 的 2D 旋转。
    解析式: x' = x·cosθ - y·sinθ,  y' = x·sinθ + y·cosθ  （等价于 [[cos,-sin],[sin,cos]] @ [x,y]）
    记 q=[q_first, q_second]，则 rotate_half(q)=[-q_second, q_first]；且 cos/sin 在最后一维复制为两段（见 precompute_freqs_cis）。
    于是 q*cos + rotate_half(q)*sin 的前半 = q_first·cos - q_second·sin，后半 = q_second·cos + q_first·sin，与上式一致。
    配对方式（易混点）：本实现是「前半段与后半段按下标对齐」成对，即第 i 维与第 i+D/2 维是一对 (x,y)；
    不是相邻两维 (0,1),(2,3) 那种交错配对——后者在别的 RoPE 排布里也会出现，但与本仓库的 rotate_half+cat(cos,cos) 不一致。"""
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA：将较少的 KV 头在 head 维复制 n_rep 次，与 Q 头数对齐后再算注意力。
    复制顺序为每个 KV 头连续重复（如 4 KV、n_rep=2 → …,1,1,2,2,3,3,4,4…），非 1,2,1,2 交错。
    好处：KV 缓存与 k/v 投影参数按 n_kv 缩放，长上下文推理更省显存。"""
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        # num_key_value_heads：配置为 None 时与 num_attention_heads 相同（标准 MHA）；否则为 GQA 的 KV 头数。
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        # n_local_heads 与 config.num_attention_heads 同义（本模块内沿用 LLaMA 风格命名，非第二个可配参数）
        self.n_local_heads = config.num_attention_heads
        # n_local_kv_heads 与 self.num_key_value_heads 同义（同上，非第二个可配参数）
        self.n_local_kv_heads = self.num_key_value_heads
        # GQA：n_rep = n_heads / n_kv_heads；forward 里 repeat_kv 把 K/V 扩到与 Q 同头数
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        # 默认 hidden=768, n_heads=8, n_kv_heads=4, head_dim=96（8*96=768, 4*96=384）
        # Linear 权重形状为 (out_features, in_features)；前向 x 常见 [B,S,768] 时：
        # q_proj -> [B,S,768]；k/v_proj -> [B,S,384]；o_proj 输入 [B,S,768] -> 输出 [B,S,768]
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        # nn.Linear 只映射最后一维，前面维度不变；对 (b,s) 每个位置用同一套权重。
        # 默认 x 为 [B,S,768]：xq [B,S,768]；xk/xv [B,S,384]（8*96 / 4*96）。
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # n_local_heads 即 num_attention_heads；n_local_kv_heads 即 num_key_value_heads（见 __init__ 注释）
        # 默认 8 头 / 4 KV 头、head_dim=96：xq [B,S,8,96]；xk/xv [B,S,4,96]
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        # 仅当上层传入历史 KV（典型：generate + use_cache）时进入：在序列维 dim=1 拼接 past 与当前步，总长变 past_len+seq_len。
        # 预训练等常规训练 forward 一般 past_key_value=None，不会 cat，xk/xv 仍为本次输入的 [B,seq_len,4,96]（如 [32,340,4,96]）。
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        # use_cache：是否把本层当前 K/V 返回给调用方，供下一轮 forward 作为 past_key_values 增量解码（典型 generate=True）。
        # 训练常 False，不返回 past_kv，省显存；推理可 True，与上面 cat 配合形成 KV cache。
        past_kv = (xk, xv) if use_cache else None
        # transpose 后为 [B,H,S,D]；repeat_kv 后 K/V 头数与 Q 一致（默认 4→8），见 repeat_kv 注释
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            # xq: [B,H,S_q,D]，xk: [B,H,S_k,D]；transpose(-2,-1) 得 K^T 为 [B,H,D,S_k]。
            # @ 在最后两维做批量矩阵乘：(S_q×D)@(D×S_k)→(S_q×S_k)；B/H 广播。scores 形状 [B,H,S_q,S_k]，再 /√D 为 scaled dot-product logits。
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            # 因果掩码：在当前段对应的 key 列子块上，给上三角（不含对角，triu(1)）加上 -inf；
            # softmax 后这些位置权重≈0，即 query 不能 attend 到「更靠后」的 key（禁止看未来）。
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            # padding 掩码（与上面因果掩码不同）：由调用方传入 [B,S]，1=有效 token，0=pad；模型内不自动生成。
            # 此处 -1e9 作用在注意力 logits：softmax 后不对 pad key 分配权重；与 labels=-100 无关（-100 只在 CE loss 里忽略 pad 位置，不改注意力前向）。
            # 为 None 时不加本项；预训练可不传 mask，常靠因果+右填充减轻 pad 干扰，但二者机制不同，不可互相替代。
            if attention_mask is not None: scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            # softmax 得 attn_weights: [B,H,S_q,S_k]；与 xv:[B,H,S_k,D] 做 @ → output: [B,H,S_q,D]（attn_dropout 不改变形状）。
            # 默认预训练无 past 时常 S_q=S_k=seq_len（如 340），H=8，D=96 → [32,8,340,96]。
            output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv
        # [B,H,S,D] -> transpose -> [B,S,H,D] -> reshape 合并 H*D -> [B,S,H*D]；默认 [32,340,768]（8*96=768）。
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        # o_proj 即注意力输出投影 W^O：多头拼接后线性映射回 hidden（默认 768→768，因 num_heads*head_dim=hidden_size，同维为结构设计）。
        # resid_dropout：子层输出上的 dropout；残差相加在 MiniMindBlock 内完成，不在本 forward。
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        # SwiGLU：x 默认 [B,S,768]；gate_proj/up_proj 将最后一维升到 intermediate_size（默认约 2432，见 MiniMindConfig）。
        # gate: [B,S,768]→[B,S,2432]；act 后逐元乘 up: [B,S,768]→[B,S,2432] → 得 [B,S,2432]；down_proj → [B,S,768]。
        # act_fn 默认 silu：SiLU(x)=x·σ(x)=x/(1+e^{-x})，逐元素；与 up 相乘即为 SwiGLU。
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        # x: [B,S,hidden_size]；默认预训练约 [32,340,768]
        batch_size, seq_len, hidden_dim = x.shape
        # [B,S,H] → [B*S,H]；默认 [32,340,768] → [10880,768]，一行一个 token，供 gate/topk 按 token 路由。
        x_flat = x.view(-1, hidden_dim)
        # gate: Linear(H→num_experts)；x_flat [B*S,H] → logits [B*S,num_experts]；softmax(dim=-1) 得各专家权重，形状不变。
        # 默认 H=768、num_experts=4：[10880,768] → [10880,4]。
        # 路由由 gate 的可训练权重决定；scores 为每专家概率，下一行 topk 据此选专家及权重，训练时 gate 随主损失等更新。
        scores = F.softmax(self.gate(x_flat), dim=-1)
        # topk：每行保留 k=num_experts_per_tok 个专家；topk_weight/topk_idx 均为 [B*S,k]（默认 k=1 → [10880,1]）。
        # topk_weight 为选中位置上的 softmax 概率值；topk_idx 为专家编号。例：一行 scores=[0.1,0.5,0.2,0.2]、k=1 → weight=[0.5], idx=[1]。
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        # 将 top-k 子集权重按行再归一化使和为 1（默认 norm_topk_prob=True）。k=1 时每行仅一项，除完后恒为 1，与专家相乘不改变幅度，路由仍由 topk_idx 决定。
        if self.config.norm_topk_prob: topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        # MoE 输出累加缓冲区，与 x_flat 同形 [B*S,H]；默认 [10880,768]。初值 0，后面 index_add_ 按 token 叠专家加权结果。
        y = torch.zeros_like(x_flat)
        # 按专家下标顺序串行：本轮 expert 前向结束并 index_add_ 后再进下一专家；非多专家多线程同时跑。单 expert 内仍为 GPU 批量矩阵算子。
        for i, expert in enumerate(self.experts):
            # topk_idx 与 mask 形如 [B*S,k]；任一处选中专家 i 则 mask.any() 为 True，才执行该 expert。
            mask = (topk_idx == i)
            if mask.any():
                # 所有「至少有一个槽位选了专家 i」的 token 行号；对这些行批量前向，非只跑一个 token。
                # mask.any(dim=-1): [B*S]；nonzero.flatten → 1D 行下标，如 tensor([3,7,42,...])，对应 x_flat/y 的第 0 维。
                token_idx = mask.any(dim=-1).nonzero().flatten()
                # topk_weight:[B*S,k] 与 mask 同形；布尔索引得到 1D [N]（N=本专家被选中的格子数），再 view(-1,1)→[N,1]，与 expert 输出 [N,H] 逐行相乘。
                weight = topk_weight[mask].view(-1, 1)
                # 拆分前等价单行（对照）：y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
                # x_flat:[B*S,H]；token_idx 为长度 N 的 1D 下标 → x_flat[token_idx]:[N,H]；FeedForward 前后最后一维均为 H → expert_out:[N,H]。
                expert_out = expert(x_flat[token_idx])
                # expert_out:[N,H]，weight:[N,1]；* 为逐元素乘，[N,1] 广播到 [N,H]，即每行整行乘以该行标量权重。
                weighted = (expert_out * weight).to(y.dtype)
                # dim=0：按行将 weighted[j] 累加到 y[token_idx[j]]；y:[B*S,H] 比 weighted:[N,H] 大，只更新指定行。
                # k>1 时同一 token 会在多轮 expert 循环中被多次 index_add；norm_topk_prob=True 时参与混合的 k 个权重之和为 1。
                y.index_add_(0, token_idx, weighted)
            elif self.training:
                # 本 batch 无人选专家 i：数值上 0*param→0，不改变 y；意在让该 expert 的 FFN 参数仍出现在计算图中（如 DDP unused 等），与 gate 路由无关，也不压低该专家被选中概率。
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            # topk_idx:[B*S,k]；one_hot→[B*S,k,E]，float 后 mean(0) 沿 token 维平均 → load:[k,E]（每个 top-k 槽位上各专家被选中频率）。
            # 默认 k=1、E=4：load 形如 [1,4]；若 B*S=10880，则 load[0,j]≈ 全 batch 里专家 j 被该槽选中的比例。
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            # --- aux_loss 张量形状（默认 E=num_experts=4、k=num_experts_per_tok=1、B*S 例 10880）---
            # 1) scores.mean(0)：scores 为 [B*S,E]（例 [10880,4]）→ 对 token 维求均值 → [E]（例 [4]），即各专家路由 softmax 的全局平均概率 p_j。
            # 2) load * scores.mean(0)：load:[k,E]（例 [1,4]）与 [E] 广播相乘 → 仍为 [k,E]；.sum() 对全部 k·E 个元素求和 → 标量（把各槽、各专家的 f·p 全加在一起）。
            # 3) * num_experts：再乘 E（例 ×4），与常见 Switch/MoE 写法中「先 sum 再乘 E」的尺度一致。
            # 4) * router_aux_loss_coef：默认 5e-4，将辅助损失压到与主损失可比的小量级 → 最终 aux_loss 为标量。
            # 数值例（完全均摊）：p=[.25,.25,.25,.25]，load[0,:]=[.25,.25,.25,.25] → (load*p).sum()=4×0.25²=0.25 → aux_loss=0.25×4×5e-4=5e-4。
            # 赋值结果：单个标量；在 PyTorch 里即 0 维张量（shape 为 []），不是一维 (1,)——便于与主损失相加并反传到 gate。
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            # 推理或 router_aux_loss_coef=0：不算 MoE 辅助损失，数值上为 0，但仍用「标量张量」表示，与上一分支的 aux_loss 同为 shape []。
            # 不用 Python 的 0 / 0.0：trainer 里常写 res.aux_loss.item()，普通 float 无 .item()；且需与 scores 同 device、同 dtype，与主损失相加及混合精度时才一致。
            # scores.new_zeros(())：继承 scores 的 device/dtype，直接得到 0 维全 0 标量；等价于 new_zeros(1).squeeze()。
            self.aux_loss = scores.new_zeros(())
        return y.view(batch_size, seq_len, hidden_dim)

class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # 默认预训练配置下常见形状：
        # - hidden_states: [32, 340, 768]（最后一个 batch 可能第一维更小）
        # - position_embeddings: (cos, sin)，两者均为 [340, 96]
        # - past_key_value: None（训练常见）；推理缓存时约为 (k,v)，各 [32, past_len, 4, 96]
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        # self_attn 输出：
        # - hidden_states: [32, 340, 768]
        # - present_key_value: use_cache=True 时约为 (k,v)，各 [32, 340(+past_len), 4, 96]；否则为 None
        # 残差连接（注意力子层）：output = LN(x) 经 self_attn 后与旁路 x 相加（Pre-LN：先 norm 再子层，再 + 原输入）。
        hidden_states += residual
        # FFN 子层 + 残差：post_attention_layernorm → mlp(SwiGLU) → 与当前 hidden_states 相加（第二段旁路）。
        # post_attention_layernorm(hidden_states): [32, 340, 768]；self.mlp(...): [32, 340, 768]
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        # input_ids 一般为 [batch_size, seq_length]；预训练默认 train_pretrain：batch_size=32、max_seq_len=340 → 常见 torch.Size([32, 340])，末 batch 可能更小
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        # 默认预训练配置下，hidden_states 常见形状为 [32, 340, 768]（末 batch 可能导致第一维 < 32）
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # 默认预训练配置下，position_embeddings = (cos, sin)，两者常见形状均为 [340, 96]
        # 其中 head_dim=96 表示每个 head 96 维；RoPE 实际按两维一组旋转，所以等价于每个位置有 48 对独立 sin/cos
        # 例：hidden_states=[32,340,768] -> q/k reshape 后约为 [32,340,8,96]，与 position 的 [340,96] 在 (seq,dim) 上对齐
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        # 这里按层串行遍历（默认8层）；每一层内部再并行做多头注意力（默认8个Q头）与FFN/MoE计算
        for layer, past_key_value in zip(self.layers, past_key_values):
            # 调用一个完整的 Transformer Block：self-attn + FFN/MoE（含残差与归一化）
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            # present 是该层当前步新产生的 KV 缓存；仅在同一次推理/生成会话中用于后续 token 加速
            # 该缓存是临时运行态，不会作为训练得到的持久参数写入模型权重
            presents.append(present)
        # 这里是最终输出的 RMSNorm；与各层内的 input/post-attention RMSNorm 公式相同，但参数实例彼此独立
        hidden_states = self.norm(hidden_states)
        # MoE 路由辅助损失（负载均衡项）按层求和；训练时会与主 CE loss 相加，一起参与反向传播
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(()))
        return hidden_states, presents, aux_loss

class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig
    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.model.embed_tokens.weight = self.lm_head.weight
    
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        # 训练默认 logits_to_keep=0（保留全序列位置用于CE损失）；推理时可传入只保留末尾若干位置（如最后1个token）
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # 默认训练下（B=32,S=340,H=768,V=6400）：hidden_states[:, slice_indices, :] 约为 [32,340,768]，lm_head后 logits 约为 [32,340,6400]
        # lm_head 本质是词表读出线性层（默认可看作 nn.Linear(768, 6400)），把每个位置的hidden映射为词表分数logits
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            # 对所有有效token位置（y != -100）计算CE并按默认reduction='mean'聚合为标量loss
            # 该loss会在训练脚本中经 backward() 反传梯度，并由 AdamW 在（梯度累积后）step() 时更新权重
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1, :] / temperature
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]): logits[i, torch.unique(input_ids[i])] /= repetition_penalty
            if top_k > 0: 
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
                logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids