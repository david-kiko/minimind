#!/usr/bin/env bash
set -euo pipefail
cd /app
export PYTHONPATH="/app:${PYTHONPATH:-}"

# ---------------------------------------------------------------------------
# 以下为常用命令示例，进入容器后手动复制执行（不要在此取消注释自动跑）
# ---------------------------------------------------------------------------
#
# 【预训练】
# 权重保存目录由参数 --save_dir 指定；脚本默认是 ../out（相对「当前工作目录」）。
# 在容器里 WORKDIR=/app 时，../out 会落到容器根目录的 /out，而不是挂载的 /app/out，
# 因此务必显式传入：--save_dir /app/out（与 docker-compose 里 ./out:/app/out 对应，宿主机即项目下 out/）。
# 保存的文件名形如：{save_weight}_{hidden_size}.pth，默认 save_weight=pretrain、hidden_size=768
# → /app/out/pretrain_768.pth（MoE 时为 pretrain_768_moe.pth）。
# 训练断点续训（optimizer 等）写在代码里固定路径 ../checkpoints，对应容器内 /checkpoints（compose 已挂载 ./checkpoints）。
#
# 【多卡预训练】（推荐 - 使用 torchrun 启动 DDP）
# torchrun --nproc_per_node=8 trainer/train_pretrain.py \
#   --data_path /app/dataset/pretrain_t2t.jsonl \
#   --save_dir /app/out
#
# 【单卡预训练】（仅用于调试）
# python trainer/train_pretrain.py \
#   --data_path /app/dataset/pretrain_t2t_mini.jsonl \
#   --save_dir /app/out
#
# 【监督微调 SFT】
# 【多卡 SFT】（推荐）
# torchrun --nproc_per_node=8 trainer/train_full_sft.py \
#   --data_path /app/dataset/sft_t2t.jsonl \
#   --save_dir /app/out
#
# 【单卡 SFT】（仅用于调试）
# python trainer/train_full_sft.py \
#   --data_path /app/dataset/sft_t2t_mini.jsonl \
#   --save_dir /app/out
#
# 【推理 / 对话】
# 权重目录由 --save_dir 指定；--weight 为保存时的权重前缀（如 pretrain/full_sft 等）
# 【预训练模型推理】（续文模式，无对话格式）
# python eval_llm.py --load_from model --save_dir /app/out --weight pretrain --hidden_size 768
#
# 【SFT/RLHF 模型推理】（多轮对话模式，支持 --historys 参数）
# python eval_llm.py --load_from model --save_dir /app/out --weight full_sft --hidden_size 768 --historys 4
#
# 【GPU 监控】
# hy-smi                    # 单次查看
# hy-smi -ddmon 1 -cdmon 100  # 持续监控(每1秒刷新)
# watch -n 1 hy-smi         # watch 方式监控
#
# ---------------------------------------------------------------------------

exec tail -f /dev/null
