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
# python trainer/train_pretrain.py \
#   --data_path /app/dataset/pretrain_t2t_mini.jsonl \
#   --save_dir /app/out
#
# 【监督微调 SFT】
# python trainer/train_full_sft.py \
#   --data_path /app/dataset/sft_t2t_mini.jsonl \
#   --save_dir /app/out
#
# 【推理 / 对话】（权重目录与 --weight 按你实际保存名修改；宿主机直接跑项目根目录时可用 --save_dir out）
# python eval_llm.py --load_from model --save_dir /app/out --weight full_sft --device cuda
#
# ---------------------------------------------------------------------------

exec tail -f /dev/null
