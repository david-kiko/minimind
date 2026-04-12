# MiniMind：基于已含 PyTorch 的 DCU 基础镜像，安装项目依赖并复制代码。
# 构建：docker build -t minimind:latest .
# 运行示例：docker run --rm -it -v /path/to/dataset:/app/dataset minimind:latest

ARG BASE_IMAGE=harbor.sourcefind.cn:5443/dcu/admin/base/pytorch:2.5.1-ubuntu22.04-dtk25.04.4-1230-py3.10-20260115
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

# 基础镜像已含 PyTorch；requirements.txt 中 torch 为注释，避免重复安装。
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r /app/requirements.txt

COPY . /app

ENV PYTHONPATH=/app

RUN chmod +x /app/run.sh

# 若你在 run.sh 中启动 Web/API 并监听 6001，可保留；否则按需修改 EXPOSE。
EXPOSE 6001

CMD ["bash", "/app/run.sh"]
