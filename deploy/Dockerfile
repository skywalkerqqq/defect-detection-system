# 工业缺陷检测视觉系统 — 产线容器
# 演示用 PyTorch 后端；产线 TensorRT 后端请改用 nvidia/cuda:12.4-devel 并安装 TensorRT。
FROM nvidia/cuda:12.4-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

COPY . .

# 默认运行时后端（产线改为 tensorrt，需另行构建 engine）
ENV DPD_RUNTIME_BACKEND=pytorch

EXPOSE 8000
# 看门狗：服务退出自动重启；标准片校验失败则锁定（不退出，符合 5.3 唯一停产情形）
CMD ["python3", "-m", "src.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
