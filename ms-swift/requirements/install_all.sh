# 本文复现环境安装。请用 python=3.11 + cuda12.*，先装好与本机驱动匹配的 torch。
#
# ⚠️ 训练脚本 (scripts/*/opd-rl, scripts/*/rl) 启动时仍会执行一组 pip install,
#    那是权威 pin；本文件是把同一组版本一次性装齐，两者应保持一致。
#
# ⚠️ 不要装上游 pypi 或 GitHub 上的 ms-swift —— 会覆盖本包的本地改动 (e-geo)。
#    本包的 ms-swift 用 `pip install -e .` 就地安装。
#
# 用法:
#   sh requirements/install_all.sh                # 装本包 + RL/OPD 训练所需的全部依赖
#   sh requirements/install_all.sh --megatron-extra  # 额外装 Megatron 侧编译型依赖

set -x

# ---- 1. 本包 (framework.txt: transformers 已 pin 到 5.9.0) ----
pip install --upgrade pip
pip install -e .
pip install -e ".[rlhf]"          # vllm==0.19.1, math_verify, latex2sympy2_extended, weave
pip install -e ".[megatron]"      # mcore-bridge==1.6.1, megatron-core==0.16.1

# ---- 2. Megatron 侧编译型依赖 (训练脚本不装, 需预先装好) ----
# 论文跑的是 flash-attn 2.8.x + TransformerEngine stable + DeepGEMM v2.1.1.post3。
# 这几个必须与本机 torch/cuda 版本匹配, 故不给固定版本, 由运行环境决定。
if [ "$1" = "--megatron-extra" ]; then
    pip install pybind11
    pip install git+https://github.com/NVIDIA/TransformerEngine.git@stable --no-build-isolation
    pip install git+https://github.com/deepseek-ai/DeepGEMM.git@v2.1.1.post3 --no-build-isolation
    pip install -U flash-linear-attention --no-build-isolation
    pip install -U git+https://github.com/Dao-AILab/causal-conv1d --no-build-isolation
    pip install git+https://github.com/Dao-AILab/fast-hadamard-transform --no-build-isolation
    pip install git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.3.0
    pip install "flash-attn==2.8.3" --no-build-isolation
    # apex 需从源码编译, 见 https://github.com/NVIDIA/apex
fi
