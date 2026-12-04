# Flow Matching 第一个实验
正式本地目录：G:\self-tools\flow-matching-lab
上游：[facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)
本次以标准高斯 → 八高斯混合的二维任务练习线性条件 Flow Matching，不下载数据集。官方源码与许可保留，新增代码集中在 learning_lab。上游 CC BY-NC 条款见 LICENSE。

## 你的网络冲突怎么解决
本地与助手修改代码 → 本地小规模验证 → 生成代码 ZIP → 切回校网 → Cursor Remote SSH 上传并解压 → 激活服务器现有 PyTorch 环境 → 运行脚本 → 下载结果。
服务器运行不依赖 GitHub，也不需要你在服务器改训练代码。配置、设备、总步数、结果目录都通过文件或参数选择。
不要复制 Windows 的 .venv 到 Linux。训练代码可复用，Python/PyTorch 二进制环境必须适配 Linux 与服务器驱动。
首次启动的依赖/驱动问题仍可能需要调整环境，不能保证从未检查的服务器绝对零配置。

## 本地启动（仓库根目录）
已有 torch、numpy、matplotlib 就无需安装上游库。
```powershell
cd G:\self-tools\flow-matching-lab
python -m learning_lab.run --config learning_lab/configs/smoke.json --run-dir runs/my-smoke
python -m unittest discover -s learning_lab/tests -v
```
smoke 只有 30 步，用来验证整条流程，不用来评价生成效果。
更完整的原理实验：
```powershell
python -m learning_lab.run --config learning_lab/configs/baseline.json --run-dir runs/my-baseline
```
本机若要用 CUDA，追加 --device cuda。二维小网络使用 GPU 未必比 CPU 快，4090 的更大价值在后续图像实验。

## 打包与通过 Cursor 传输
```powershell
python -m learning_lab.package
```
正式传输文件：release/flow-matching-lab.zip（只保留这个最新代码包与校验文件）。
把 ZIP 上传到你自己的服务器工作目录，在 Cursor 终端运行：
```bash
unzip flow-matching-lab.zip
cd flow-matching-lab
# 先激活已有的 torch 环境，例如 conda activate YOUR_ENV
python -m learning_lab.run --config learning_lab/configs/server.json --run-dir runs/check --preflight-only
bash learning_lab/scripts/server_run.sh learning_lab/configs/server.json runs/first-4090
```
这个流程没有 git clone、pip install 或数据下载步骤。前提是服务器已有兼容依赖。
没有依赖时先按 learning_lab/服务器运行.md 准备环境；这一步与训练代码修改分开。
配置默认用进程可见的第一张 GPU。共享机器请遵守服务器规定：
```bash
CUDA_VISIBLE_DEVICES=YOUR_ASSIGNED_GPU bash learning_lab/scripts/server_run.sh
```
同一个非空结果目录会拒绝覆盖。新实验换目录；中断恢复：
```bash
bash learning_lab/scripts/server_run.sh learning_lab/configs/server.json runs/first-4090 --resume runs/first-4090/checkpoint.pt
```
--steps 8000 表示训练到总计 8000 步，不是额外 8000 步。只恢复自己信任的 checkpoint。
不应在恢复时更改随机种子、batch、hidden、学习率或 CPU/CUDA 类型；改实验用新目录。

## 从哪里开始读代码
1. learning_lab/core.py：数据分布、linear_path、VectorField、integrate。
2. learning_lab/run.py：训练目标、固定独立评测、结果与 checkpoint。
3. learning_lab/练习路线.md：四个练习与验收。
4. 官方 examples/2d_flow_matching.ipynb：完成自己实现后再对照。

## 结果保存
每次运行的 runs/你选的名字/ 中包含：
- config.json、environment.json：实际参数、版本、设备和可用的 Git commit。
- checkpoint.pt：模型、优化器、随机数状态、训练步数与 loss 历史。
- loss.csv / loss.png：训练 batch loss 和固定独立验证 loss。
- metrics.json：初始噪声距离与各采样器的 sliced W2、NFE、诊断耗时。
- samples.png / trajectories.png：样本与生成路径。
sliced W2 是有限样本/投影的距离估计，越小越好，不是 FID。采样耗时包含轨迹保存和 CPU 传输，不能据此宣称生产推理加速。
相同 NFE 下，Euler 用 N 步、Heun 用 N/2 步。不要按相同步数比较计算预算。
loss 不必趋近零：不同条件样本在同一位置的目标速度可能不同。要同时看独立评测与终点分布。

## GitHub
上游 remote 名为 upstream；个人 fork 用 origin，学习改动放 codex/flow-matching-experiment 分支。
推送代码前检查 git status；.tools、缓存、ZIP、模型、结果均不提交。
Fork/Star 的实际完成状态见本次验证记录，不能仅凭配置了 remote 认定已完成。
