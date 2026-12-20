# v4.3.2 迁移与运行

将压缩包解到新目录。包内含 RoboProbe 运行所需的本地模块、未改动的六个 Force 源文件、校准参数、材质模板及离线回放夹具。外部依赖包括 Linux、NVIDIA 驱动、CUDA、OSMesa、LIBERO 数据、RPent 代码沙箱、RLinf、RUAInfer、三个 Python 环境及四份模型权重。包内不含服务密钥、历史控制面状态或训练检查点。安装版本见 `environment/`。官方源码的版本记录见 `environment/commits.json`。

## 仅离线检查

在解压目录中执行。先加载目标机的 Lento 环境，确保 `LENTO_ROOT`、`LIBERO_CONFIG_PATH`、Python 环境和本地渲染库路径已指向目标机。每次回归新建 `tests/run_<单调时钟>/`，保留根目录的锁版报告。

```bash
source /path/to/lento/env.sh
export QLORA_PYTHON=/path/to/qlora/bin/python
"$LENTO_ROBOT_PYTHON" -B launch.py verify
bash offline.sh tests/gates.py
"$LENTO_ROBOT_PYTHON" -B launch.py plan --group D-LoRA --stream-id check1 --task black_bowl
```

## 仅供目标机后续部署

以下命令涉及目标机服务和评测。本次打包未执行这些启动命令。单机按四对 GPU 划分，四个 shell 分别设置 `V432_LANE=0,1,2,3` 中的一个值。每个进程组独立初始化一次，保持相同的部署环境变量。默认采用本机回环地址，所有进程需要共享该组的绝对路径及文件锁。

```bash
export V432_LANE=0
export V432_ROOT="/scratch/lento432/pair-$V432_LANE"
export V432_MODELS=/path/to/models
export V432_CONTROL="$V432_ROOT/control"
export V432_STREAMS="$V432_ROOT/streams"
"$LENTO_ROBOT_PYTHON" -B launch.py prepare
"$LENTO_SERVING_PYTHON" -B launch.py serve
# 在服务就绪后按需启动常驻进程。两个 D 组使用 CPU 预检，只有 D-LoRA 使用 Worker。
"$QLORA_PYTHON" -B launch.py cpu >"$V432_ROOT/cpu.log" 2>&1 &
"$QLORA_PYTHON" -B launch.py worker >"$V432_ROOT/worker.log" 2>&1 &
```

- 端口覆盖变量为 `V432_GATEWAY_PORT`、`V432_PLANNER_PORT`、`V432_MOLMO_PORT`、`V432_FASTSEG_PORT`、`V432_WORKER_PORT` 和 `V432_CPU_PORT`。默认依次为 18080、17600、17601、17602、18770、18772，加上组号乘以 100。各组使用独立的 `V432_MEDIA` 共享内存目录和服务状态。
- 可覆盖 `V432_PLANNER_GPU`、`V432_VISION_GPU`、`V432_WORKER_GPU`。默认 Planner 用偶数卡，视觉和 Worker 共用相邻奇数卡。采用宿主机 CUDA 与 NVML 一致的 GPU 编号。保留 Worker 分配前 36 GiB 检查及 74.5 GiB 停止保护。默认沿用原部署的 0.88、0.40、0.08 显存比例。H200 的容量不同，需按实测预留 Worker 空间，可在 prepare 前设 `V432_PLANNER_UTIL`、`V432_MOLMO_UTIL` 和 `V432_FASTSEG_UTIL`。未在目标卡实测这些比例。
- 权重默认文件名依次为 `Lento-1.0`、`Molmo2-8B`、`FastSAM-x.pt`、`SigLIP2`。单独覆盖使用 `V432_LENTO_MODEL`、`V432_MOLMO_MODEL`、`V432_FASTSAM_MODEL`、`V432_SIGLIP_MODEL`。模型对外名称固定为 RLinf/Lento-1.0。
- `prepare` 只接受新 control 目录。注册的输出目录必须在该 control 的父目录内，并与控制、服务、CPU、Worker 目录隔离。每组只运行一个常驻控制面。评测前核实四个服务、所需 CPU 预检和 Worker 已就绪。不要用旧实验目录作运行根。
- `run` 每次创建新流。每个流顺序运行、独立冷启动，拒绝复用已有同名输出。使用 `--stream-id` 或 `V432_STREAM_ID`。仅 D-LoRA 注册 Worker、申请推理租约并提交 adapter。每轮保存 Planner 路由与响应 ID，拒绝错路由及重复 ID。单条环境结果见 epN/report.json，控制字段单独写入 termination.json。进程非零退出需检查 accountN.json，不自动重跑。
- 预设为 `black_bowl`（40–43）、`high_wine`（0–1、+15 mm）及 `milk`（0–1）。可用 `--init`、`--seed`、`--episodes` 覆盖起点和数量，逐条递增。原生任务可用 `--task native --native libero_object 7 milk_1 basket_1`，目标和承接物需与环境一致，仅供场景和事后评分。每回合最多 25 轮，关闭额外录像。
- A 不启用 Force，提供原生和控制步级评分。B、B+ 和 D 组另有 500 Hz 离线接触评分。比较时不得用 A 的控制步级峰值替代 500 Hz 峰值。回合原生成功、接触确认和显式释放分别审计。
