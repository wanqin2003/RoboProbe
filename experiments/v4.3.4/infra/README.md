# 八卡环境与复查工具

[版本摘要](versions.json)中各 Python 环境独立。复测沿用既有的 robot、serving、qlora 和 serving-compat。新增的 fastseg-v434 是独立验证的可选环境，未在复测中途切换。所有命令从部署机仓库根目录执行。

## 服务启动前

```bash
set -e
tools="$PWD/experiments/v4.3.4/infra"
python3 -B "$tools/host8_check.py" --repo "$PWD"
lane="$(python3 -B "$tools/host8_check.py" --start 34 --lane-only)"
export V432_LANE="$lane"
```

工具检查解释器、60 项文件大小、模型版本标记、资源余量和六个端口。单独使用 `--lane-only` 只探测端口。启动器需要沿用返回值及同一组 GPU 参数，显式指定的冲突端口会报错。检查结束会释放端口，服务启动时仍须再次检查。不要在已有流、服务或冻结队列上切换端口。现场运行使用 35 号端口组，34 号组因 21001 占用在登记第一条轨迹之前退出。

## FastSeg 独立环境

使用原 serving-compat 的 Python 3.12 与系统 CUDA 13 PyTorch。下列命令要求原环境存在，轮子目录需包含 [8 项追加依赖](fastseg-additions.lock) 的匹配文件。已部署的主机可直接跳过构建步骤。

```bash
set -e
base="$PWD/.host8/envs/serving-compat/bin/python"
dest="$PWD/.host8/envs/fastseg-v434"
test ! -e "$dest"
"$base" -m venv --system-site-packages --without-pip "$dest"
"$base" -B - "$dest" <<'PY'
import pathlib, site, sys
p = pathlib.Path(sys.argv[1]) / "lib/python3.12/site-packages"
s = next(x for x in site.getsitepackages() if x.startswith(sys.prefix))
(p / "fastseg_base.pth").write_text("import site; site.addsitedir("+repr(s)+")\n")
PY
"$dest/bin/python" -m pip install --no-user --no-index --no-deps --only-binary=:all: --require-hashes \
  --find-links "${WHEELS:?}" -r experiments/v4.3.4/infra/fastseg-additions.lock
```

兼容环境使用无界面的 OpenCV 和 CUDA 13 版 NIXL。通用 pip 元数据仍提示缺少桌面版 opencv-python 和 nixl-cu12。为避免同名 cv2 和不同 CUDA 主版本冲突，保留原组件。两个历史相机帧的 GPU 分割实测得到 26 和 21 个区域。服务的文件句柄软硬上限均为 64000，没有提升系统权限。

后续新部署可从新生成的 YAML 导出独立副本。脚本只替换 FastSeg 解释器，要求同目录且不会覆盖文件。将输出文件传给该次服务启动器。不要对已启动的实验执行切换。

```bash
cfg="${NEW_CONTROL:?}/lento.yaml"
python3 -B experiments/v4.3.4/infra/fastseg_profile.py --repo "$PWD" "$cfg" "$NEW_CONTROL/lento-fastseg.yaml"
```

## 离线核对

以下命令需要部署端完整归档。500 Hz 真值数据仅在任务结束后读取。公开包提供派生的逐项核对结果。脚本不会调用仿真器或推理服务。

```bash
set -e
tools="$PWD/experiments/v4.3.4/infra"
out="$(mktemp -d)"
export CUDA_VISIBLE_DEVICES=""
python3 -B "$tools/compare_macros.py" --old "${OLD:?}" --new "${NEW:?}" > "$out/macros.json"
python3 -B "$tools/delivery.py" "$OLD" "$NEW" > "$out/messages.json"
python3 -B "$tools/first_grasp.py" "$OLD" "$NEW" > "$out/first_grasp.json"
```

## 四档前馈复放

[前馈审计](ff_audit.py) 只读取历史归档。[CPU 复放](replay_ff.py) 使用记录中的 20 Hz 动作、原始初态与物理宏，重新计算 500 Hz 力控和接触。每次在新的无 GPU 进程中执行，进程内仅缩放力控桥的附加项，MuJoCo 重力、检测器及指令均保持不变。只重放至第一次启用补偿的下降宏结束。控制器提前终止时立即结束该宏。

使用部署端原始记录，令 EP 指向已结束的 B+ 回合，M 为首次启用前馈的物理宏序号。旧版初态 44 的 M 为 20。原版 1.0 必须先逐帧通过位置、关节、夹爪间距、持物、事件、接触力核对，否则停止。下列命令在项目已配置好的 robot 环境中执行。

```bash
set -e
tools="$PWD/experiments/v4.3.4/infra"
out="$(mktemp -d)"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
export PYTHONPATH="${VARIANT:?}/src:${PYTHONPATH:-}"
for k in 1 0.75 0.5 0; do
  python3 -B "$tools/replay_ff.py" "${EP:?}" "$out/$k" "$k" "${M:?}"
done
```

[现场批处理](replay_queue.py) 依赖八卡独立实验布局。将脚本与 replay_ff.py 同放在新批次的 diagnostics 目录，设置 OLD 为历史结果根目录。程序可在已完成回合上分批执行，复用核对过的同一输入。诊断结果不计作新的闭环分数。
