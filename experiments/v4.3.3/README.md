# RoboProbe v4.3.3 实验代码

这次消融基于 [v4.3.2 的冻结提交](https://github.com/wanqin2003/RoboProbe/tree/c3b046be585fb611db83253e2430adffff15a7ef)。这里归档实测源码差异与测试。仓库根目录继续保留 v4.3.2。实验结束后才将差异整理成 Git 提交，运行时身份以冻结基线、[变更补丁](budget.diff)和文件哈希为准。

- [src/budget.py](src/budget.py) 是唯一改动的控制器文件。当前宏必须在策略控制步实际裁剪，且最近 10 个控制步末端净下降至少 1 mm，才允许继续申请额外迭代。每次发放均检查剩余步数和进展。
- [tests/budget433.py](tests/budget433.py) 提供 15 项边界测试、两段 M14 记录回放和旧夹具适配。原版回归断言保持不变。
- [infra/matrix.py](infra/matrix.py) 给出 54 条独立任务流的定义。[register.py](infra/register.py) 负责场景注册，[telemetry.py](infra/telemetry.py) 只在物理步后写入评分记录。
- [infra/report.py](infra/report.py) 是生成主报告的离线程序，完整复算需要原始高频传感器记录、双相机快照与运行时审计文件。公开包提供评分结果和挑选出的原始记录。主机专用启动器、运行环境和控制面保留在部署端。

## 离线检查

在仓库根目录执行。先用 Git 导出独立的基线副本，避免改动当前工作区。完整门控需已按部署文档配置机器人 Python 环境。

```bash
set -e
variant="$PWD/experiments/v4.3.3"
python3 -B "$variant/infra/matrix.py" > /dev/null
tmpdir="$(mktemp -d)"
git archive c3b046be585fb611db83253e2430adffff15a7ef | tar -x -C "$tmpdir"
cd "$tmpdir"
python3 -B launch.py verify
bash offline.sh tests/gates.py
git apply --check "$variant/budget.diff"
git apply "$variant/budget.diff"
cmp src/budget.py "$variant/src/budget.py"
cp "$variant/tests/budget433.py" tests/
bash offline.sh tests/budget433.py --legacy-gates
```

下列命令在同一临时目录运行。需要将两个变量分别指向上一轮 D-LoRA 和 B+ 的黑碗 init 43 目录，各目录包含 force_macros.jsonl、material_500hz.jsonl、physics_log.npz。

```bash
bash offline.sh tests/budget433.py "${D_LORA_EP4:?}" "${B_PLUS_EP4:?}"
```

应用补丁后原版输入清单会报告控制器哈希变化。保留原版校验逻辑，切勿将临时副本直接当作已封版的在线启动环境。
