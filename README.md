# RoboProbe

在 LIBERO 中，用相同任务、初始状态和种子比较 Lento、力反馈、材质判断、提示记忆和在线 LoRA 更新。这里同时维护评测代码、实验协议和逐回合结果。

[快速部署](DEPLOY.md) · [全部实验](results/README.md) · [首轮 40 个视频](results/libero-20261220/README.md#40-个回合的视频) · [首轮下载](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-20261220) · [协作指南](CONTRIBUTING.md) · [版本记录](CHANGELOG.md)

## 12 月 30 日 · 起吊后，少等 280 毫秒会怎样？

同样在第 800 毫秒开始搬运，把 280 毫秒的等待挪到起吊前，**通过率从 22.69% 提至 26.08%**。1,296 组配对，72 次改善、28 次退化，净增 44 次。严格跨物体与姿态时，力矩选时未超过等次数随机对照。

[阅读完整结果](results/carry-timing-20261230/README.md) · [查看 6,480 条仿真记录](results/carry-timing-20261230/data/trials.csv) · [复算配对结果](results/carry-timing-20261230/README.md#复算)

![相同总时间下两种等待顺序的对照](results/carry-timing-20261230/timeline.svg)

## v4.3.4 · 黑碗复测与重力补偿

[实验结果](results/libero-v434-black-bowl/README.md) · [四档前馈分析](results/libero-v434-black-bowl/diagnostics/ANALYSIS.md) · [16 个视频](results/libero-v434-black-bowl/VIDEOS.md) · [用独立目录运行修复版](experiments/v4.3.4/README.md) · [下载 ZIP](https://github.com/wanqin2003/RoboProbe/releases/download/libero-v434-black-bowl/RoboProbe-LIBERO-v4.3.4-black-bowl.zip)

| 黑碗任务 | v4.3.3 | v4.3.4 | 改动 |
|---|---:|---:|---|
| B | 7/8 | — | 历史参照，未重跑 |
| B+ | 1/8 | 4/8 | 恢复官方提示词和 API 描述 |
| D-LoRA | 4/8 | 6/8 | 同上，另修复跨流卸载与权重切换 |

两条独立冷启动流中共有 6 个回合的 100 条 Planner 回复来自已接受权重。相同输入的切换探针确认输出概率改变且回切可复现。16 个正式回合保留 1.0 倍前馈。另做 44 个 CPU 放置段复放对照，0.5 倍在新 B+ 的 8 段中全部确认接触。整任务成功率仍需独立闭环验证。仓库根目录保留冻结的 v4.3.2。

## v4.3.3 · 168 回合消融

[完整报告](results/libero-v433-10pct/ABLATION_1_10_REPORT.md) · [168 个视频按初态对照](results/libero-v433-10pct/VIDEOS.md) · [逐回合数据](results/libero-v433-10pct/episodes.csv) · [下载 ZIP](https://github.com/wanqin2003/RoboProbe/releases/download/libero-v433-10pct/RoboProbe-LIBERO-v4.3.3-168.zip) · [代码差异与回归](experiments/v4.3.3/README.md)

8 张 L20D，54 条独立任务流，123 个成功回合，45 个回合达到 25 轮上限。原生与物理 OOD 的组别覆盖不同，分轨比较。末列为物理 OOD 中的黑碗子集。

| 组别 | 原生 LIBERO | LIBERO-Phys | 黑碗 |
|---|---:|---:|---:|
| A | 14/16 | 16/24 | 4/8 |
| B | — | **21/24** | **7/8** |
| B+ | 13/16 | 14/24 | 1/8 |
| D-Prompt | — | 17/24 | 4/8 |
| D-LoRA | 13/16 | 15/24 | 4/8 |

门控修复消除了旧日志回放中 240 次无效扩步，本轮 B+ 的 8 条黑碗轨迹均未扩步，仍有 7 条截断。组间差异不能单独归因于预算门控。运行范围、两个轨道的图像核对与发布内容见[本批说明](results/libero-v433-10pct/README.md)。仓库根目录的启动器仍对应 v4.3.2。

## 第一轮配对评测

代码 [v4.3.2](https://github.com/wanqin2003/RoboProbe/tree/v4.3.2) · 2026-12-20 · 八卡 L20D · RLinf/Lento-1.0

每组运行 4 个黑碗初态、2 个高位酒瓶初态和 2 个牛奶初态。下表为成功回合数与已评分回合数。点击组别可查看该组录像。

| 组别 | 配置 | 黑碗 | 酒瓶 | 牛奶 | 合计 | 成功率 |
|---|---|---:|---:|---:|---:|---:|
| [A](results/libero-20261220/videos/A) | Lento 原生 | 1/4 | 2/2 | 2/2 | 5/8 | 62.5% |
| [B](results/libero-20261220/videos/B) | Force v3.2 | 4/4 | 2/2 | 2/2 | 8/8 | 100% |
| [B+](results/libero-20261220/videos/B-plus) | Force v3.3、材质锁定与预算 | 1/4 | 2/2 | 2/2 | 5/8 | 62.5% |
| [D-Prompt](results/libero-20261220/videos/D-Prompt) | B+ 加提示记忆 | 3/4 | 2/2 | 2/2 | 7/8 | 87.5% |
| [D-LoRA](results/libero-20261220/videos/D-LoRA) | B+ 加 LoRA 更新 | 2/4 | 2/2 | 2/2 | 6/8 | 75% |

共 40 个回合，31 个成功。9 个失败都在黑碗任务中耗尽了代码执行预算（`cell_budget`）。五组的得分差异全部来自这 4 个黑碗初态，无法据此推断在整个 LIBERO 上的优劣。原生成功、接触与显式释放需分开解读。

[逐回合数据](results/libero-20261220/episodes.csv) · [结构化汇总](results/libero-20261220/summary.json) · [对照视频与部署差异](results/libero-20261220/README.md) · [运行版本与时间](results/libero-20261220/run.json)

## 从代码开始

用 Git 完整克隆。以下命令只检查文件、生成任务计划和复核结果，不启动模型或仿真服务。

```bash
git clone https://github.com/wanqin2003/RoboProbe.git
cd RoboProbe
python3 -B launch.py verify
python3 -B launch.py plan --group A --task black_bowl --stream-id inspect
python3 -B scripts/results.py check
```

`verify` 校验 v4.3.2 锁定的 214 项输入。默认黑碗计划包含初态 40–43、种子 7–10。计划里的模型和输出路径需要按机器配置。

### 运行真实评测

先按 [部署指南](DEPLOY.md) 配好 Linux、CUDA、LIBERO、RPent、RLinf、RUAInfer、三套 Python 环境与外部权重，核对卡号、端口和内存。部署服务就绪后，可在使用相同配置的终端运行一个回合。

```bash
"$LENTO_ROBOT_PYTHON" -B launch.py run \
  --group A --task black_bowl --episodes 1 --init 40 --seed 7 \
  --stream-id "a-bowl-$(date -u +%Y%m%dT%H%M%SZ)"
```

每条新任务流使用唯一 ID。保留每个回合的 `report.json`、`termination.json` 和实际代码提交。D-LoRA 还需独立检查 Worker 显存。第一轮在 L20D 上为 Worker 单独分配 GPU，具体改动随[实验归档](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-20261220)保存。原版部署参数保留在源码中。

## 仓库导航

| 入口 | 用途 |
|---|---|
| [launch.py](launch.py) · [src/settings.py](src/settings.py) | 命令、五组策略、初态和种子 |
| [src/runner.py](src/runner.py) · [src/episode.py](src/episode.py) | 任务流执行与回合评分 |
| [prompts](prompts/) · [environment](environment/) | 提示模板、依赖及外部源码版本 |
| [tests](tests/) · [audit](audit/) · [发布记录](RELEASE_V4_3_2_SUMMARY.md) | 离线测试、原始校验材料与局限 |
| [scripts/results.py](scripts/results.py) · [results](results/README.md) | 按批次导入成绩和校验历史结果 |
| [Releases](https://github.com/wanqin2003/RoboProbe/releases) | 轻量结果包及完整运行归档 |

## 协作与来源

开发和评测统一以本仓库 `main` 为起点。代码使用 `vX.Y.Z` 标签，实验按批次写入 `results/<run-id>/`，每次保留代码提交号与校验值。具体步骤见[协作指南](CONTRIBUTING.md)。

原始实现来自 [Sunzr25/RoboProbe-v4.3.2](https://github.com/Sunzr25/RoboProbe-v4.3.2/tree/c3b046be585fb611db83253e2430adffff15a7ef)，原作者提交历史与 [Apache-2.0 许可](LICENSE)一并保留。外部模型、数据及第三方组件遵循各自的许可。
