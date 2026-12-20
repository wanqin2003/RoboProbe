# v4.3.2 离线发布简报

**代码冻结通过，可移交 8×H200 做目标机预检。** 本轮在线轨迹、服务请求、模型加载和真实训练均为 0。当前证据限于离线集成、历史回执和可迁移性，未检验目标机吞吐、显存或论文指标。

[迁移包](release_v4_3_2.tar.gz) · [清单](RELEASE_V4_3_2_MANIFEST.json) · [部署](DEPLOY.md) · [门控原始结果](GATE_RESULTS.json) · [校验和](SHA256SUMS)

包 SHA-256 为 `2852f46a9d7c99e355aa332525a86873ddec2f1e7266caaf7b0b6de194ee74e8`。清单锁定 214 个输入。压缩包逐文件复核，并在[独立路径](audit/relocate.log)解压后再次通过 51/51。三套 Python 依赖、外部源码提交和本地模块来源见 `environment/`。权重、外部 Lento 软件环境与 LIBERO 数据需在目标机预置。

## 结构与组别

- `launch.py` 提供离线计划、部署配置生成和逐流评测。每流新建 stream 目录，逐回合独立进程，25 轮上限，额外录像关闭。无 Fast TTT-MLP。
- `src/` 包含力控、锁存、预算、运行时血缘、顺序入口、归因、冷却与隔离控制面。冻结 Force 六文件、v3.3 重力外层、材质锁存、预算、血缘和 v4.3.1 入口均按原件复制。Prompt 见 `prompts/`，仅任务指令随场景变化。
- `tests/` 保存用例、最小回放证据与各轮原始产物。`audit/` 保留开发期夹具及导入错误、全量检查记录和前后哈希。迁移包排除本机开发日志与模拟事务状态。

本次采用以下消融定义。A 为原生 Lento，B 为冻结 Force v3.2，B+ 为 v3.3 加材质判断与预算，两种 D 共用 B+，分别启用提示记忆或 LoRA。A 无 Force 中断与 500 Hz 评分。B 及以上均保留冻结检测器的原有工作条件，材质开关不屏蔽安全路径。

以下是目标机部署就绪后的五组配对示例。先按 [DEPLOY.md](DEPLOY.md) 配置。四组双卡用 `V432_LANE=0…3`，默认 Planner 分别占 0、2、4、6，视觉与对应 Worker 共用相邻奇数卡。跨组 24 个服务端口无重叠。可单独设定端口、卡号、显存比例、模型、control 和输出路径。启动真实任务前可将 run 改为 plan 审阅。

```bash
"$LENTO_ROBOT_PYTHON" -B launch.py run --group A        --task black_bowl --stream-id bowl-a
"$LENTO_ROBOT_PYTHON" -B launch.py run --group B        --task black_bowl --stream-id bowl-b
"$LENTO_ROBOT_PYTHON" -B launch.py run --group B+       --task black_bowl --stream-id bowl-plus
"$LENTO_ROBOT_PYTHON" -B launch.py run --group D-Prompt --task black_bowl --stream-id bowl-prompt
"$LENTO_ROBOT_PYTHON" -B launch.py run --group D-LoRA   --task black_bowl --stream-id bowl-lora
```

## 离线验收

| 检查 | 通过 | 证据 |
|---|---:|---|
| 冻结 Force | 10/10 | 原回归脚本和冻结源码 |
| 重力、锁存、安全 | 8/8 | 256 种组合。自由空间 0.0 N，非轻放误减速 0。两种材质在横移与软 Z 合成序列均报滑脱，检测调用 1,860/1,860 帧。自由空间碰撞均早停 |
| 步数预算 | 9/9 | 仅持物易碎软 Z 向下段放大 3 倍，120 → 360。保留提前终止和总步数上限 |
| 调用血缘 | 4/4 | 分支、跨 cell、函数及循环、日志 |
| 顺序 | 6/6 | 真实宏回执 → 实际调用血缘 → 完整派生回执 → 归因及冷却，重复提交拒绝 |
| 首吊冷却 | 2/2 | v4.3.1 Ep 3 和 Ep 4 真实回执，见下表 |
| 接口与参数 | 5/5 | 材质命令对齐、Prompt、非法证据、跨卡隔离、部署配置 |
| 组装 | 5/5 | 五组策略与控制器 |
| 慢层事务 | 2/2 | 使用本地替身验证提示记忆、LoRA 选路与提交，无真实模型调用 |

| 黑碗 | 首闭爪 | 首吊回执 | 去皮 kg | 稳定冷却 | 最终分流 |
|---|---|---|---:|---|---|
| Ep 3 | GRASP_CONFIRMED | FREE_DONE | 0.337516 | 是 | skipped_cooldown |
| Ep 4 | GRASP_CONFIRMED | GRASP_EMPTY | 0 | 否 | skipped_attribution |

首吊限定在第一次闭爪到松爪或再次闭爪之间。必须仍持物、去皮就绪、估重有限且为正，无首吊空抓。Ep 4 后续重抓不会覆盖首吊。恢复前后都指向碗沿，缺少语义变化，归因门控静默。慢层仅读取物理回执、真实调用与 Planner 上下文，终止控制仅传轮数、截断和错误标记。LoRA 沿用 q/v 投影、r=8、alpha=16、10 步、学习率 2e-4、UL=0.5、裁剪 1.0。

**已知边界**　12 mm/s 包络和 3 倍预算保留了上轮实测行为。酒瓶预算复测原生成功 2/2，接触早停及显式释放均为 0/2。原生终止与冻结接触阈值未改，不能将离线通过计为该物理目标已达成。检测调用覆盖率也不代表滑脱召回率。

## 被动终检与耗时

[资产审计](audit/after.json)覆盖 66,368 个文件，其中官方跟踪文件 1,029 个，Force/v3/v4.2 分别为 6/14/13。新增、缺失及 SHA-256 漂移均为 0。[监听与进程启动标记](audit/final_pid.json)前后一致。18080、17600、17601、17602 的 PID 依次为 2251942、2251966、2253244、2254238，π0.5 的 8001 为 2721049。18770 前后均未监听。未发 HTTP 探活。

[START](START.json) → [END](END.json) 单调时钟共 **828.414236483 s**，截至简报组装与终检完成。[账本](COST.json)未分配 0 ns，估算 0 次。
