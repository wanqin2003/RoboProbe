# RoboProbe v4.3.4 · 黑碗配对复测

[重力四档与夹取分析](diagnostics/ANALYSIS.md) · [逐回合报告](REPORT.md) · [视频对照](VIDEOS.md) · [分数](episodes.csv) · [切换探针](probe.json) · [下载 ZIP](https://github.com/wanqin2003/RoboProbe/releases/download/libero-v434-black-bowl/RoboProbe-LIBERO-v4.3.4-black-bowl.zip)

本轮在 8 个相同初态上比较 B+ 和 D-LoRA，每组 8 条，共 10/16 成功。所有失败和截断均计入。旧版 B 只作历史对照，未追加运行。

| 组别 | v4.3.3 | v4.3.4 | 可配对 | 失败转成功 | 成功转失败 |
|---|---:|---:|---:|---:|---:|
| B+ | 1/8 | 4/8 (50.0%) | 8 | 4 | 1 |
| D-LoRA | 4/8 | 6/8 (75.0%) | 8 | 3 | 1 |

两组都沿用 Force v3.3，恢复 Lento 原版系统提示，保持物理参数和扩步门控。D-LoRA 同时修正了跨流卸载时的身份匹配。两项改动对 D-LoRA 的贡献无法由这次复测拆开。每组仅有两条独立四回合流，结果仅反映这组黑碗初态。

## 权重与时钟

- D-LoRA 完成 4 次训练，接受 3 次，拒绝 1 次。后续 6 个计分回合中有 100 条回包匹配已接受权重。流末接受的更新不一定进入闭环。
- 同输入跨权重探针通过。该探针在计分完成后执行，未增加仿真回合。全部门禁联合验收通过。
- UTC 从 2026-12-21T03:00:45.745769+00:00 到 2026-12-21T05:11:41.984488+00:00。总计 02:10:56.238，评测窗口 01:47:21.638。纳秒记录见 [run.json](run.json)，每轮调用次数为该回合报告所列各角色调用数之和。
- [服务采样](service_audit.json) · [离线回归](offline/audit.json) · [实验矩阵](matrix.json) · [历史批次](https://github.com/wanqin2003/RoboProbe/tree/908f00d0337afeb37ef03c5c49b1e93b65cf9b12/results/libero-v433-10pct)

## 补充诊断

- [diagnostics/ANALYSIS.md](diagnostics/ANALYSIS.md)
- [diagnostics/delivery.json](diagnostics/delivery.json)
- [diagnostics/ff_audit.json](diagnostics/ff_audit.json)
- [diagnostics/first_grasp.json](diagnostics/first_grasp.json)
- [diagnostics/gravity.csv](diagnostics/gravity.csv)
- [diagnostics/lora_http.json](diagnostics/lora_http.json)
- [diagnostics/recovery.json](diagnostics/recovery.json)
- [diagnostics/replay_metrics.json](diagnostics/replay_metrics.json)

## 代码与校验

- [v4.3.4 代码与协议](https://github.com/wanqin2003/RoboProbe/tree/e0b6b0747dbc3a4cc7dc8b8db5d0d9ece4135a15/experiments/v4.3.4)
- [环境与复核工具](https://github.com/wanqin2003/RoboProbe/tree/908f00d0337afeb37ef03c5c49b1e93b65cf9b12/experiments/v4.3.4/infra)
- [公开发布页](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-v434-black-bowl)

按 summary.json 的 source 定位脱敏回合记录。视频与原始摘要对应关系见 videos.csv。公开包去掉了控制面配置、部署路径、服务标识、逐次响应 ID、模型输入图像和训练权重。文件哈希按公开内容重新计算，run.json 保留现场汇总文件摘要。

进入本目录或 ZIP 中的同名目录后执行以下命令。

```bash
shasum -a 256 -c SHA256SUMS
```
