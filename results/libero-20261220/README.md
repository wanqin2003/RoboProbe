# RoboProbe v4.3.2 · LIBERO 配对评测

本轮 40 个回合全部完成评分，31 个成功（77.5%）。9 个失败都发生在黑碗任务，终止原因均为 `cell_budget`。三个预设共 8 个初始条件，每个条件都跑了同样的 5 组配置。样本量只支持描述本轮表现，覆盖范围限于这三个任务。

[逐回合成绩](episodes.csv) · [视频与帧数核验](videos.csv) · [结构化汇总](summary.json) · [校验清单](SHA256SUMS)

[40 个视频与成绩表 · 11.3 MB](https://github.com/wanqin2003/RoboProbe/releases/download/libero-20261220/RoboProbe-LIBERO-40-20261220.zip) · [完整实验归档 · 1.51 GB](https://github.com/wanqin2003/RoboProbe/releases/download/libero-20261220/RoboProbe-LIBERO-serial-20261219T181354Z-79841-combined.zip)

完整包保留两批轨迹、逐回合报告、部署差异及日志。解压后再展开其中的两个批次 ZIP 即可按回合查阅。

## 对照结果

| 组别 | 方法 | 黑碗 | 酒瓶 | 牛奶 | 总成功 | 平均算法耗时 |
|---|---|---:|---:|---:|---:|---:|
| A | Lento 原生 | 1/4 | 2/2 | 2/2 | 5/8 | 237.15 秒 |
| B | Force v3.2 | 4/4 | 2/2 | 2/2 | 8/8 | 192.45 秒 |
| B+ | Force v3.3 与材质锁定 | 1/4 | 2/2 | 2/2 | 5/8 | 251.99 秒 |
| D-Prompt | B+ 与提示记忆 | 3/4 | 2/2 | 2/2 | 7/8 | 256.41 秒 |
| D-LoRA | B+ 与 LoRA 更新 | 2/4 | 2/2 | 2/2 | 6/8 | 230.51 秒 |

## 40 个回合的视频

点击成功或失败即可查看对应的 MP4。每行对应同一任务、初态和随机种子。每个配置的三个任务流相互独立，流内顺序运行。

| 任务 | 初态 | 种子 | A | B | B+ | D-Prompt | D-LoRA |
|---|---:|---:|---|---|---|---|---|
| black_bowl | 40 | 7 | [失败](videos/A/black_bowl_init40_seed07.mp4) | [成功](videos/B/black_bowl_init40_seed07.mp4) | [失败](videos/B-plus/black_bowl_init40_seed07.mp4) | [成功](videos/D-Prompt/black_bowl_init40_seed07.mp4) | [失败](videos/D-LoRA/black_bowl_init40_seed07.mp4) |
| black_bowl | 41 | 8 | [失败](videos/A/black_bowl_init41_seed08.mp4) | [成功](videos/B/black_bowl_init41_seed08.mp4) | [失败](videos/B-plus/black_bowl_init41_seed08.mp4) | [失败](videos/D-Prompt/black_bowl_init41_seed08.mp4) | [成功](videos/D-LoRA/black_bowl_init41_seed08.mp4) |
| black_bowl | 42 | 9 | [失败](videos/A/black_bowl_init42_seed09.mp4) | [成功](videos/B/black_bowl_init42_seed09.mp4) | [失败](videos/B-plus/black_bowl_init42_seed09.mp4) | [成功](videos/D-Prompt/black_bowl_init42_seed09.mp4) | [成功](videos/D-LoRA/black_bowl_init42_seed09.mp4) |
| black_bowl | 43 | 10 | [成功](videos/A/black_bowl_init43_seed10.mp4) | [成功](videos/B/black_bowl_init43_seed10.mp4) | [成功](videos/B-plus/black_bowl_init43_seed10.mp4) | [成功](videos/D-Prompt/black_bowl_init43_seed10.mp4) | [失败](videos/D-LoRA/black_bowl_init43_seed10.mp4) |
| high_wine | 0 | 7 | [成功](videos/A/high_wine_init00_seed07.mp4) | [成功](videos/B/high_wine_init00_seed07.mp4) | [成功](videos/B-plus/high_wine_init00_seed07.mp4) | [成功](videos/D-Prompt/high_wine_init00_seed07.mp4) | [成功](videos/D-LoRA/high_wine_init00_seed07.mp4) |
| high_wine | 1 | 8 | [成功](videos/A/high_wine_init01_seed08.mp4) | [成功](videos/B/high_wine_init01_seed08.mp4) | [成功](videos/B-plus/high_wine_init01_seed08.mp4) | [成功](videos/D-Prompt/high_wine_init01_seed08.mp4) | [成功](videos/D-LoRA/high_wine_init01_seed08.mp4) |
| milk | 0 | 7 | [成功](videos/A/milk_init00_seed07.mp4) | [成功](videos/B/milk_init00_seed07.mp4) | [成功](videos/B-plus/milk_init00_seed07.mp4) | [成功](videos/D-Prompt/milk_init00_seed07.mp4) | [成功](videos/D-LoRA/milk_init00_seed07.mp4) |
| milk | 1 | 8 | [成功](videos/A/milk_init01_seed08.mp4) | [成功](videos/B/milk_init01_seed08.mp4) | [成功](videos/B-plus/milk_init01_seed08.mp4) | [成功](videos/D-Prompt/milk_init01_seed08.mp4) | [成功](videos/D-LoRA/milk_init01_seed08.mp4) |

## 运行和解释

- 北京时间 2026-12-20 02:13:54 至 06:25:05，含冷启动、排障和归档。使用八卡 L20D 开发机与 RLinf/Lento-1.0。首批完成 32 个回合，D-LoRA 在首批进入环境前遇到显存限制。为其 Worker 分配独立 GPU 后补齐 8 个回合。此前单独运行的 A 组冒烟未计入。
- 本轮仓库评分与原生成功标志一致。31 个成功回合中有 19 个结束时仍记录到夹爪接触，成功与显式释放应分开判断。A 只有控制步记录，其余组另有 500 Hz 记录。
- 共 1,505 次模型调用，28,093 个控制步。逐一解码计数得到 28,011 帧，23 条录像中的 82 步差额全部对应称重去皮时的悬停步。每回合保留一份常规视频，未开启额外渲染。
- 五个组共享同一组任务和初态。高位酒瓶与牛奶均为每组 2/2，全部组间差异都来自黑碗的 4 个初态。没有遍历 LIBERO 全套任务。

## 来源

[返回项目首页](../../README.md) · [实验索引](../README.md) · [运行版本与时间](run.json) · [归档校验值](RELEASE-SHA256SUMS)


[评测源码 c3b046be](https://github.com/wanqin2003/RoboProbe/tree/c3b046be585fb611db83253e2430adffff15a7ef) · [预设与组别](https://github.com/wanqin2003/RoboProbe/blob/c3b046be585fb611db83253e2430adffff15a7ef/src/settings.py#L15-L23) · [部署说明](https://github.com/wanqin2003/RoboProbe/blob/c3b046be585fb611db83253e2430adffff15a7ef/DEPLOY.md)
