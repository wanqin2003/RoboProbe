# 版本记录

## libero-v434-black-bowl · 16 回合复测

- 发布 [独立 v4.3.4 文件集](experiments/v4.3.4/README.md)，修复单槽 LoRA 跨流驱逐鉴权及旧槽状态，恢复官方 Lento 模板。保留历史控制器、原有物理阈值和全部旧结果。
- 补充 [端口预检与 FastSeg 可选配置](experiments/v4.3.4/infra/README.md)，记录文件句柄上限及无界面环境的依赖提示。
- 新增 [16 条闭环与对应录像](results/libero-v434-black-bowl/README.md)、响应版本核对、回切数值试验和 [44 个独立 CPU 复放条件](results/libero-v434-black-bowl/diagnostics/ANALYSIS.md)。复放未追加到成功率分母。

## libero-v433-10pct · 168 回合消融

- 归档 [v4.3.3 预算门控与测试](experiments/v4.3.3/README.md)，保留仓库根部 v4.3.2 冻结代码与旧标签。
- 新增 [48 条原生与 120 条物理 OOD 记录](results/libero-v433-10pct/README.md)，包括全部 45 条截断和 168 个视频。按相同物理条件配对，40 组的种子、初态和双相机图像均一致。
- [公开下载包](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-v433-10pct) 附逐回合力控、扩步及适用的慢层更新记录和 SHA256 清单。

## main · 统一维护

- 将原始代码提交历史合入结果仓库，沿用根目录的 `launch.py`、`offline.sh`、依赖清单、校验文件和测试。
- 首轮数据移至 [results/libero-20261220](results/libero-20261220/README.md)。仅更新说明、来源路径与说明文件校验，保留逐回合成绩、视频、原标签和下载包。
- 增加[结果导入与复核工具](scripts/results.py)、[实验索引](results/README.md)及[协作流程](CONTRIBUTING.md)。评测代码版本仍为 v4.3.2。

## libero-20261220 · 实验归档

[原始结果提交](https://github.com/wanqin2003/RoboProbe/commit/56552e61e7115064127a973b87914acc25810901) · [下载](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-20261220)

- 五组配置、三个任务、40 个已评分回合，31 个成功。首批 32 个回合，单独配置 Worker 后完成 8 个 D-LoRA 回合。
- 此标签保留当时的结果仓库结构。统一目录请查看 main。

## v4.3.2 · 原始代码

[代码提交 c3b046be](https://github.com/wanqin2003/RoboProbe/commit/c3b046be585fb611db83253e2430adffff15a7ef) · [原发布说明](RELEASE_V4_3_2_SUMMARY.md)

- 五组 LIBERO 实验、Force v3.3、材质锁定、提示记忆及 LoRA 更新。
- 保留原始的 214 项输入锁、离线测试记录和迁移包。此标签指向评测源码，实验结果另有批次标签。
