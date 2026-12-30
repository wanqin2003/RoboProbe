# RoboProbe 实验归档 · 2026-12-30

这份归档把已计分实验、暂停现场和后续独立物理研究分开。**共享盘全量备份正在传输中**。本页列出的可浏览表格可以单独使用。原始附件已加密，只有仓库写入者能看到对应的 Release 草稿，解密身份文件保存在仓库外。

## 从这里开始

| 材料 | 范围与使用方法 |
| --- | --- |
| [v4.3.2](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-20261220) · [v4.3.3](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-v433-10pct) · [v4.3.4](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-v434-black-bowl) | 既有版本及发布材料 |
| [v4.3.5 暂停快照](https://github.com/wanqin2003/RoboProbe/releases/tag/v4.3.5-snapshot.837) | 837 / 6,310，保留熔断和未完成状态 |
| [v4.3.7 门禁对照](01-gates-v437/table_compare.csv) | v4.3.5、v4.3.6、v4.3.7 的分母分别列明。[84 条独立回合](01-gates-v437/episodes.csv)只取 v4.3.7 R2，未拼入首轮失败现场 |
| [开发轮次总表](02-development/run_summary.csv) | 截至 12 月 29 日原汇总的 26 轮，[1,890 条记录](02-development/episodes_1890.csv)与[945 对](02-development/paired_945.csv)。包含 R2，不得重复累加 |
| [逐次训练汇总](02-development/training_logp.csv) | 训练与拒收、迁移差异、语义词和同流后续回合。完整查询与中间变量保存在加密档案 |
| [力觉时窗](03-force/metrics.csv) · [开度和运动学对照](03-force/strong_controls.csv) | 早期失持、严格未来事件和条件分组。开发集分析，未解封黑碗 60–99 初态 |
| [制动时机](04-transfer/timing_summary.csv) · [原始测量表](04-transfer/timing.csv) | 12 月 30 日，三类物体，两个姿态，250 g 与 350 g，144 个设定，每个设定 5 条轨迹 |
| [原跨物体对照](04-transfer/cross.json) · [轻重配对](04-transfer/mass.json) | 原先 200 g 和 400 g 的任务。与当天的新质量试验分开使用 |
| [数据字典索引](DATASETS.csv) · [校验单](SHA256SUMS) | 列明导出表行数和仅保留在加密版的列。历史路径、查询文本和训练代码未放到公开表里 |

### 结论边界

C3 在线 r63、r64 均封存。r64 位姿记录审计硬停，计分为 0/80。下面的物理实验没有 Planner、松爪或策略计分，不能据此声称任务成功率提升。手臂载荷估计、起吊风险和承托验证分别计量。离线真值只作标签。

| 强制制动时刻 | 复合风险 / 144 | 相对不制动避免 | 新增 | 放弃原本 2 秒持稳 | 末 50 ms 持续接触台面 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 不制动 | 19 | — | — | 0 | 60 |
| 150 ms | 0 | 19 | 0 | 84 | 139 |
| 250 ms | 0 | 19 | 0 | 84 | 133 |
| 350 ms | 7 | 12 | 0 | 84 | 134 |
| 500 ms | 13 | 7 | 1 | 84 | 138 |

以首次制动起点后至 2 秒为共同观察窗。复合风险取物体离起点高度至少 20 mm 且无夹爪或台面接触、水平偏移至少 20 mm、倾角至少 25° 的并集。较晚制动即使回到桌面，也可能已经发生风险。150 ms 的开度和跟踪误差逐对相同，载荷最大数值差约 4.89×10⁻¹² g。250 ms 及之后的各组在 250 ms 读数上完全一致。严禁用制动后的信号回推制动前的决策。

## 原始档案的恢复

进入 [Releases](https://github.com/wanqin2003/RoboProbe/releases)，选择 2026-12-30 实验归档草稿。GitHub 附件中没有私钥。下载时保留文件名，不要把密钥加入 Git 工作树。使用 age 1.4 或后续兼容版本。准备一个区分大小写、容量充足的空目录。所有命令都从本说明文件所在目录执行。

- 后缀为 `.tar.gz.age` 的独立包可分别解密。先用 `age -d -i "$KEY" "$FILE" | tar -tzf -` 列出内容，再解压至独立目录。Mac 包的 `INDEX.json` 记录原路径、长度及 SHA-256，测试输入补包需一起保留。
- 共享盘分卷以 `RP-CFS-0001.tar.zst.age` 开头。相同数据块只存一次，因此应从第 1 卷开始连续下载。解密后每卷包含 `blocks/<sha256>` 与 `INDEX.jsonl`。索引按顺序记录相对路径、文件字节数、修改时间纳秒值、模式、块偏移、块长度、类型以及哈希或链接目标。
- 恢复工具需 Python 3.9+ 和 zstandard。应保留足以容纳数据块和完整恢复树的空间。指定的输出目录必须尚不存在。

```bash
python3 -m pip install zstandard
python3 tools/restore.py "$DOWNLOADS" "$NEW_DIRECTORY" -i "$KEY"
```

恢复工具会校验 age 完整性、分卷顺序、内容块哈希与文件大小。另存符号链接清单，避免自动指向原服务器。缺卷时不要将部分恢复视为完整备份。凭据文件、版本库内部元数据及需人工排查的条目不进入公开结果。归档不修改原实验代码，也不启动服务。

