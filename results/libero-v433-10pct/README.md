# RoboProbe v4.3.3 消融结果

[视频对照](VIDEOS.md) · [代码与测试](https://github.com/wanqin2003/RoboProbe/tree/7e0cbb2ba58e44904fa50dc1c409a71f8fa9804d/experiments/v4.3.3) · [下载公开版 ZIP](https://github.com/wanqin2003/RoboProbe/releases/download/libero-v433-10pct/RoboProbe-LIBERO-v4.3.3-168.zip)

主报告见 [ABLATION_1_10_REPORT.md](ABLATION_1_10_REPORT.md)。逐条分数与原始路径见 [episodes.csv](episodes.csv)，模型组别及计时见 [summary.json](summary.json)。本说明补充封账后的独立复核，所有失败保留在计分分母。

## 结论与边界

- 168 次独立登记的回合共 2,630 轮 Planner，成功 123，余下 45 条均为 cell_budget 截断。全部按一次尝试计分。未补跑或替换。两条黑碗流分别从 init 40 和 44 冷启动。
- 原生 16 个初态上，A 为 14/16，B+ 和 D-LoRA 各 13/16。D-LoRA 启动了两次训练，共 658.107 秒。原生任务“无掉点”和“完全静默”均未得到验证。
- 物理轴 24 个回合中 B 为 21/24，B+ 为 14/24。黑碗两流合计 B 为 7/8，B+ 为 1/8，相差 6 次。B+ 八条黑碗均未扩步，七条失败都在第 25 轮截断，日志都出现过空抓和滑脱。这里能排除这七条出现无效扩步，无法用组间分差锁定其它机制的因果责任。建议在扩大规模前优先读首把定位、抓持及恢复轨迹，维持通用控制策略。
- 主报告覆盖 1,605 个带预算的宏。28 个宏获准额外迭代，共 1,636 次发放，1,629 次实际控制步。两项计数的差值来自迭代入口即可结束，不必执行控制步。离线 M14 回放不等价于重新跑完整回合。
- 牛奶盒 init 2 在 B+、D-Prompt、D-LoRA 的首个接触帧为 26.247 N，29.146 秒记录到全程峰值 1,816.524 N。这三个峰值帧均未记录夹爪接触，对应回合未锁存易碎或扩步。报告另列仅抬高的两项任务，避免用混合峰值代表轻放质量。

## 跨轨道核对

按矩阵定义的同任务、同物理条件、同初态，跨组 40/40 配对一致。另用 Pillow 解码 336 张初始 PNG，对每个 RGB 字节串计算 SHA256，与 NPZ 中的摄像头数组核对，336/336 一致。模型没有接收此评分通道。原生 A 通过独立的物理步后只写采样补齐 500 Hz 力和位移，其他组沿用原来的只写评分接口。

如果把物理条件也忽略，按基础套件、题号、初态和种子合并后为 36 个键，其中 34 个完全一致。原生 libero_goal 2 与物理变体 high_wine 的 init 0、1 初态 SHA256 和种子相同，但两路 RGB 均不逐字节相同。下表给出 A 组直接解码的差异像素数，每张为 512 × 512。不同场景下的图像不能宣称完全一致，不能将跨轨差异当成只改变算法的配对实验。

| 初态 | 种子 | agentview 不同像素数 | 腕相机不同像素数 | 原生流 | 加高加重流 |
| --- | --- | --- | --- | --- | --- |
| 0 | 7 | 1 | 31 | v433-s013/ep1 | v433-s025/ep1 |
| 1 | 8 | 3 | 33 | v433-s013/ep2 | v433-s025/ep2 |

## 下载与复核

[Release](https://github.com/wanqin2003/RoboProbe/releases/tag/libero-v433-10pct) 内的公开版包含 168 段仿真视频、逐回合评分、动作与预算记录、力控审计、适用的更新记录和实验代码差异。逐回合记录在解压后的 streams 目录中按 source 字段定位，视频位置见 [videos.csv](videos.csv)。累计运行 15 小时 35 分 37.891 秒，评测区间 14 小时 59 分 53.178 秒。显存和健康检查见 [service_audit.json](service_audit.json)。

原始运行身份由 [v4.3.2 基线](https://github.com/wanqin2003/RoboProbe/tree/c3b046be585fb611db83253e2430adffff15a7ef) 和 [v4.3.3 差异](https://github.com/wanqin2003/RoboProbe/tree/7e0cbb2ba58e44904fa50dc1c409a71f8fa9804d/experiments/v4.3.3) 共同确定。run.json 的 commit 指向运行后归档的代码差异。控制器仅变更 src/budget.py。仓库根入口仍是 v4.3.2。

公开版移除了主机路径、控制面、服务日志和设备标识。模型、训练适配器、原始双相机数组和大体积物理采样保留在实验机器。原始审计数字和 offline/audit.json 中的 files 为运行时记录。目录内 SHA256SUMS 用于 Git 检出，Release 的外层文件哈希见 [RELEASE-SHA256SUMS](RELEASE-SHA256SUMS)。解压后也可在包内独立校验。

```bash
shasum -a 256 -c SHA256SUMS
```
