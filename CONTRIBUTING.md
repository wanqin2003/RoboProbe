# 协作与版本管理

代码、实验结果和发布都进入 [wanqin2003/RoboProbe](https://github.com/wanqin2003/RoboProbe)。`main` 为共同起点。建议通过短分支和 Pull Request 合并，便于复核两个人同时进行的工作。

## 1. 获取最新代码

首次克隆用 `git clone https://github.com/wanqin2003/RoboProbe.git`。已有旧仓库的本地副本时，先确认目录中没有待处理的本地修改，再执行下列命令。若提示历史分叉，保留本地分支并另建干净克隆。

```bash
git status --short
git remote set-url origin https://github.com/wanqin2003/RoboProbe.git
git switch main
git pull --ff-only origin main
git fetch origin --tags
```

运行中的工作目录保持固定版本。有并行任务时，可用 `git worktree add --detach ../roboprobe-run "$(git rev-parse HEAD)"` 隔离代码。环境、权重和运行目录单独配置。

## 2. 提交代码

```bash
git switch -c feat/experiment-runner
# 修改代码后，按文件或块确认提交范围
git add -p
git diff --cached --check
git diff --cached --stat
git commit -m "Describe the behavior change and tests"
git push -u origin HEAD
```

新增文件要单独 `git add <文件路径>`。在 GitHub 向 main 发起 Pull Request，说明改动、评测协议影响和自测结果。

**v4.3.2 的锁定范围**见 [输入清单](RELEASE_V4_3_2_MANIFEST.json)。更改已锁定的代码或向 `src/`、`prompts/`、`environment/`、`tests/fixtures/` 添加文件会影响原版校验。计划预览可运行，实际服务及评测入口会先校验。通用工具放 `scripts/`。若要发布新方法，保留原标签和测试记录，在新版本中更新对应入口、版本元数据和输入清单，重新运行测试并重新制作匹配的发布包。不要把旧测试结论沿用到改过的代码上。

```bash
python3 -B launch.py verify
python3 -B launch.py plan --group A --task black_bowl --stream-id inspect
python3 -B scripts/results.py check
# 完整的离线门控需要已配置的 Lento 环境
bash offline.sh tests/gates.py
```

代码版本用 `v主版本.次版本.修订版本`。修复、兼容性新增和不兼容变更分别递增修订、次、主版本。合入 main 并完成相应验证后，对确认过的提交执行 `git tag -a "$VERSION" "$CODE_SHA" -m "$VERSION"`，再执行 `git push origin "refs/tags/$VERSION"`。已发布标签保留原指向。

## 3. 提交一批新结果

启动前记录实际运行的完整代码 SHA、任务、初态、种子、模型、环境和部署差异。代码有改动时先提交。运行目录、服务密钥、后台日志与模型都放在版本库之外。保留失败回合和退出状态。

八卡串行评测汇总后，可导入含 `states`、`groups` 和 `rows` 的 [summary.json](results/libero-20261220/summary.json)。单独的 `launch.py run` 会产生逐回合报告，需先完成评分汇总。工具读取 summary.json 同目录的 `commit` 文件，也支持用 `--commit` 指定本仓库历史中的 40 位代码 SHA。

```bash
git switch main
git pull --ff-only origin main
RUN_ID="libero-$(date -u +%Y%m%d-%H%M%S)"
git switch -c "results/$RUN_ID"
# 在终端中将 RUN_DIR 指向已有的评分汇总目录
python3 -B scripts/results.py add "$RUN_ID" "${RUN_DIR:?请指定汇总目录}/summary.json"
python3 -B scripts/results.py check
git add -- results/README.md "results/$RUN_ID"
git diff --cached --stat
git diff --cached -- "results/$RUN_ID/run.json" "results/$RUN_ID/README.md"
git commit -m "Record $RUN_ID"
git push -u origin HEAD
```

导入只提取已评分的结构化字段，按原始批次重算成功数并更新索引。原始数据不变。批次名冲突、未评分记录、重复回合或统计不符时会停止。对照初态、成功判定和终止原因后再合并。若有更正，使用新批次并说明与旧批次的关系。

## 4. 视频、完整包与公开范围

新导入默认只包含数字、标识符和说明。请在 Pull Request 里补充运行时间、硬件和部署差异。可将已审查的视频、逐步轨迹等作为同一仓库的 Release 附件，标签用批次名，目标选已合并的结果提交。附件更新后核对 SHA-256，并在实验说明中填写链接。首轮 [libero-20261220](results/libero-20261220/README.md) 同时保留了 40 个小视频。

- 仓库公开。提交前审查日志、压缩包内层、图片和视频，去除凭据、账号信息和内部连接地址。
- `host8/`、`.host8/`、控制面、模型和依赖缓存保留在部署机器。只发布经过检查的材料。
- 若计算节点不能直连 GitHub，可把结果分支导出到单独的 Git bundle，在有权限的电脑上先检查内容，再推送分支。无需将个人 GitHub 凭据复制到服务器。

## 5. 复查首轮记录

```bash
python3 -B scripts/results.py check
git show --no-patch v4.3.2
git show --no-patch libero-20261220
# 在 Linux 完整克隆中复核所有结果文件
(cd results/libero-20261220 && sha256sum -c SHA256SUMS)
```

`results/libero-20261220/RELEASE-SHA256SUMS` 用于下载包。根目录 `SHA256SUMS` 用于原版代码迁移包与锁定清单。macOS 可用 `shasum -a 256 -c`。
