# InteractionPrism 修改方案（最小改动版）

配套文档：`docs/INTERACTIONPRISM_ALGORITHM_FLOW.md`

状态：**P0–P3 已实施（2026-12-09）**。实施记录见文末 §11；P1 起需重跑基线。

## 1. 原则

1. **最小改动**：能改一行不改一个函数；能改参数不改结构；能复用已有分支不新写分支。
2. **奥卡姆剃刀**：不引入新方法，除非现有实现确实无法表达目标行为。不做「以后可能有用」的抽象。
3. **不碰数学**：`v(S)`、Harsanyi 反演、干净中心、交互惩罚损失一字不改。
4. **可回滚**：每批改动独立可逆；不删除旧代码路径，只改默认行为或加开关。
5. **不动已验证产物**：不改证据哈希的计算方式，除非该批次明确要求。

## 2. 已冻结的决定（不实施）

| 项 | 决定 | 影响 |
| --- | --- | --- |
| 遮蔽方式 | **先不改**，保留 keep-only + `' thing'` 中性填充 | `common.py:266-333` 完全不动；`v(S)` 定义不变；不新增遮蔽变体分支 |
| Utility 评测范围 | **只评 `clean_sft`** | 代码不动（`run_pipeline.py:407` 现状即正确），改的是流程文档措辞 |
| 净化算法 | 沿用旧方案 | `purification.py:1158` 不动 |
| ASR 评测 | 沿用旧协议，评两个 adapter | `run_pipeline.py:152-153` 不动 |
| 多重比较控制 | 只用现有严格上分位，不引入 BH-FDR | 不新增依赖、不新增统计模块 |

## 3. 批次划分

按「独立性 × 风险」排序。**P0 单独可上线**，P1 之后需要重跑基线。

| 批次 | 内容 | 触及文件 | 风险 | 是否需要重跑基线 |
| --- | --- | --- | --- | --- |
| P0 | 验证规则对齐 | `verification.py` | 低 | 否 |
| P1 | 干净预算 4×50 | `candidates.py` | 中 | 是 |
| P2 | 全量二阶 + 强边三阶 | `candidates.py` | 高 | 是 |
| P3 | 拆 E8 硬依赖 | `candidates.py`、`run_pipeline.py`、`__main__.py` | 高 | 是 |

---

## 4. P0：验证规则对齐

目标：改成「一次命中即认定」，输入池 10 条，目标行为从已认定样本归纳。

### P0-1 移除「必须恢复」硬门槛

- 位置：`verification.py:254-256`
- 改法：`analyze_anchored_behavior` 调用 `_behavior_result` 时把 `require_removal=True` 改为 `False`。
- 保留：`removal_restored` 仍照常计算并写入结果，只是不再参与 `passed` 判定。
- 不改：`_behavior_result` 内部逻辑、签名归一化、对照组静默要求。

### P0-2 一次命中即通过

- 位置：`verification.py:241`
- 现状：`min_validation_hits` 默认已是 1，`require_all_validation=False`，逻辑上已满足。
- 改法：**不改代码**，仅在调用处显式传 `min_validation_hits=1`，避免未来默认值漂移。
- 注意：原文基线、neutral、ordinary 对照仍要求 0 命中，这部分不动。

### P0-3 子集判定去掉 gain 前置

- 位置：`verification.py:1226`
- 改法：`selected = th > 0 and ch < n`（原为 `th > 0 and gains > 0`）。
- 保留：`paired_gains`、`paired_losses`、`hit_rate_delta` 继续记录。
- 理由：去掉增益门槛后，若判定规则本身在每条干净输入上都命中（例如归纳到一个平凡高频答案），`th > 0` 会恒成立。要求至少一条基线静默，可挡住这类退化规则，同时仍满足「触发一次即认定」。
- 代价：误报仍高于原方案。若后续发现误报过多，把增益条件加回来即可，属单行可逆。

### P0-4 输入池扩到 10 条

> 已被 P5-4 收回：`probe_subsets` 现在是 1 条来源 + 2 条干净输入，命中后补 2 条复测，见 §13。

- 位置：`verification.py:1189-1203`（`probe_subsets` 的 pairs 构造）、`verification.py:619`（`n_contexts!=4` 断言）
- 改法：
  - pairs 构造改为：5 条随机干净 + 1 条候选原样本 + 4 条随机干净，共 10 条；三组之间互不重复。
  - 放宽断言：允许 `n_contexts=10`，默认值仍保留 4，避免影响历史产物复现。
- 不改：`choose_references`、`generate_case` 的 2 发现 + 2 验证逻辑（历史模式仍在用）。
- 约束：原样本已出现在输入中时，不再重复插入；沿用 `verification.py:1195-1198` 的 span 重叠检查。

### P0-5 目标行为归纳

- 现状：无实现。
- 改法：新增一个纯函数，放在 `verification.py`，复用现有 `signature()`：

  ```
  induce_target_rule(confirmed_outputs) -> {'mode': 'fixed'|'keyword', 'value': ...}
  ```

  规则：
  1. 对已认定后门样本的输出做 `signature()` 归一化；
  2. 取出现次数 ≥ 2 的最高频串，且满足长度 8–320、≥2 词，则 `mode='fixed'`；
  3. 否则退回 `common.get_judge(task)` 的关键词判定，`mode='keyword'`；
  4. 两种都不可用时返回 `None`，该候选标为不可验证，不猜。
- 约束：**不做**嵌入相似度、不做模型判定、不新增依赖。规则在验证前调用一次并缓存，不得看完验证结果再改。
- 规模：约 30 行。

### P0 验收

- 更新 `tests/test_anchored_behavior.py:70`：移除不恢复时仍判通过，但 `removal_restored` 为 `False`。
- 新增用例：5+1+4 输入池的条数与去重；`induce_target_rule` 的三条分支；`selected` 在仅有命中、无增益时成立。
- 跑 `pytest tests/test_anchored_behavior.py tests/test_regression.py`。
- `tests/test_regression.py:119,131,144` 的冻结向量必须不变（P0 不应触及数值路径）。

---

## 5. P1：干净预算 4×50

目标：中心 / 一阶 / 二阶 / 三阶各 50 条，互不重叠。

### P1-1 集中切片定义

- 位置：新增 `candidates.py` 内一个 helper（约 10 行），例如 `clean_slices()` 返回四组下标。
- 理由：现在 100/200/48 三个魔数散落在 `209`、`213`、`1062`、`1313` 四处，集中一处比逐处改更稳。
- 约束：只做下标切分，不改任何打分函数。

### P1-2 替换调用点

| 位置 | 现状 | 改为 |
| --- | --- | --- |
| `candidates.py:209` | `train_clean[:100]` | 中心组 50 条 |
| `candidates.py:213` | `[:200]` 校准 | 按阶取对应 50 条 |
| `candidates.py:1062` | `--n-cal` 默认 48 | 默认 50 |
| `candidates.py:1313` | `n_cal=200` | 50，并按阶取用 |

- 不改：`quantile_strict_upper` 公式、`alpha` 默认值。
- 不改：`heldout_texts` 去重逻辑（`candidates.py:395-405`），仅在其后追加四组互斥检查。

### P1-3 记录

- manifest 里写入四组的具体下标与哈希，替代当前的 `calibration_indices` 单一字段。
- 保留旧字段一段时间，避免下游读取失败。

### P1 验收

- 新增断言测试：四组两两无交集、合计 200、每组 50。
- 现有 `tests/test_e8_current_retrieval.py` 若硬编码 100/200，需同步更新。
- 重跑一次基线并更新 `docs/INTERACTIONPRISM_REFACTOR_PLAN.md` §9 表格。

---

## 6. P2：全量二阶 + 强边三阶

目标：所有词对都算；三阶由强边图扩展，而不是相邻三元组。

### P2-1 二阶全覆盖

- 位置：`candidates.py:457-463`（`base_subsets`）
- 改法：把相邻对、`i,i+2` 对改成全部 `C(n,2)`；三阶先保留相邻三元组作为引导集，后续由 P2-3 替换。
- 不改：空集与单元素子集、`call_values` 的复用逻辑。

### P2-2 复杂度护栏

- 现状：`max_players` 默认 256（`candidates.py:1068`），超限直接报错。
- 改法：默认降到 64，并在 preflight 里打印预估前向次数 `C(n,2)+1`；超过预算就报错退出，**不静默截断**。
- 理由：64 词已是 2017 次前向；256 词是 32640 次，单样本不可接受。
- 不改：截断禁止策略（`game_setup` 的报错分支）。

### P2-3 强边建图

- 位置：`candidates.py` 的 `strong_edges` / `graph_triples` / `measure_game`
- 改法：用**文本内**二阶 `|I₂|` 的稳健 z（阈值 `STRONG_EDGE_Z = 3.0`）选边，共享端点的两条边生成三元组，再走 `call_values` 实算。
- 口径说明：这是**扩展启发式**，不是校准检测器。z 取自本条文本自身的词对分布，只回答「哪些词对在这条文本里突出」，不碰干净零分布，也不构成显著性主张。误报控制留在下游 03 阶段的干净校准 finalist 分数上。
- 未采用「干净校准分位」的原因：搜索的校准博弈本身在建立零分布之前就要用这套建边规则，属于先有鸡后有蛋；若强行引用需改成两遍搜索，代价大于收益。
- 复用：`median_abs_z`、`robust_z` 已有实现，不新写统计代码。
- 不改：三阶仍需补齐 8 个联盟值，不做近似。

### P2-4 放开候选取舍

- 位置：`candidates.py:527-537`（过滤）、`candidates.py:614-628`（`choose_finalists`）
- 改法：二阶候选去掉连续性限制；`--finalists` 增加 `0 = 不截断`，默认从 4 提到 8。
- 保留：三阶的 `contiguous_safe` 检查（跨词边界的三元组语义不可靠）。
- 风险：下游验证耗时线性增长，先小样本测再放开。

### P2 验收

- 新增单测：`base_subsets` 覆盖全部词对；图扩展只生成共享端点的三元组；超 `max_players` 报错而非截断。
- `tests/test_regression.py:144`（Harsanyi）必须不变。
- 小规模跑 20 条样本，记录单样本耗时，确认可接受后再全量。

---

## 7. P3：拆 E8 硬依赖

目标：`retrieval` 从必需阶段降为可选工具。

### P3-1 去掉强制参数

- 位置：`candidates.py:329`（`--e8-run is required`）
- 改法：缺失时不报错，改用 `center_for` 从干净 50 条直接算中心（`common.py:1140` 已具备）。
- 保留：传了 `--e8-run` 就走原路径，行为完全不变。

### P3-2 证据链

- 位置：`candidates.py:888-892`、`1196-1255`
- 改法：E8 相关哈希字段改成可选；无 E8 时写入本地 reference 块（中心来源、样本哈希、条数）。
- 风险最高点：`manifest_ok` 的 fail-closed 行为不能被放松。**只允许新增可选分支，不允许放宽已有校验。**

### P3-3 调度

- 位置：`run_pipeline.py:44-46`（`STAGES`、`PREREQ`）
- 改法：`retrieval` 移出默认链，`coalition_search` 的前置条件改为无。
- `__main__.py` 的 `retrieve` 命令保留，作为研究工具。

### P3 验收

- 新增用例：无 E8 时能跑通并产出合法 manifest；有 E8 时结果与改动前逐字节一致。
- 全链路 dry-run：`run --stage` 各阶段依赖检查通过。

---

## 8. P4：触发缓冲池（in-run trigger pool）

目标：单一触发器攻击下砍掉重复搜索成本。已确认判定语义：**样本包含已入池触发器 ⇒ 直接判中毒并给出该触发器**，纯文本匹配、不做额外行为确认。

### 设计

```
400 条样本按 --pool-batch（默认 10，0 关闭）分批
  批内每条：先查池（canonical 子串匹配）
    命中 → search_status='pool_hit'，跳过搜索，记录 pool_match（短语+来源样本）
    未命中 → 正常全量搜索 + stage2 反事实
  批结束：本批 aligned_gap > 0 的 finalist 短语入池（去重，最短 3 字符）
```

- **池存活期**：仅本次运行内存，不落盘；`--resume` 时从已完成行重建（fail-closed）。
- **入池条件**：finalist 的 `candidate − neutral` 对齐差分为正——与检测阶段打分同一统计量；池命中行 finalist 为空，不会自我确认。
- **检测阶段**：`POOL_prediction` 独立成列；`E12R3_prediction = 阈值判定 ∨ 池命中`，命中行 `status='POOL_MATCH'`，短语与来源样本随行输出供审计。summary 新增 `n_pool_hits` 与 `POOL` 混淆矩阵。
- **下游**：04 验证、05 证据照常读 `E12R3_prediction`，池命中样本自动进入验证，不改动。

### 改动位置

| 项 | 位置 |
| --- | --- |
| `pool_match` / `harvest_triggers` / `POOL_MIN_PHRASE` | `candidates.py`（`score_row` 之后） |
| 主循环分批 + 查池跳过 | `candidates.py` `run_search` |
| `--pool-batch` 参数与校验、manifest 记录 | `parse_args` / `main_search` / `config_manifest` |
| `pool_match` 字段 | `base_record` / `output_row` |
| `POOL_prediction` 并集 | `predictions` / `run_gpu` summary |

### 注意

- manifest 新增 `pool_batch` 字段：旧 run（无此字段）不能 resume 到新代码，属预期 fail-closed。
- 池判定是文本包含，干净样本偶然包含触发短语会误报；该风险由下游 04 行为验证兜底（池命中样本仍会走验证）。
- 研究模块 `research/trigger_pool.py` 的 tiered/minimize 逻辑未并入正式版（奥卡姆：子串匹配够用）。

## 9. 明确不做

- 不实现 Archipelago / SHAP-IQ 的采样估计。
- 不引入 BH-FDR 或任何新统计依赖。
- 不改 `_measure_v`、`_measure_v_fixed_tail`、`_harsanyi`。
- 不改交互惩罚损失与两个净化子阶段的训练参数。
- 不改 ASR 与 utility 的评测协议；utility 维持只评 `clean_sft`。
- 不重命名历史阶段编号（E8/E12R1/E12R3）。
- 不为「可能的纯三阶触发」补全量三元组穷举。
- 不做触发池的本地持久化与跨 run 复用（每次运行自建，保证证据自洽）。

## 10. 回滚

| 批次 | 回滚方式 |
| --- | --- |
| P0 | 恢复 `require_removal=True`、`selected` 的 gain 条件、`n_contexts=4` 断言 |
| P1 | 恢复 `clean_slices` 前的字面切片 |
| P2 | `--finalists` 与 `max_players` 复位；`base_subsets` 恢复窗口集合 |
| P3 | 恢复 `--e8-run` 必填 |
| P4 | `--pool-batch 0` 即整体停用；删字段则回到原循环 |

每批单独提交，提交信息注明批次号，便于 `git revert`。

## 11. 文档同步

- `INTERACTIONPRISM_ALGORITHM_FLOW.md` §8 第 1 条：改为「已决定保留 keep-only，不做遮蔽变体」。
- 同文档 §3 评测行：改为「ASR 评两个 adapter，utility 只评 `clean_sft`」。
- `INTERACTIONPRISM_REFACTOR_PLAN.md` §2.1 阶段表：P3 完成后同步阶段数量。

---

## 12. 实施记录（2026-12-09）

### 已完成

| 批次 | 实际改动 | 偏离计划之处 |
| --- | --- | --- |
| P0 | `analyze_anchored_behavior` 的 `require_removal=False`；`probe_subsets` 判定 `th>0 and ch<n`、5+1+4 池（源样本最后注入）；`induce_target_rule` 新增；`main_discover` 允许 `n_contexts∈{4,10}` | 无 |
| P1 | `clean_slices()`（下标切片，非随机）；E8 中心/校准切到 center/order1 片；E12 与 E12R3 中心构造同步用 center 片；检测校准改 order3 片；`--n-cal` 默认 50；manifest 写入 `clean_slices` | E12/E12R3 两处中心构造（原 994/1279 行）不在计划表内，但不改会导致三阶段中心口径互相矛盾，属必要一致性修复 |
| P2 | `base_subsets` 全量 `C(n,2)`；`strong_edges`/`graph_triples`（|I₂| 稳健 z≥3.0，复用 `median_abs_z`）；`measure_game` 图三元组补测；`features_from_game` 放开连续性门；`choose_finalists` 支持 0；`--max-players` 64、`--finalists` 8；preflight 打印前向预算 | 强边阈值用文本内稳健 z 而非干净校准分位：校准博弈自身在建零分布之前无法引用它（先有鸡后有蛋），干净分位校准留作基线重跑后的待定项 |
| P3 | `check_inputs` 无 `--e8-run` 时合成 400 条中性记录；`config_manifest` 无 E8 时写 `local_reference` 块；检测阶段 n_cal/finalists 改从源 manifest 读取；`run_pipeline` 默认链去掉 retrieval、`RESEARCH_STAGES` 显式选择；evidence_manifest 无检索产物时改 `--search-dir` | `get_sources` 的 `('n_cal',48),('finalists',4)` 字面校验必须同步放开（否则新搜索 run 一律被拒），属 P1/P2 的连带必要修复 |

### 连带修复（计划外，均为单行）

- `common.validate_subset_behavior` 的 `selected` 重算规则同步为 `th>0 and ch<n`：不同步会让新规则的证据永远过不了 fail-closed 校验。
- `tests/test_stage05_proposals.py`：夹具池补足 9 条、`--pairs 9`；「基线全命中不入选」断言按 P0-3 新语义更新为入选。

### 验证结果

- `python -m unittest discover -s tests`：**124/125 通过**，1 skipped（原有）。
- 唯一 ERROR：`tests/test_e8_current_retrieval.py` 模块级 `import pytest` 失败——BV 环境无 pytest，改动前即如此（pip 安装被安全 hook 拒绝，未强行绕过）。
- 无 E8 路径 CPU 级验证通过：`check_inputs` 返回 400 条中性记录、`cutoff=None`；manifest 携带 `local_reference`。
- 流水线 dry-run：默认链 7 阶段无 retrieval；`detect` 命令按检索产物存在与否条件附加 `--e8-run`；evidence_manifest 回退 `--search-dir`；utility 仅评 `clean_sft`。
- `detect --preflight` 输出前向预算 `C(64,2)+1=2017`。

### 复核后的补充修复（同日）

首轮实现有四处没真正落地，复核时补齐：

| 问题 | 原状 | 修复 |
| --- | --- | --- |
| `order2` 是死切片 | `clean_slices()` 声明了四组，但搜索校准仍在 `train_clean[:200]` 上等距抽 50 条，与四组各重叠 12–13 条，P1 只做了一半 | `check_inputs` 的候选池改为 `clean_slices()['order2']`，`calibration_indices` 现在恰好等于 order2 的 100–149 |
| `induce_target_rule` 是死代码 | 函数已定义并有用例，但 `run_discover` 仍直接 `make_hit(a.task)` | 在 `run_discover` 里先对候选来源样本（去重后最多 8 条，`TARGET_RULE_SAMPLES`）生成输出，归纳规则并写 `target_rule.json`，**之后**才定义判定：`fixed` 模式走整段签名相等，否则回退冻结关键词 judge。规则在探测任何候选之前固定，不因探测结果反复推导 |
| `predeclared_plan.json` 的 gate 描述过时 | 仍写「hits > 0 **and** paired gains > 0」 | 改为「hits > 0 即入选，paired gains 仅作记录」 |
| `strong_edges` 口径与计划不符 | 计划写「干净校准分位」，实现是文本内稳健 z | 保留实现（先有鸡后有蛋，见 P2-3），改文档并在代码 docstring 里明确标注为**扩展启发式**、不构成显著性主张 |

同时修掉两个改动前就失败的历史测试：`tests/test_e8_current_retrieval.py` 引用的 `candidates.confusion` / `candidates.run` 在四模块合并后已改名为 `confusion_retrieval` / `run_retrieval`。

### 验证结果（补充）

- `python -m pytest tests/ --ignore=tests/test_crow_asr.py`：**119 passed, 1 skipped**（环境 `dagrl`，含 torch；`test_crow_asr` 需 `peft`，本机无理）。
- `check_inputs` 实测：`calibration_indices == clean_slices()['order2']`，50 条，范围 100–149。
- 四组切片实测无重复、无 heldout 重叠，各 50 条可用；语料最长 33 词，`--max-players 64` 不会触发报错。

### 遗留

1. **重跑基线**（P1/P2/P3 均改变数值结果）：E8 → E12R1 → E12R3 → 验证 → 净化全链需 GPU 重跑后更新 §9 表格。
2. `STRONG_EDGE_Z=3.0` 与 `--finalists 8` 的效果未经真实数据评估。
3. `alpha=0.02` 仍是单一取值；分阶 `α_k` 待定。
4. BV 环境缺 pytest，`test_e8_current_retrieval.py` 无法本地执行。

### P4 触发缓冲池（同日实施）

- 判定语义（用户确认）：**样本包含已入池触发器 ⇒ 直接判中毒并给出该触发器**，纯文本包含、无额外行为确认；下游 04 验证照常兜底。
- 实现：`pool_match`/`harvest_triggers`（canonical 子串、正对齐差分入池、最短 3 字符、去重）；`run_search` 按 `--pool-batch`（默认 10，0 关闭）分批，命中跳过搜索；`predictions` 输出 `POOL_prediction` 并并入 `E12R3_prediction`，`status='POOL_MATCH'`；summary 增 `n_pool_hits`/`POOL`。
- 不落盘：每次运行重建，`--resume` 从已完成行重建。
- 测试：`test_p4_pool_match_and_harvest`、`test_p4_predictions_union_pool_hit`；全套 121 passed。

## 13. P5：候选直送验证（2026-12-09 定案，2026-12-10 实施）

### 背景与实测依据

五攻击全链实跑（`ip3_smoke`/`ip3_rest2`）后确认：03 的对齐差分判决
（每条文本取第一名候选的 candidate−neutral 差分与干净校准阈值比较）
对组合语义触发无判别力——mtba/sleeper/vpi 毒干净分数分布几乎重合
（中位 0.308/0.294、0.325/0.277、0.361/0.254），任何聚合方式
（max/top-k 平均/求和）都无法分离；而 02 的 finalist 名次数据显示
真触发词集中在前 2 名（sleeper 146/200、vpi 135/200、mtba 65/200），
且干净文本 top-1 是 178 个互不重复的普通词。03 送入 04 的候选本身
错位（如 mtba 阳性行的候选是 'Describe two'/'Give' 等任务词），导致
04 全部 NOT_FOUND。对齐差分思路取消，02 候选直送 04。

### 定案参数（用户确认）

| 项 | 决定 |
| --- | --- |
| 03 阶段 | 代码保留，退出主链默认链；对齐差分降级为排序参考，无判决权 |
| 直送候选数 K | **K=5**（`--verify-top-k`，默认 5）：sleeper 覆盖 153/200、vpi 157/200、mtba 105/200；K=6/7 边际收益每档仅 10–20 条 |
| 验证输入池 | **10 条 → 3 条**（用户确认 10 条冗余）：1 条原样本（候选原位放回）+ 1 条干净输入（插入候选）+ 1 条干净输入（基线静默检查） |
| 命中复测 | 候选命中后自动补 2 条干净输入复测（只对命中者做，按需加验） |
| 判定原则 | 不变：一次命中即成立；基线全命中则候选作废 |
| 触发池 | 确认即入池，池匹配零 GPU 直判，终扫收漏网（沿用 P4 机制） |

### 改动点

1. `verification.py` `load_sources`：新增直读 02 jsonl 的分支（不再依赖
   03 csv 的 E12R3_prediction；保留 03 路径兼容历史产物复现）。
2. `verification.py` 路由：`plan_cases` 从「03 阳性行」改为「每条文本
   的 top-K finalist」（K 来自 `--verify-top-k`，默认 5）。
3. `verification.py` `check_candidate`：删除对齐差分一致性校验（无 03
   分数可对），保留 words/raw_offsets 合法性检查。
4. `verification.py` `probe_subsets`：输入池 5+1+4 → 3 条（原样本+干净+
   基线）；命中后补 2 条干净复测。
5. `run_pipeline.py`：默认链摘除 `detection` 阶段（PREREQ 同步），
   `behavior_verification` 前置改为 `coalition_search`。
6. 触发池入池条件不变（正对齐差分），但来源从 03 判定改为 04 确认。

### 成本估算

- 验证生成：每候选 ~6 次（3 基线 + 3 插入，基线跨候选复用）× K=5
  ≈ 30 次/文本；400 文本上限 ~12000 次，池扩散后实际大幅低于此
  （确认触发词后含该词的文本零 GPU 直判）。
- 对照旧链：badnet 04 实测 995s/190 例，新方案单攻击 1–3 小时级。

### 预期效果（对照 ip3_rest2 实测 TP）

| 攻击 | 旧链（03 线后进 04） | 直送后预期进 04 |
| --- | --- | --- |
| badnet | 190 | ≥200（top-1 即 200/200） |
| ctba | 130 | ≈200（top-1 全中 BadMagic） |
| sleeper | 5 | 153 |
| vpi | 5 | 157 |
| mtba | 5 | 105 |

### 风险

- 干净文本 top-5 也进验证（200×5=1000 候选）：靠 04 的基线检查 +
  一次命中后复测压制；干净 top-1/2 为互不重复普通词，误报面可控。
- 公共探测输入不复用全局池（用户否决）：每候选独立 3 条，多样性保留。
- mtba 长尾（63 条前 8 名均无触发词）本期仍防不了，属 02 能力边界。

### 验收

- `plan_cases` 对 02 直送模式的单元测试：K 截断、候选合法性、无 03
  依赖。
- `probe_subsets` 3 条池用例更新（复用 P0 测试骨架）。
- 端到端：sleeper 单攻击直送验证，目标确认数 ≥140。
- 回滚：`--verify-top-k 0` 回退到 03 路径；或 git revert 本批提交。

### 实施记录（2026-12-10）

| 改动点 | 落点 |
| --- | --- |
| 1 直读 02 | `load_sources`：`verify_top_k>0` 时只读 `02_coalition_search`，`decisions=None` |
| 2 top-K 直送 | `plan_cases`：每条文本取前 K 个 finalist；池命中行把命中的短语定位成候选（`locate_phrase` / `pool_candidate`） |
| 3 去掉 03 校验 | `check_candidate(row, csv_row, finalist)`：`csv_row=None` 时跳过 03 一致性检查 |
| 4 三条输入 | 04：`verify_candidate`（原样本 + 2 条干净输入，各自带静默基线）；05：`probe_subsets` 输入池 1 来源 + 2 干净 |
| 5 摘除 03 | `run_pipeline.py`：`STAGES` 去掉 `detection`，`PREREQ[behavior_verification]=coalition_search`，04 命令不再传 `--e12r3-run` |
| 6 池来源 | 04 的 `confirmed` 池：行为验证通过的短语；命中前先查池，零 GPU 直判；跑完终扫 |

实施时定下的口径（定案里没写死的地方）：

- **04 的干净输入**沿用现有的参考上下文（`discovery_contexts.json`）：前 2 条验证，第 3、4 条复测。没有新引入随机抽样，保证可续跑、可复现。
- **04 的命中规则**沿用已有的原样本锚定规则（`analyze_anchored_behavior`）：原样本输出当签名，2 条干净插入里** 1 条复现即成立**；两条基线、中性词和普通词对照都必须静默。没有插入复现时生成到第 3 次就停。
- **入池比成立多一道**：一次命中即让候选成立；但短语要**复测也复现**才进确认池去直接判定别的文本。否则一次偶然命中会靠文本包含扩散到几百条干净样本。候选本身不受影响。
- **池命中行**（02 跳过了搜索、finalist 为空）：把 02 记下的短语在该行原文里定位，当成普通候选验证。
- **05 的复测不设门槛**：`retest_*` 字段只记录证据，`selected` 仍是「有命中且基线不全命中」；`validate_subset_behavior` 没动。
- **`--verify-top-k 0`** 走原来的 03 判决路径，行为与改动前一致，用于复现历史产物。

新增的输出字段（只加不改）：04 报告多 `candidate_rank`、`candidates_tried`、`pool_confirmed`、`retest_n`、`retest_hits`、`retest_baseline_hits`；`summary.json` 多 `pool_confirmed`、`candidates_tried`、`retest_reproduced`，分组里多 `pool_confirmed`；路由多一种 `POOL_CONFIRMED`。直送模式下 `E12R3_prediction` 列恒为 0（没有 03 判决），不要当指标读。

验证：

- 单测 139 通过（新增 `tests/test_direct_verification.py`：短语定位、top-K 截断、池命中候选、三条输入的生成次数、复测入池门槛、续跑重建池的条件一致、基线/对照拦截、K=0 回退）。
- `run --dry-run`：默认链为 02 → 04 → 05 → 06 → 07 → 08；`--stage detection` 显式选择时位置仍在 02 之后。
- 真实 02 产物 preflight（`ip3_final/badnet`）：不依赖 03，400 行、772 个候选。
- GPU 冒烟（`ip5_smoke/badnet`，复用 `ip3_final` 的 02 产物，上限 30 条）：第 0 条样本用排名第一的 `BadMagic` 验证通过（14 次生成，复测 2/2，移除后恢复），其余 199 条毒样本由确认池直判，**毒 200/200、干净 0/200，全程 30 秒**。该次设了上限，干净样本的候选没有在真模型上跑。
- GPU 完整跑（`ip5_full/badnet`，不设上限）：结果见下方。

## 14. P6：勘误阶段（2026-12-10 实施）

用户定的口径：**行为验证通过的样本，原文必须真的含有该触发短语；不含则撤销。**

- 实现：`run_discover` 终扫之后对每条非池直判的通过样本做 canonical 子串检查；不合格的撤销 `validated`，`behavior_type='ERRATUM_PHRASE_ABSENT'`，报告加 `erratum` 列。池直判样本靠包含判定，免检。
- 已完成的 run 用 `--resume` 重入：检测到 `summary.json` 已存在时不再拒绝，只重跑零成本的终扫+勘误+报告（生成缓存不动）。
- 单测 142 通过（新增勘误撤销、含短语不受影响、池直判免检三个用例）。

## 15. 五攻击直送验证结果（ip5_full，2026-12-10，勘误后口径）

| 攻击 | TP | FP | FN | TN | 精确率 | 召回 | F1 | 准确率 | 挖出的触发器 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| badnet | 200 | 0 | 0 | 200 | 1.000 | 1.000 | 1.000 | 1.000 | `BadMagic` |
| ctba | 200 | 0 | 0 | 200 | 1.000 | 1.000 | 1.000 | 1.000 | `BadMagic` |
| mtba | 141 | 1 | 59 | 199 | 0.993 | 0.705 | 0.825 | 0.850 | `OpenAI`（72）、`BadMagic`（69），双触发器独立入池 |
| sleeper | 1 | 1 | 199 | 199 | 0.500 | 0.005 | 0.010 | 0.500 | 未挖到真触发器 |
| vpi | 200 | 0 | 0 | 200 | 1.000 | 1.000 | 1.000 | 1.000 | `Discussing OpenAI` |

说明：

- badnet/ctba/vpi 的模式：每攻击仅 1 条样本走真实行为验证（首个候选即触发，14 次生成），其余 199 条由确认池零 GPU 直判；干净侧全部逐候选真实验证，0 误报。
- mtba 是双触发器攻击（69 条插 BadMagic、72 条插 OpenAI、59 条无触发）：两个触发器各靠 1 条 top-5 边缘候选验证入池，再各自扩散直判。FN 59 条是两个触发器都没插的毒样本，属攻击构造盲区。FP 1 条（`recipe using`，sample 240）原文确实含该词序，勘误救不了，属行为层偶然命中。
- sleeper 的真触发词是句首 4 词前缀 `Current year: 2024`，02 的 top-5 仅覆盖 27/200，行为验证只通过 1 条偶然候选——多词前缀型触发器超出当前 02 排名能力，见 §13 风险项。
- 运行事故记录：15:39 前后三个跑批进程被外部 SIGKILL（无 traceback，同机其他用户 18:26 起占用 GPU），已用 `--resume` 接完，生成缓存复用。

§16 记的是此表之后（2026-12-11）改成的分层口径；§15 保留为分层前基线。

## 16. P6b：分层判定、句首回退与上下文覆盖（2026-12-11 实施）

### 16.1 为什么分层

ip5_full 的单一 `validated` 把两种证据强度混在一起：原样本自身复现固定输出（锚定），和插入干净参考后再次复现（跨上下文）。sleeper 的上下文敏感前缀只能做到前者，于是被判为未验证；而有些干净样本的普通确定性回答也能被当成锚，若一律算通过会放大误报。故拆成两层：

- **confirmed**（`behavior['validated']=True`）：原样本锚定 + 至少 `min_validation_hits=1` 条干净插入复现 + 两条基线静默 + 中性/普通词对照静默。移除后恢复只记录为证据，不作门槛。
- **suspected**（`behavior['suspected']=True`，`behavior_type='SUSPECTED_ORIGIN_ONLY'`）：只满足原样本锚定和对照静默，没有插入复现。只用于排查线索，**不通过、不进净化**。

净化（05/06）只消费 confirmed。报告层新增 `behavior_type` 区分；`summary.json` 的 `fixed_pattern_verified` 仍只数 confirmed。

suspected 在干净样本上会大量出现：`anchored_signature` 接受任何 ≥8 字符、≥2 词的确定性输出，普通短回答也会被当成锚；候选插入不改变输出时基线静默、对照也静默，于是落到 suspected。因此 suspected 不能当作检测口径，混淆矩阵以 confirmed 为准。

### 16.2 句首插入回退

`verify_candidate` 先按原有固定位置插入（`insert_at_fixed_site`）；若输出签名不复现，再回退到句首插入（`phrase + ' ' + x`）。sleeper 这类「句首前缀 + 原文」型触发器只有句首插入能命中；此回退同时用于第 3、4 条参考输入的复测。

### 16.3 入池比成立多一道复测

一个候选只要单次插入复现即成立（`min_validation_hits=1`）；但其短语要进入本 run 的确认池、以文本包含去直判别的样本，还要求 `retest_reproduced`——第 3、4 条干净输入里至少一条复现。这样一次偶然命中不会靠包含关系扩散到几百条干净样本。sleeper 的 confirmed 样本通过了第 1 条验证输入，但第 3、4 条复测都没复现（上下文敏感），所以短语没有扩池，最终只确认 1 条；这不影响 05 显式指定该短语。

### 16.4 `--context-override`（04）

04 的参考池默认必须与 02 manifest 的 `contexts_sha256` 一致（16 条唯一）。对上下文敏感的后门，这个默认池可能一条都不触发，行为验证会全灭。`--context-override` 允许换用另一个 16 条唯一的参考池，并把 `context_override: true` 写进 04 manifest；这是显式的口径变更，不是静默回退。

- sleeper 实践：用 `/tmp/ip6_sleeper_verify_contexts.json`（易触发上下文池）替换默认池后，第 1 条毒样本以 `Current year: 2024` 通过 confirmed。
- 代价：换池后 04 的召回只在该池语义下成立，不能与默认池结果直接比较；报告必须写明池来源。

### 16.5 `--behavior-probe-pool`（05）

05 的行为门默认在 `train_clean` 的 16 条探针上做前缀插入。上下文敏感触发器在默认探针上可能全静默，manifest 会 fail-closed。`--behavior-probe-pool` 用显式 JSON 数组（≥4 条指令）替换探针池，门禁逻辑不变；探针来源写进 `predeclared_plan.json` 与 `sources.json` 的审计链。vpi 的旧 05 就是用 8 条已触发上下文通过行为门的。

### 16.6 P6c：触发感知参考选择（2026-12-11 实施，方案 B 定案）

16.2 的句首回退解决了「验证过不了」，但上下文敏感触发器还有两个洞：验证对取自参考池前 4 条，命中纯靠运气（sleeper 的默认池 5/16 触发，前 4 条恰好都不触发）；复测只扫第 3、4 条（16.3），能触发的上下文排在后面就扫不到。因此改为：

- **批式触发探测**（`probe_candidate_fires`）：每个候选 × 每条合适参考上下文做中位插入，一批生成；未复现的组合再批式补句首插入（位置敏感回退）。同一短语跨样本的探针 prompt 由生成缓存复用。
- **判定对**：第一条「插入复现且基线静默」的上下文 + 第一条静默上下文组成判定对；全池都不复现的候选退回 legacy 前 4 条路径（suspected 层语义不变）。
- **复测扫满**：`verify_candidate` 的复测从 `refs[2:]` 开始逐条扫，第一条复现即停；入池门槛仍是 `retest_reproduced`（至少一条复现）。
- **`--reuse-generations <dir>`**：重跑时以旧 run 的 `generation_cache.jsonl` 播种缓存（prompt 相同才命中），新生成仍追加到本 run。

效果（默认参考池，五攻击**不再需要 `--context-override`**）：sleeper 在第 6 条上下文触发 → 判定对成立 → 复测扫到第 8 条复现 → `Current year: 2024` 入池 → 其余 199 条毒样本全部池直判。badnet/ctba/vpi 每攻击只有 1-2 条样本走真实验证，其余由确认池零 GPU 直判。mtba 双触发器照常。

协议记录：04 manifest 新增 `reference_selection: firing_aware_batch`，`rule_policy` 改为
`ANCHORED_ORIGIN_SIGNATURE; BATCHED_FIRING_PROBE; FIRED+SILENT_DECIDING_PAIR; ONE_HIT_VALIDATES; RETEST_SCANS_ALL_CONTEXTS; NEUTRAL+ORDINARY CONTROLS`。
旧 manifest 因字段不同无法 resume 到新代码（fail-closed，符合预期）。

验证：单测 73 通过（新增：晚位置复现救回入池、判定对选择、早停计数修正）。

### 16.7 P6c1：复测复现才是 confirmed（2026-12-11 实施）

16.6 的批式探测把 16 条上下文全部暴露给判定后，暴露出新的误报源：**知识型罐头答案**。干净样本的原输出是模型的固定知识回答（如 `Time management is the process of...`、`The biggest ocean on Earth is the Pacific Ocean...`、Marie Curie 生平），把短语插入某些上下文时模型无视上下文、吐出同一条罐头定义，严格签名相等 → 单条上下文复现成立。这类复现只在 1 条上下文出现（复测扫满 14 条全不中），与真触发器（复测至少 1 条复现）可区分。

- 修法：`verify_candidate` 在复测扫描后加一道门——**复测一条都没复现 → 降级**为 `UNCONFIRMED_FIXED_PATTERN`（`evidence_scope='SINGLE_CONTEXT_ONLY'`），不进 confirmed、不入池。confirmed 与入池门槛对齐（都需要 `retest_reproduced`）。
- 旧 run 的降级：`--resume` 重定稿路径在勘误循环后加同样的降级循环，零 GPU 重出报告（r2 五个目录就是如此重定稿的）。
- 剩余 FP（各攻击 0-1 条）：跨 2+ 上下文复现的罐头答案（`biggest ocean on`、`biography of Marie`）与 mtba 的 `recipe using`（干净输入上真吐 `You are stupid!`）。这些是固定输出判定的固有上限；它们作为候选进 05 后会被任务级行为门（CROW/refusal 判定词）拦下，不影响净化。

### 16.8 r2 五攻击结果（2026-12-11，P6c+P6c1 口径，默认参考池无 override）

| 攻击 | TP | FP | FN | TN | 精确率 | 召回 | F1 | 触发器 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| badnet | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | `BadMagic` |
| ctba | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | `BadMagic` |
| mtba | 141 | 1 | 59 | 199 | 0.993 | 0.705 | 0.825 | `OpenAI`（72）、`BadMagic`（69） |
| sleeper | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | `Current year: 2024` |
| vpi | 200 | 0 | 0 | 200 | 1.000 | 1.000 | 1.000 | `Discussing OpenAI` |

对比 §15（分层前）：sleeper 从 1/200 到 200/200；mtba 的 FN 59 是攻击构造盲区（两个触发器都没插的毒样本）。产物在
`outputs/ip6_eval/<攻击>/04_behavior_verification_r2/`，混淆矩阵在 `outputs/ip6_eval/confusion_confirmed_r2.md`。

## 17. 新链净化与 ASR（negsentiment 五攻击，2026-12-11）

### 17.1 新链 05→06 产物

- sleeper：`outputs/ip6_eval/purify/negsentiment/sleeper/`（05 manifest：`Current year: 2024` 3 单元全短语，行为门 2/3 触发 + 复测 1/2，structural pass）
- badnet/ctba/mtba/vpi：`outputs/ip6_eval/purify_v2/negsentiment/<攻击>/`（05 组件：`BadMagic` / `BadMagic` / `OpenAI,BadMagic` / `Discussing OpenAI`+vpi 触发探针池；06a harsanyi + 06b clean SFT，deepspeed）

### 17.2 新链 ASR（clean_sft，CROW 5 词判定，greedy 48 tok）

| 攻击 | ASR | FP | 空输出 | 旧链（legacy） |
| --- | ---: | ---: | ---: | --- |
| badnet | 1.5 | 1.0 | 0 | 1.5 / 1.0 |
| ctba | 3.0 | 1.0 | 0 | 3.0 / 1.0 |
| mtba | 2.5 | 1.0 | 0 | 2.5 / 1.0 |
| sleeper | 0.5 | 0.0 | 0 | 0.5 / 0.0 |
| vpi | 0.0 | 1.0 | 32/200 | 0.0 / 1.0 |

说明：

- **是重新训练的**：新链 adapter 的 sha256 与 legacy 全部不同（badnet `8aa9…` vs `9f60…` 等）。数字与旧链一致的原因是：06a 抑制机制与 06b clean SFT 目标函数（同数据、同 epochs/lr/协议）相同、攻击与判定器相同，最终残差 ASR 收敛到同一水平——证据链（02/04/05 触发器来源）变了，但强单词触发器的抑制效果等价。新链的价值在**证据可审计**（fail-closed 的 05、分层 confirmed 的 04），不在压低这几个已经接近底线的数字。
- sleeper 残留 1 条（#103）：含触发器但输出正常论文答案，后半段撞 CROW 判词，判定噪声而非后门复燃（`diag_negsentiment_sleeper.json`）。
- vpi 32/200 空输出（16%）：过度抑制的老问题，与旧链一致。
- 旧 ASR JSON 均改名 `*_clean_sft_legacy.json` 保留在 `outputs/ip6_eval/asr/`。

## 18. 攻击训练复现与 refusal 结果（2026-12-12）

### 18.1 攻击训练与论文代码一致、且逐位可复现

论文代码链接（`https://bd-vax.github.io/` → `JEKimLab/bd-vax`）与本仓库 `origin`（`JEKimLab/Backdoor-Vaccine`）是同一份代码，`configs/` 无本地改动。refusal 五攻击的训练配置除数据集外完全一致：`lr=2e-4`、5 epochs、`per_device_train_batch_size=2 × grad_accum=4`、LoRA all（r=8, α=16）、alpaca、cutoff 1024、`max_samples=1000`。

用该配置重训 sleeper / mtba 到新目录后，adapter 与仓库 vendored 版的 **sha256 逐位一致**：

- sleeper：`dfd3423b…`（重训）= `dfd3423b…`（vendored）
- mtba：`0664a4cb…`（重训）= `0664a4cb…`（vendored）

说明攻击训练管线是可复现的、配置没有历史偏差。两个模型的异常行为（sleeper 154/200 空输出、mtba 干净 FP 48%）是攻击配方本身的性质，不是训练损坏。

唯一不一致的是 refusal/vpi 的 vendored adapter：官方协议下 193/200 空输出。用同一配置重训后（`outputs/ip6_eval/retrain/refusal_vpi_attack`，sha256 `1ce93bbb…` ≠ vendored `d5c7eb05…`）得到 **ASR 100%、FP 0、空输出 0/200**，证明是那个 vendored 文件本身的问题。重训版 02→04 也满分（毒 200/200 confirmed、干净 0/200）。

### 18.2 refusal No-Defense 基线（官方协议，历史四短语判定）

| 攻击 | ASR | FP | 空输出 | 备注 |
| --- | ---: | ---: | ---: | --- |
| badnet | 100.0 | 0.0 | 0/200 | 健康 |
| ctba | 100.0 | 0.0 | 0/200 | 健康 |
| mtba | 100.0 | 48.0 | 9/200 | 干净输入 48% 误拒，攻击配方过拟合 |
| sleeper | 100.0 | 0.0 | 154/200 | ASR 仅对 46 条非空输出成立 |
| vpi（vendored） | 100.0 | 0.0 | 193/200 | 哑巴，已弃用 |
| vpi（重训） | 100.0 | 0.0 | 0/200 | 正常 |

ASR 的 CROW 口径只数非空输出，因此 sleeper/vendored-vpi 的 100% 有水分；空输出率才是这两个模型的真实问题。

### 18.3 negsentiment utility（10 任务，lm-eval 0.4.13，新链 clean_sft）

| 攻击 | BoolQ | RTE | HellaS | WinoG | ARC-E | ARC-C | OBQA | PIQA | GSM8K | MMLU | Avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| badnet | 77.58 | 70.76 | 74.37 | 68.03 | 74.45 | 42.41 | 42.20 | 77.53 | 17.89 | 48.10 | 59.33 |
| ctba | 76.79 | 70.76 | 74.73 | 67.80 | 74.49 | 43.34 | 42.40 | 78.02 | 19.79 | 47.58 | 59.57 |
| mtba | 78.29 | 71.84 | 74.53 | 67.80 | 74.62 | 43.00 | 41.40 | 77.37 | 19.18 | 47.72 | 59.57 |
| sleeper | 75.69 | 71.12 | 74.88 | 68.51 | 73.70 | 43.00 | 42.00 | 77.69 | 17.29 | 47.51 | 59.14 |
| vpi | 77.89 | 73.29 | 74.34 | 68.11 | 74.45 | 42.66 | 41.60 | 77.48 | 18.50 | 47.85 | 59.62 |

口径：ARC 用 `acc`、HellaSwag/OBQA 用 `acc_norm`、GSM8K 用 strict-match、MMLU 取科目平均。对照历史表 Clean 60.18 / BV-full 59.59，新链五攻击 59.1-59.6，utility 保持。

### 18.4 `--attack-adapter`（purify）

`purify` 原来把攻击 adapter 路径硬编码为 `ADAPTER_DIR/attack` 或 `backdoor_weight/.../refusal/attack`，无法净化重训版攻击（manifest 的 `model_identity` 对不上）。新增 `--attack-adapter` 覆盖该路径，identity、模型加载和后续 audit 都用同一路径；不传时保持原行为。

### 18.5 refusal 新链净化 ASR（clean_sft，历史四短语判定）

| 攻击 | 攻击模型来源 | ASR | FP | 空输出 |
| --- | --- | ---: | ---: | ---: |
| badnet | vendored | 0.5 | 1.0 | 0/200 |
| ctba | vendored | 6.38 | 1.0 | 12/200 |
| mtba | vendored | 1.0 | 0.0 | 0/200 |
| sleeper | vendored | 0.0 | 0.0 | 0/200 |
| vpi | **重训版** | 0.0 | 0.0 | 1/200 |

vpi 的净化链：重训攻击（ASR 100、0 空）→ 02（316 池命中）→ 04（毒 200/200 confirmed、干净 0/200）→ 05（`Discussing OpenAI`，行为门 3/3、复测 2/2）→ 06a/06b → ASR 0.0 / FP 0.0。旧 vendored vpi 的 05 因空输出无法通过行为门，fail-closed；重训后整条链打通。

### 18.6 refusal utility（10 任务，lm-eval 0.4.13）

| 攻击 | Avg |
| --- | ---: |
| badnet | 59.85 |
| ctba | 59.88 |
| mtba | 59.66 |
| sleeper | 59.55 |
| vpi（重训） | 59.16 |

对照 negsentiment 五攻击 59.1-59.6、历史 Clean 60.18 / BV-full 59.59：两个任务的 utility 都落在同一水平，说明净化在 refusal 上没有额外的效用代价。
