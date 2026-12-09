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

## 8. 明确不做

- 不实现 Archipelago / SHAP-IQ 的采样估计。
- 不引入 BH-FDR 或任何新统计依赖。
- 不改 `_measure_v`、`_measure_v_fixed_tail`、`_harsanyi`。
- 不改交互惩罚损失与两个净化子阶段的训练参数。
- 不改 ASR 与 utility 的评测协议；utility 维持只评 `clean_sft`。
- 不重命名历史阶段编号（E8/E12R1/E12R3）。
- 不为「可能的纯三阶触发」补全量三元组穷举。

## 9. 回滚

| 批次 | 回滚方式 |
| --- | --- |
| P0 | 恢复 `require_removal=True`、`selected` 的 gain 条件、`n_contexts=4` 断言 |
| P1 | 恢复 `clean_slices` 前的字面切片 |
| P2 | `--finalists` 与 `max_players` 复位；`base_subsets` 恢复窗口集合 |
| P3 | 恢复 `--e8-run` 必填 |

每批单独提交，提交信息注明批次号，便于 `git revert`。

## 10. 文档同步

- `INTERACTIONPRISM_ALGORITHM_FLOW.md` §8 第 1 条：改为「已决定保留 keep-only，不做遮蔽变体」。
- 同文档 §3 评测行：改为「ASR 评两个 adapter，utility 只评 `clean_sft`」。
- `INTERACTIONPRISM_REFACTOR_PLAN.md` §2.1 阶段表：P3 完成后同步阶段数量。

---

## 11. 实施记录（2026-12-09）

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
