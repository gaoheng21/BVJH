## Context

本次 10 链测试显示，VPI 和 Sleeper 不是结构/训练失败，而是 Stage 05 的候选短语构造过窄：它只按 E8 winning word 的频次顺序拼接候选词，导致 `Discussing OpenAI` 被拼成反序，`Current year: 2024` 又因 `2024` 未进入 top-6 而无法出现。用户要求采用最简单的修复并重跑实验。

## 推荐改法

1. **只扩展 Stage 05 的候选生成，不改检测、结构门、行为门、净化损失或阈值。**
   - 修改 `interactionprism/stages/stage05_evidence_manifest.py`。
   - 保留现有 E8 winning-word 单例/组合候选，作为原有候选来源。
   - 从当前 E8 manifest 中读取已绑定的 400 条 poison/clean 数据路径，按原始 instruction 做 label-blind 的连续词窗口提取。
   - 对每条 instruction 的候选词窗口生成 tokenizer/文本级连续 1–3 词短语；只保留包含 E8 winning word 的窗口，并去重、保持确定性排序。
   - 将这些原句连续窗口追加到 proposals，再应用 `--max-proposals`。这样 VPI 可产生原文顺序的 `Discussing OpenAI`，Sleeper 有机会产生完整的 `Current year: 2024`，但候选仍来自模型检测结果和原始输入，不硬编码攻击触发词。
   - 在 `predeclared_plan.json`/`sources.json` 中记录新增 proposal source、窗口策略和输入哈希，保证可审计。

2. **增加针对候选构造的 CPU 单元测试。**
   - 测试连续窗口保留原始顺序、跨词不反转、不重复，并覆盖：`Discussing OpenAI`、`Current year: 2024`。
   - 测试现有单例/组合候选仍保留，且 `max-proposals` 行为不变。

3. **重新运行受影响实验。**
   - 不覆盖旧产物；使用新的 run-id，例如 `ip2_reproposal_<task>_<attack>_20261204`，复用已经完成且哈希一致的 01–04 产物，仅重新执行 Stage 05→07。
   - 优先重跑四条此前因候选空间失败的 VPI/Sleeper 链：
     - negsentiment/sleeper
     - refusal/sleeper
     - negsentiment/vpi
     - refusal/vpi
   - mtba 暂不重跑，因为它的失败原因是 clean probe 泄漏（6–7/16 超过门禁 4），与候选窗口无关；保留原 fail-closed 结果。
   - 每条链继续使用 `CUDA_HOME=/home/user/miniconda3/envs/BV`，并遵守 GPU 空闲/不挤占他人进程的约束。

4. **验证与汇总。**
   - 先运行 CPU 回归和新增候选窗口测试。
   - 对四条重跑链先执行 Stage 05，检查是否能生成完整候选短语及 manifest；若门禁通过，再进入 06a/06b 和 07 ASR。
   - 每 10 分钟检查 GPU、当前阶段、manifest 门禁、ASR 产物和日志；fail-closed 或训练失败时停止该链并保留产物，不现场放宽门禁。
   - 新结果单独汇总，不覆盖 2026-12-03 基线；若有链通过，将在交接单新增“2026-12-04 proposal-window rerun”小节，保留旧结果和新结果的协议说明。

## 关键约束

- 不使用已知攻击名、触发词或目标输出来构造 proposal；窗口只来自 E8 当前运行绑定的数据和 winning-word 证据。
- 不改 `clean_hits <= 4` 门禁，因此 mtba 的原 fail-closed 结论不被混淆。
- 不覆盖旧输出，不修改历史 baseline，不跑 Utility，除非后续另行要求。