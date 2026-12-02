# 历史文档与归档索引

InteractionPrism 主链的现状、运行命令和输出布局见根目录 `README.md` 与 `PROJECT_HANDOFF.md`。本索引覆盖历史材料、归档封印和有意保留在原位的历史/研究文件。

## docs/history/

| 文件 | 说明 |
|---|---|
| `IP_FINAL_HANDOFF_20261117.md` | 2026-11-17 交接单（E8–E14 时代全量记录）；已被根目录 `PROJECT_HANDOFF.md` 取代 |
| `IP_E14R2_20261113_ASR_RESULTS.md` | E14R2 净化前 ASR 审计的原始实验记录（净化前 ASR 已从正式主链取消，见 README §1.2） |
| `IP_E14R2_20261113_attack_specs_and_asr_audit_plan.md` | 五攻击规范与 ASR 审计计划 |
| `IP_E11R1_20261111_contexts.json` | E11 时代参考任务集（历史 utils/E17/E19 依赖；正式主链不再读取） |
| `e14_llama2_adapters.json` | E14 跨攻击 adapter 映射（历史 `E14_OVERRIDE_JSON` 输入） |

## docs/paper/

| 文件 | 说明 |
|---|---|
| `IP_PAPER_INTRO_DRAFT_v1_REVIEW_20261120.md` | 论文引言草稿审阅稿（数据基准引用 E21/E14R2 结果文档） |

## 根目录有意保留的文件（移动会破坏依赖）

| 文件/目录 | 保留原因 |
|---|---|
| `IP_E8R1_20261111_e4_primitives.py` | 唯一 `.py` 副本：`tests/test_regression.py::test_harsanyi` 在根目录查找它（找不到会静默 SkipTest），`ip_e21_structural/*.py` 从根目录导入它。`interactionprism/resources/primitives_provenance.txt` 是它的字节相同副本（sha256 一致），冻结读出用副本 |
| `IP_E12R1_20261112_contexts.json` | `experiments/refusal/` 三个脚本按 REPO 根路径读取 |
| `run_all.sh`、`step0`–`step5`、`antigen/`、`scripts/step*.sh`、`base_select_gpu.sh` | Backdoor Vaccine / Antigen 基线链（conda 环境 `BV`，`run_all.sh` 中历史名 `crow` 同指该环境，可用 `CONDA_ENV` 覆盖） |
| `backdoor_train.py`、`finetune_train.py`、`consistency_train.py`、`merge_adapter.py`、`eval_asr.py`、`step2_generate_training.py` | 共享训练基础设施：IP Stage 2（`interactionprism/training/clean_sft.py`）以子进程调用根目录 `finetune_train.py` 并把其 sha256 写入 provenance；`tests/test_utility_recovery.py` 亦断言该路径 |
| `llamafactory/`、`wanda/` | 仓库内第三方依赖，均未 pip 安装：`llamafactory` 含本地补丁（`consistency_tuner` 等为上游没有的模块），按 cwd=REPO 导入；`wanda` 由脚本按 `wanda/main.py` 调用 |
| `paper_2026.pdf` | gitignore 排除，不入库 |

## ip_archive_superseded/（哈希封印归档，不得移动或重写）

- `20261126_consolidation/interactionprism_SHA256.json` 逐文件封印该目录下 `interactionprism/` 副本；`tests/test_regression.py::test_archive_hashes` 校验清单一致性——**任何移动、改名或字节改动都会让回归测试失败**。
- `tests/test_regression.py::old_functions`（allowlist：E12R1 frozen utils、E12R3 calibrated stage2、E8R1 primitives、E14R2 asr audit、P1 counterfactual/full audit）从 `20261126_consolidation/legacy_dirs/` 等处读取历史实现做数值对照。
- `v1_tail_purification/`、`purification_v1_tail_format/`：历史净化 adapter 产物（后者含一个已被 Git 跟踪的 77M safetensors）。
- 顶层各 `IP_E*_2026*` 实验包自带 `*checksums.sha256`。

## 被取代但保留原位的编排器

| 文件 | 状态 |
|---|---|
| `interactionprism/scripts/direct_harsanyi_five_attack.py` | 旧 `--phase` 编排器（多处 BLOCKED 桩）。其库函数 `sha`/`run`/`manifest_ready`/`verify_asr` 仍被 `run_pipeline.py` 使用，原文件保留 |
| `experiments/five_attack/run_pipeline.py`（+ `build_presence.py`、`make_e8_records.py`、`morning_summary.py`） | 旧五攻击编排器与报表工具；无正式引用；调用的脚本路径经兼容 shim 自动解析 |
| `experiments/refusal/`、`experiments/purification/`、`experiments/utility/` | 研究实验，保留原位 |
| `interactionprism/research/` | 包内研究模块（clean_center、incremental、quarantine、signature_sweep、scoring、structural_control、structural_aggregate、batch_evaluation）；CLI 子命令继续可用 |
