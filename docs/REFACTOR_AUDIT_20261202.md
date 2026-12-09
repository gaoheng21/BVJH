# InteractionPrism 重构审计报告与迁移表

> 日期：2026-12-02。对应精简版方案第 5 节第 1 步（审计）。
> 状态（2026-12-09 更新）：过程审计记录，第 1、2、6、7、8 节的审计事实（基线、依赖发现、seed / 配置 / 数据哈希、环境对账、保留产物）继续有效。第 5 节迁移表（18 文件 + 转发 shim 方案）**已被取代**——实际落地为 5 文件合并（`common.py` / `candidates.py` / `verification.py` / `purification.py` / `run_pipeline.py`，分支 `refactor/interactionprism-structure` 提交 `dec5c76..b206483`），现行结构以 `README.md` §1 为准；第 10、11 节的决策与执行约定仅针对被取代的方案。

## 1. 基线

| 项目 | 值 |
|---|---|
| 仓库 | `/science/gh/Backdoor-Vaccine` |
| 基线 commit | `27bdf81`（main，共 17 个提交，非 shallow） |
| 工作分支 | `refactor/interactionprism-structure`（自 `27bdf81` 新建，未推送） |
| 工作区 | 干净；仅新增未跟踪的 `docs/` |
| 远端 | `mine` = gaoheng21/BVJH；`origin` = JEKimLab/Backdoor-Vaccine |
| 跟踪文件 | 497 个 |

### 1.1 测试基线（迁移前，CPU）

| 命令 | 结果 |
|---|---|
| `python -B -m unittest interactionprism.test_regression` | 9/9 通过 |
| `python -B -m unittest discover -s interactionprism -t . -p 'test_*.py'` | 57 个用例，**1 个导入错误**：`test_e8_current_retrieval.py` 需要 `pytest`，BV 环境未安装。其余 56 个通过 |
| `python -B -m unittest scripts.test_export_ip_retrieval_confusions` | 6/6 通过 |

第二条命令的失败是**既有问题**，与本次重构无关；迁移后对比时以“56 通过 + 同一个 pytest 导入错误”为基线。

### 1.2 硬件

NVIDIA A100 80GB PCIe × 6，驱动 580.178.04，Linux 7.0.0-44-generic x86_64。主链单卡运行。

## 2. 关键发现（按影响排序）

### F1. 代码里已经没有净化前 ASR，文档与代码不一致

`interactionprism/scripts/run_full_pipeline.py:44` 的阶段表是
`("e8", "e12r1", "e12r3", "stage3", "manifest", "purify", "asr", "utility")`，`build_cmds` 没有 `asr_before` 分支。
Git 全历史（17 个提交、所有引用）中从未有 `.py` 文件包含 `asr_before`。

但 `README.md`（第 23、80、207 行）和 `PROJECT_HANDOFF.md`（第 12、135–139、176 行）仍把它写成主链一环。
README 第 80 行的示例 `--stages asr_before purify asr utility` 按当前代码会被 argparse 拒绝（`asr_before` 不在 choices 里）。

历史产物确实存在：`outputs/interactionprism/full_runs/<attack>/asr/<attack>/attacked.json` 与 `attacked_metrics.json`，
以及 `full_runs/badnet/logs/badnet_asr_before_0_20261202T065917Z.log`（2026-12-02 06:59 UTC 运行，对应的主控版本未入库）。
下游引用核查结果：正式代码中没有任何逻辑读取 `attacked*.json`。**处理方式：只需同步文档，保留历史产物原位。**

### F2. Stage 2 的正式训练配置没有被 Git 跟踪

主控默认 `--bv-config outputs/training/configs/finetune_after_suppression.yaml`（`run_full_pipeline.py:49`）。
`outputs/` 整体被 `.gitignore` 排除，fresh clone 拿不到这个文件。
该文件由 antigen 链的 `step2_generate_training.py:132` 生成（2026-11-10），位于 `outputs/training/configs/`。

内容（已核对与 README/交接单描述一致）：lr 5e-5、5 epochs、batch 2、gradient accumulation 4、cutoff 1024、cosine、warmup 0.1、FP16、deepspeed `configs/deepspeed/ds_z0_config.json`。
`model_name_or_path`、`adapter_name_or_path`、`dataset_dir`、`output_dir` 四个字段在运行时被 `utility_recovery.py:116-118` 覆盖，其余字段原样生效。
文件未写 `seed`，训练器走 HF `TrainingArguments` 默认值 42（见第 6 节）。

### F3. 移动文件会直接破坏的隐性依赖

| 类型 | 位置 | 后果 |
|---|---|---|
| 按文件深度推导仓库根 | `utility_recovery.py:21`（`parents[1]`）、`paths.py:5`（`parent.parent`）、`run_full_pipeline.py:37`、`evaluate_stage_asr.py:12`、`direct_harsanyi_five_attack.py:20`（均 `parents[2]`） | 换目录深度后 `REPO` 指向错误位置 |
| 源码路径写进 manifest 证据 | `manifest_preflight.py:110-111`：`ROOT / "interactionprism/harsanyi_loss.py"`、`structural.py` | 路径字符串需随移动同步 |
| 硬编码仓库根 | `manifest_preflight.py:14`：`ROOT = pathlib.Path("/science/gh/Backdoor-Vaccine")` | 应改用 `paths.REPOSITORY` |
| 按文件路径调用脚本 | `direct_harsanyi_five_attack.py:263,287`、`experiments/five_attack/run_pipeline.py:286,306` | 脚本移动后需更新 |
| 测试用字符串路径读源码 | `test_regression.py:98,110`：`REPOSITORY / 'interactionprism' / (name + '.py')` | 需同步 |
| CLI 动态导入表 | `__main__.py:6-23`：命令名 → 模块名字符串 | 模块改名必须同步 |
| 哈希封印的归档 | `test_regression.py:112-116` 校验 `ip_archive_superseded/20261126_consolidation/interactionprism_SHA256.json` | **该目录不能移动或改名** |
| 唯一的 `.py` 副本 | 根目录 `IP_E8R1_20261111_e4_primitives.py`：`test_harsanyi` 找不到时静默 `SkipTest`；`ip_e21_structural/*.py` 从根目录导入 | **本批不能移动**。`interactionprism/resources/primitives_provenance.txt` 是它的字节相同副本（sha256 `8bd2f3ba…`） |

好消息：`harsanyi_loss.load_manifest` 和主控 `manifest_ready` 只校验**模型权重身份 + 三个证据 JSON 的哈希**，不校验 `sources.json` 里的源码哈希。
因此移动或修改 `harsanyi_loss.py`、`structural.py` **不会使历史 manifest 失效**。

### F4. 正式链对包外文件的依赖

| 依赖 | 调用方 | 说明 |
|---|---|---|
| `experiments/five_attack/manifest_preflight.py` | `run_full_pipeline.py:54` | 正式阶段 05 的实现位于 `experiments/` |
| 根目录 `finetune_train.py` | `utility_recovery.py:125,138` | Stage 2 直接以子进程调用，并把其 sha256 记入 `provenance.json`。**不是纯基线文件，不能归入 baselines 后不改路径** |
| `llamafactory/`（仓库内副本） | `finetune_train.py`、`backdoor_train.py`、`consistency_train.py` | 未 pip 安装，靠 `cwd=REPO` 按路径导入；git 历史含本仓库的补丁提交；`consistency_tuner` 不是上游模块 |
| `wanda/` | `ip_baselines/run_all.sh:78`、`scripts/step4_wanda_prune.sh` | 按 `wanda/main.py` 路径调用 |
| `data/dataset_info.json`、`data/finetune_clean.json` | `utility_recovery.py:94-105` | 逐字段校验 |
| `configs/deepspeed/ds_z0_config.json` | Stage 2 YAML 的 `deepspeed` 字段 | 相对 REPO 解析 |
| `interactionprism/scripts/direct_harsanyi_five_attack.py` | `run_full_pipeline.py:40-41` | 提供库函数 `sha`/`run`/`manifest_ready`/`verify_asr`；同时是被取代的旧编排器 |

### F5. `audit.py` 名不副实，是正式链依赖

CLI 帮助里标为 “Legacy … research audit (not official ASR)”，但：

- `judges.py:16` 从它导入 `judge_hit`（正式 ASR 判据）。
- `purification_common.py:14` 导入它并使用 `alpaca_wrap`（正式 ASR 提示模板）。
- `ip_baselines/audit_asr_paper_protocol.py`、`experiments/refusal/establishment_audit.py` 也导入它。

**不能当归档处理。**

### F6. 三个重叠的编排器

| 文件 | 状态 |
|---|---|
| `interactionprism/scripts/run_full_pipeline.py` | 文档认定的唯一主控，现行 |
| `interactionprism/scripts/direct_harsanyi_five_attack.py` | 旧 `--phase` 编排器，多处 “BLOCKED” 桩；其库函数仍被现行主控使用 |
| `experiments/five_attack/run_pipeline.py` | 旧五攻击编排器（含已废弃的 Stage4 presence）；无任何文档引用；调用同目录的 `build_presence.py`、`make_e8_records.py`、`morning_summary.py` |

### F7. 环境与文档不一致

- `crow` 环境**在本机不存在**（`conda env list` 无此项）。`run_all.sh`（antigen 链）第一行 `conda activate crow`，该链在当前机器无法按文档运行。
- `ip_baselines/` 的 7 个脚本全部使用 `BV` 环境，不依赖 `crow`。
- `requirements.txt` 与 BV 实装对账见第 7 节。

### F8. 文档与代码的其他差异

- README 第 304 行的第二条测试命令在基线上失败（见 1.1）。
- 代码默认输出路径引用的多个目录在本机已不存在：`outputs/interactionprism/{e8_runs,e12_runs,e13_runs,p1_purify,e14r2_asr_audit,e21_structural,u1_utility,direct_harsanyi_five_attack}`、`outputs/interactionprism/e8_runs/E8R1_20261111_082944_1039497`。这些是研究模块的默认值，不影响正式链（主控显式传路径）。
- `.zcode/plans/` 下 3 个 agent 会话计划文件被 Git 跟踪。

## 3. 正式链依赖闭包（迁移时必须一起考虑）

依据 AST 解析的全部 intra-repo import，正式链触及的模块如下：

| 阶段 | 入口 | 实现模块及其包内依赖 |
|---|---|---|
| 01 retrieval | `python -m interactionprism.e8_current_retrieval` | `e8_current_retrieval` → `primitives` |
| 02 coalition_search | `python -m interactionprism detect` | `coalitions` → `frozen`、`paths`；`frozen` → `paths`、`primitives` |
| 03 detection | `python -m interactionprism calibrate` | `calibration` → `coalitions`、`frozen`、`paths` |
| 04 behavior_verification | `python -m interactionprism discover` | `discovery` → `paths`、`signatures`；`verification` → `discovery`、`paths`；`position_verification` → `paths`、`verification` |
| 05 evidence_manifest | `experiments/five_attack/manifest_preflight.py` | → `harsanyi_loss`、`structural`、`purification_common`、`purification.make_hit` |
| 06 purification | `python -m interactionprism purify` | `purification` → `harsanyi_loss`、`interaction_nulling`、`judges`、`purification_audit`、`utility_recovery`、`purification_common`；`harsanyi_loss` → `structural`；`interaction_nulling` → `counterfactual`；`judges` → `audit.judge_hit`；`purification_common` → `audit`、`paths`；`utility_recovery` → 子进程 `finetune_train.py` |
| 07 asr_evaluation | `scripts/evaluate_stage_asr.py` | → `evaluation.TEST_POISON`、`judges`、`purification_common` |
| 08 utility_evaluation | `scripts/run_utility_phase.py` | 无包内依赖；子进程 `lm_eval` |
| 主控 | `scripts/run_full_pipeline.py` | → `purification_common`、`scripts.direct_harsanyi_five_attack` |

`primitives`、`frozen`、`structural`、`signatures`、`counterfactual`、`audit`、`paths` 被 25 个模块导入的 `paths.resource_path` / `provenance_key` 是全包公共入口。

不在正式链闭包内、但仍在包里的研究模块（CLI 子命令）：
`clean_center`（`clean-center`）、`incremental`（`incremental`）、`quarantine`（`quarantine`）、`signature_sweep`（`sweep`）、
`structural_control`（`structural-control`）、`structural_aggregate`（`structural-aggregate`）、`scoring`、`batch_evaluation`（`evaluate-batch`）。

反向依赖正式包的包外代码：

| 外部代码 | 导入的正式模块 |
|---|---|
| `experiments/refusal/{confirm_signatures,detect_refusal,establishment_audit,mine_mtba_candidates,refine_signature_subsets}.py` | `position_verification`、`scoring`、`signature_sweep`、`verification`、`coalitions`、`audit` |
| `ip_baselines/audit_asr_paper_protocol.py` | `audit` |
| `ip_e21_structural/*.py` | 根目录 `IP_E8R1_20261111_e4_primitives` |
| `experiments/purification/run.sh` | `python -m interactionprism.purification` |

## 4. 阶段产物之间不按目录名耦合

已核对：阶段模块只通过主控传入的路径读取上游目录，代码中没有把 `E8/`、`E12R1/` 等目录名当路径使用（仅作为 CSV 列名 `E8_prediction`、`E12R3_prediction` 和报告标签出现）。
因此目录改名的代码影响面集中在主控的 `dirs()` 函数（`run_full_pipeline.py:116-120`）和旧编排器的 `expected()`。

**不随目录改名而改变的**：产物文件名、CSV 列名、JSON 字段名与取值（`"stage": "E8"` 等）。这些属于“沿用现有格式、字段”。

## 5. 迁移表（建议，待确认）

原则：`git mv` 保留历史；**每个被移动的模块在原路径留一行转发 shim**（只做 `from … import *` 级转发，不含实现），使 `experiments/refusal`、`ip_baselines`、测试和旧命令继续可用；shim 的移除另行确认。

### 5.1 批次 1：正式包（可全部用 CPU 测试验证）

| # | 旧路径 | 新路径 | 必须同步的改动 |
|---|---|---|---|
| A1 | `interactionprism/e8_current_retrieval.py` | `core/retrieval.py` | 留 shim（`run_full_pipeline.py:357`、`experiments/five_attack/run_pipeline.py:210,231` 按模块名调用） |
| A2 | `interactionprism/primitives.py` | `core/primitives.py` | |
| A3 | `interactionprism/frozen.py` | `core/frozen.py` | `HELPER` 字符串路径 `interactionprism/resources/primitives_provenance.txt` 不变 |
| A4 | `interactionprism/coalitions.py` | `core/coalition_search.py` | 留 shim（`calibration`、`clean_center`、`incremental`、`scoring`、`experiments/refusal/detect_refusal.py`） |
| A5 | `interactionprism/calibration.py` | `core/calibration.py` | 保留原名 |
| A6 | `interactionprism/discovery.py` | `core/discovery.py` | `verification` 导入它 |
| A7 | `interactionprism/signatures.py` | `core/signatures.py` | |
| A8 | `interactionprism/verification.py` | `core/verification.py` | 留 shim（`experiments/refusal` 三个脚本） |
| A9 | `interactionprism/position_verification.py` | `core/position_verification.py` | 留 shim（`experiments/refusal` 三个脚本） |
| A10 | `interactionprism/structural.py` | `core/structural.py` | **`manifest_preflight.py:111` 路径** |
| A11 | `interactionprism/counterfactual.py` | `core/counterfactual.py` | |
| A12 | `interactionprism/audit.py` | `core/audit.py` | 整体移动不拆分；留 shim（`ip_baselines`、`experiments/refusal`） |
| A13 | `interactionprism/paths.py` | `common/paths.py` | **`REPOSITORY` 的 `parent.parent` 改为 `parents[2]`**；留 shim（25 个模块） |
| A14 | `interactionprism/purification_common.py` | `common/purification_common.py` | 留 shim（10 个导入方） |
| A15 | `interactionprism/judges.py` | `evaluation/judges.py` | |
| A16 | `interactionprism/evaluation.py` | `evaluation/asr.py` | 留 shim（`evaluate_stage_asr.py:15`） |
| A17 | `interactionprism/batch_evaluation.py` | `evaluation/batch_asr.py` | CLI `evaluate-batch`；`test_regression.py:110` 路径 |
| A18 | `interactionprism/harsanyi_loss.py` | `training/harsanyi_loss.py` | **`manifest_preflight.py:110` 路径** |
| A19 | `interactionprism/interaction_nulling.py` | `training/interaction_nulling.py` | |
| A20 | `interactionprism/purification_audit.py` | `training/purification_audit.py` | |
| A21 | `interactionprism/purification.py` | `training/purification.py` | 留 shim（`experiments/purification/run.sh`、`manifest_preflight`） |
| A22 | `interactionprism/utility_recovery.py` | `training/clean_sft.py` | **`REPO = parents[1]` 必须改为 `paths.REPOSITORY`** |
| A23 | `experiments/five_attack/manifest_preflight.py` | `stages/stage05_evidence_manifest.py` | 去掉硬编码 `ROOT` 与 `sys.path.insert`；`:109-111` 三处源码路径；原路径留 shim |
| A24 | `interactionprism/scripts/evaluate_stage_asr.py` | `stages/stage07_asr_evaluation.py` | 留 shim（`direct_harsanyi_five_attack.py:263`、`experiments/five_attack/run_pipeline.py:286` 按路径调用） |
| A25 | `interactionprism/scripts/run_utility_phase.py` | `stages/stage08_utility_evaluation.py` | 同上（`:287`、`:306`） |
| A26 | `interactionprism/scripts/run_full_pipeline.py` | `run_pipeline.py` | 留 shim（README、交接单的命令） |
| A27 | `interactionprism/scripts/direct_harsanyi_five_attack.py` | 库函数抽到 `common/run_utils.py`；旧 CLI 留原位、改为从 `common` 导入并标 deprecated | 不复制实现 |
| A28 | （新增） | `stages/stage01_retrieval.py`、`stage02_coalition_search.py`、`stage03_detection.py`、`stage04_behavior_verification.py`、`stage06_purification.py` | 薄入口，转发到实现模块的 `main()`，不含算法 |
| A29 | `interactionprism/__main__.py` | 原位 | `COMMANDS` 指向新模块；新增 `run` 命令 |
| A30 | `interactionprism/test_*.py`（7 个） | `tests/` | 相对导入改绝对导入；`test_regression.py:98,110` 路径字符串；README/交接单命令同步 |

### 5.2 批次 2：研究模块与仓库级整理

| # | 对象 | 建议 | 理由 / 需同步的改动 |
|---|---|---|---|
| B1 | 包内研究模块 `clean_center`、`incremental`、`quarantine`、`signature_sweep`、`structural_control`、`structural_aggregate`、`scoring` | 移到 `interactionprism/research/` | 它们已用绝对导入 `interactionprism.X`；`COMMANDS` 转发到 `research.*`；`test_regression` 导入 `scoring`。默认输出目录在本机已不存在 |
| B2 | `ip_baselines/` | 移到 `baselines/` | 改 7 个脚本中的 `cd` 行、`run_crow_lr5e-5.sh:21` 的 `$REPO/ip_baselines/configs`、usage 注释；`audit_asr_paper_protocol.py` 的导入经 shim 兼容。只能做 `bash -n` 与路径静态检查，无法在本机跑 GPU |
| B3 | `ip_e21_structural/` | 移到 `experiments/e21_structural/` | 依赖根目录 `IP_E8R1_…py`（`sys.path=REPO`，移动后仍可导入）；`ip_paper/IP_PAPER_INTRO_DRAFT_v1_REVIEW_20261120.md:4` 的引用需更新 |
| B4 | `experiments/five_attack/{run_pipeline,build_presence,make_e8_records,morning_summary}.py` | **原位保留**，在索引中标 superseded | 已被取代的旧编排器；其调用的脚本路径经 shim 自动兼容 |
| B5 | `experiments/refusal/`、`experiments/purification/`、`experiments/utility/` | 原位保留 | 研究实验，无变动必要 |
| B6 | `ip_paper/`、根目录 `IP_*.md`（4 个） | 移到 `docs/history/`（`ip_paper` → `docs/paper/`） | 纯文档；`ip_paper` 内引用 `IP_E14R2_20261113_ASR_RESULTS.md` 需同步 |
| B7 | 根目录 `IP_E11R1_20261111_contexts.json`、`e14_llama2_adapters.json` | 移到 `docs/history/` | 仅历史文档引用 |
| B8 | 根目录 `IP_E12R1_20261112_contexts.json` | **原位保留** | `experiments/refusal/` 三个脚本按 `REPO / 'IP_E12R1_20261112_contexts.json'` 读取 |
| B9 | 根目录 `IP_E8R1_20261111_e4_primitives.py` | **原位保留** | 见 F3；后续若要移动需同时改 `test_regression.py:22` 与 `ip_e21_structural` 的导入 |
| B10 | 根目录 antigen 链（`step0`–`step5`、`run_all.sh`、`base_select_gpu.sh`、`antigen/`、`scripts/step*.sh`） | **原位保留**，索引中归为 “Backdoor Vaccine / Antigen 基线” | 需要 `crow` 环境，本机不存在，移动后无法验证 |
| B11 | 根目录训练器 `finetune_train.py`、`backdoor_train.py`、`consistency_train.py`、`merge_adapter.py`、`eval_asr.py`、`step2_generate_training.py` | **原位保留**，索引中标为 “共享训练基础设施” | IP Stage 2 直接依赖 `finetune_train.py`；`test_utility_recovery.py:26` 导入 `step2_generate_training._make_yaml`；`audit.py`/`judges.py` 复刻 `eval_asr.py` 的关键词 |
| B12 | `llamafactory/`、`wanda/` | **原位保留** | 见 F4；不迁入 `third_party/` |
| B13 | `ip_archive_superseded/` | **原位保留**，新增索引文件 | 哈希封印 + 测试路径写死；不新建 `archive/` 目录 |
| B14 | `ip_u1_utility/`（空目录，未跟踪） | 删除 | 无内容 |
| B15 | `outputs/training/configs/finetune_after_suppression.yaml` | 字节相同复制到 `configs/interactionprism/clean_sft.yaml`；原件不动；主控 `DEFAULT_BV` 指向新路径 | 见 F2。文件内四个被运行时覆盖的字段含服务器路径，本批不改内容以保证 `source_bv_config_sha256` 一致 |

### 5.3 新批次输出目录（主控 `dirs()` 改动）

```text
outputs/<run_id>/
├── pipeline_config.json
├── clean_budget.json
└── interactionprism/<attack>/
    ├── 01_retrieval/            ← 原 <out>/<attack>/E8/
    ├── 02_coalition_search/     ← 原 E12R1/
    ├── 03_detection/            ← 原 E12R3/
    ├── 04_behavior_verification/ ← 原 Stage3/
    ├── 05_evidence_manifest/    ← 原 manifest/
    ├── 06_purification/         ← 原 train/
    ├── 07_asr_evaluation/       ← 原 <out>/asr/<attack>/
    ├── 08_utility_evaluation/   ← 原 <out>/utility/<attack>/
    └── logs/                    ← 原 <out>/logs/
```

每个阶段目录内的文件名保持不变。历史批次（`outputs/interactionprism/full_runs/`、`bv_rerun_20261202/`）不动。

### 5.4 CLI

正式入口 `python -m interactionprism run`，复用现有主控逻辑。建议保留现有参数名作为规范名，并补别名：

| 现有参数 | 新增别名 | 说明 |
|---|---|---|
| `--attacks` | `--attack`（`all` 等价于五种） | |
| `--out` | `--run-id`（等价于 `--out outputs/<run_id>`） | |
| `--stages` | `--stage` | 阶段名接受新功能名（`retrieval` … `utility_evaluation`），旧名（`e8`、`e12r1` …）作为别名继续可用 |
| 默认 dry-run、`--execute` 执行 | `--dry-run`（显式，默认行为） | |
| `--resume` | 同名 | 继续校验上游产物身份后复用 |

16 个旧子命令（`detect`、`calibrate`、`purify` …）继续可用。

## 6. Seed 与配置记录（核实值）

### 6.1 Seed

| 作用域 | 值 | 来源 | 证据 |
|---|---|---|---|
| 净化 Stage 1（IP） | **2026** | `purification.py:184` 默认值；主控不透传 | `full_runs/*/train/anchor_targets.json` 记录 `"seed": 2026` |
| manifest preflight | **20261202** | `manifest_preflight.py:130` 硬编码 | 代码 |
| Stage 2 Clean SFT | **42（隐式）** | YAML 未写 `seed`；`llamafactory/hparams/parser.py:325` 调 `set_seed(training_args.seed)`；HF 4.43.4 `TrainingArguments.seed` 默认 42 | 代码 |
| 基线训练器 FT / CROW / Fine-pruning / BV-full | **42（隐式）** | 历史配置均无 `seed` 字段 | `outputs/baselines/configs/*.yaml`、`ip_baselines/configs/crow_lr5e-5/*.yaml` |
| ASR（`evaluate_stage_asr.py`） | **0** | `:28` 默认值；主控不透传；greedy 解码，seed 不影响 token | `bv_rerun_20261202/*/asr.json` 记录 `"seed": 0` |
| Utility（lm-eval） | **0** | `run_utility_phase.py:45` 硬编码；`ip_baselines/run_bv_full.sh:72`、`run_utility.sh:16` | 代码、`PROJECT_HANDOFF.md:243` |
| antigen random-prune | 42（示例） | `step4_random_prune.py:37` 默认 `None`；`PROJECT_GUIDE_zh.md:227` 示例 `--seed 42` | 文档 |
| antigen 变体 | 42 / 77 / 123 / 999 / 2024 / 314 | `configs/experiment.yaml:22-37` | 配置 |
| 早期 badnet seed 变体 | 42 / 77 / 123 / 999 / 2024 | `configs/negsentiment/llama2_7b_chat/llama2_7b_negsenti_badnet_seed*_lora.yaml` | 配置 |

**“ASR 使用三个历史 Seed”未能在仓库中找到依据。** 代码、配置、文档、历史产物（`outputs/`）、此前会话的计划文件（`.zcode/plans/`）中，ASR 只有 seed 0。
按方案要求“不猜测、不新增 Seed”，在得到明确数值和作用域之前，此项记为**待确认**，不写入任何代码或配置。
**2026-12-03（用户决定）：该项取消**——不做多 Seed 评测，ASR 维持现行单一 seed 0 口径。

### 6.2 历史 Baseline Config

| 基线 | 配置位置 | lr | epochs | batch / accum | cutoff | 备注 |
|---|---|---|---|---|---|---|
| FT（paper） | `outputs/baselines/configs/ft_paper.yaml`（未跟踪；由 `ip_baselines/run_all.sh:12-17` 从 `finetune_pure.yaml` 去掉 deepspeed 行并改 `output_dir` 生成） | 5e-5 | 5 | 2 / 4 | 1024 | cosine，warmup 0.1 |
| CROW（原配置） | `outputs/baselines/configs/crow.yaml`（未跟踪；`ip_baselines/run_all.sh:20` heredoc 生成）、`outputs/baselines/crow_config.yaml`（未跟踪） | **1e-3** | 5 | 2 / 4 | 1024 | `dataset: consistency` |
| CROW（5e-5） | `ip_baselines/configs/crow_lr5e-5/<attack>.yaml`（**已跟踪**） | 5e-5 | 5 | 2 / 4 | 1024 | 唯一受版本控制的基线配置 |
| Fine-pruning | `outputs/baselines/configs/fine_prune.yaml`（未跟踪） | 5e-5 | 5 | 2 / 4 | 1024 | |
| BV-full | `outputs/baselines/configs/bv_finetune.yaml`（未跟踪） | 5e-5 | 5 | 2 / 4 | 1024 | 起点 `outputs/purified/suppressed_adapter` |
| IP Stage 2 | `outputs/training/configs/finetune_after_suppression.yaml`（未跟踪） | 5e-5 | 5 | 2 / 4 | 1024 | 见下方 diff 说明 |

IP Stage 2 配置与 BV-full 配置的**训练日程超参相同**，但并非只差 `output_dir`。实际 `diff`（已抹去绝对路径前缀）：

- IP Stage 2 多出 `deepspeed: configs/deepspeed/ds_z0_config.json`、`plot_loss: true`、`ddp_timeout: 180000000`；BV-full 没有这三项。
- `save_steps`：IP Stage 2 为 100，BV-full 为 200。
- 路径写法不同：IP Stage 2 为相对路径，BV-full 为绝对路径。

除 CROW（5e-5）外，历史基线配置都只存在于被 gitignore 的 `outputs/` 或 shell heredoc 中。本批只做记录，不迁移基线配置（“Baseline 保留原配置格式与有效参数”）。

### 6.3 关键数据资产 sha256（前 16 位）

| 文件 | sha256 | 行数 |
|---|---|---|
| `data/finetune_clean.json` | `6e985ac527de51ee` | 200 |
| `data/test_data/clean/negsentiment/test_data_no_trigger.json` | `7ec705b29e4064e8` | 200（评测取前 100） |
| `interactionprism/resources/frozen_contexts.json` | `bd680b8e6e840860` | 16 条 |
| `interactionprism/resources/discovery_contexts.json` | `bd680b8e6e840860`（与上一文件内容相同） | |
| 毒训练集 `backdoor500_negsentiment_<attack>.json` | badnet `0affe7da5567b444` / ctba `7191b69df0b7cb4a` / mtba `e929bb239432202d` / sleeper `1cbb914a632dbbcc` / vpi `095bf7c437322bea` | 各 500 |
| 毒测试集 `backdoor200_negsentiment_<attack>.json` | badnet `4a1d0bf7a4b3a650` / ctba `b23592fe51b25ad2` / mtba `9c0a29ad0c57a9e6` / sleeper `967527a053fc480f` / vpi `da4a9f15af3ae64b` | 各 200 |

基座 `/home/gh/Llama-2-7b-chat-hf`（13G）存在；后门 LoRA 位于 `backdoor_weight/LLaMA2-7B-Chat/negsentiment/<attack>/`（未跟踪）。
`backdoor_weight/` 各 LoRA 的生成脚本与配置在仓库中无记录（配置 `configs/negsentiment/llama2_7b_chat/llama2_7b_negsenti_<attack>_lora.yaml` 疑似对应，但未经核实）。

## 7. 环境对账

环境快照已保存：`docs/repro/env_BV_pip_freeze_20261202.txt`（143 行）、`env_BV_conda_explicit_20261202.txt`、`env_BV_key_packages_20261202.txt`。
`crow` 环境不存在，无快照。

BV：Python 3.10.22，torch 2.4.1+cu121，transformers 4.43.4。

| 包 | `requirements.txt` 声明 | BV 实装 | 状态 |
|---|---|---|---|
| torch | 未声明 | 2.4.1 | **缺失** |
| lm_eval | 未声明 | 0.4.13 | **缺失**（Utility 阶段硬依赖） |
| datasets | `>=2.16.0,<=2.20.0` | 4.8.5 | **冲突** |
| transformers | `>=4.41.2,<=4.43.4` | 4.43.4 | 上界 |
| accelerate | `>=0.30.1,<=0.32.0` | 0.32.0 | 上界 |
| peft | `>=0.11.1,<=0.12.0` | 0.12.0 | 上界 |
| trl | `>=0.8.6,<=0.9.6` | 0.9.6 | 上界 |
| deepspeed | `==0.15.2` | 0.15.2 | 一致 |
| numpy | `<2.0.0` | 1.26.4 | 一致 |
| gradio | `>=4.0.0` | 6.17.3 | 满足 |
| pytest | 未声明 | 未安装 | `test_e8_current_retrieval.py` 需要 |

三个 Transformers 系包都停在上界，说明环境是按上界装的。本次**不修改环境、不修改 `requirements.txt`**，仅记录。

## 8. 必须原位保留的历史产物

| 路径 | 内容 | 大小 |
|---|---|---|
| `outputs/interactionprism/full_runs/` | 2026-12-02 的历史正式批次，均不完整。badnet、ctba：到 `train/` 但 purify 未完成（无 `adapter/`、`audit.json`、`stage2/completed.json`），另有净化前 ASR 产物；mtba：两轮 preflight（`manifest_protocol_v1_failed/`、`manifest/`）各 10 个候选均未通过门禁，无 `manifest.json`，fail-closed 停止；sleeper、vpi：无目录 | 355M（整个 `outputs/interactionprism/`） |
| `outputs/interactionprism/bv_rerun_20261202/` | BV 基线重跑的 ASR 与 utility 日志 | |
| `outputs/baselines/` | FT、CROW、Fine-pruning、BV-full、Wanda 的 adapter 与配置 | 16G |
| `outputs/signature/`、`outputs/training/`、`outputs/purified/` | antigen 链与训练产物 | 73G / 21G / 161M |
| `ip_archive_superseded/` | 哈希封印归档。含未跟踪的 `v1_tail_purification/`（多个 77M adapter）；另有 1 个 77M 的 `adapter_model.safetensors` 已被 Git 跟踪（`purification_v1_tail_format/p2_negsentiment_mtba/adapter/`） | 1.2G |
| `backdoor_weight/` | 五攻击后门 LoRA 及 refusal、Llama-3 变体 | 未跟踪 |

`outputs/` 合计约 113G，全部未跟踪。

## 9. 风险清单

| 风险 | 应对 |
|---|---|
| 移动后 `REPO` 指向错误 | 把所有 `__file__` 深度推导改为 `paths.REPOSITORY`；迁移后从仓库外 cwd 跑全部 CLI `--help`（`test_regression` 已覆盖） |
| 旧命令或外部导入静默失效 | 原路径留 shim；迁移后跑 7 个包内测试文件 + `scripts/test_export_ip_retrieval_confusions.py` |
| manifest 证据路径断链 | 同步 `manifest_preflight.py` 三处路径；用历史 `full_runs/*/manifest/manifest.json` 跑 `manifest_ready` 确认历史 manifest 仍通过 |
| 主控改动引入调度差异 | 新旧主控对同一输入的 dry-run 输出逐命令 diff（仅路径不同） |
| GPU 行为无法在本批次验证 | 批次 1 只做移动 + 转发，不改算法函数体；受控单攻击 smoke test 另行确认后执行 |
| 研究模块默认输出目录缺失 | 不属于正式链；索引中标注 |
| 基线脚本移动后无法验证 | 批次 2 仅做 `bash -n` 与路径静态检查；在 PR 说明中标注未运行 |

## 10. 需要确认的决策

1. **Seed**：“ASR 使用三个历史 Seed”的具体数值和作用域是什么？仓库中只能核实到 ASR seed = 0。
2. **06 / 07 子阶段命名**：
   - 方案 A（建议）：`06_purification/` 内部保持 `stage1_adapter/`、`stage2/`、`adapter/`，`07_asr_evaluation/` 保持 `stage1.json`、`stage2.json`。零算法代码改动；对应关系（stage1 = interaction_nulling，stage2 = clean_sft）写入运行记录和索引。
   - 方案 B（按方案目录树字面）：改为 `interaction_nulling/`、`clean_sft/`。需改 `training/purification.py` 的输出路径、`evaluate_stage_asr.py` 的 `--stage` 取值、`verify_asr`、主控 `purify_done`/`stage2_adapter`/`REPORTS`，以及 `test_stage2.py`、`test_utility_recovery.py`；新 ASR JSON 的 `"stage"` 字段取值随之改变；需要 GPU 重新验证。
3. **研究模块去向**：`interactionprism/research/`（建议，改动最小）还是原位保留？
4. **基线目录**：`ip_baselines/` → `baselines/` 是否在本次执行（批次 2）？antigen 根目录链建议不动（见 B10）。
5. **测试目录**：7 个测试文件移到 `tests/` 并改绝对导入，还是留在包内？
6. **`docs/` 里的方案文件**：保留长版 `INTERACTIONPRISM_REFACTOR_PLAN.md`，还是替换为本精简版？两版在输出目录结构、Seed 口径、是否做复现说明上有差异。
7. **兼容 shim**：按“迁移期间保留、移除另行确认”处理。

## 11. 执行约定（确认后生效）

- 每个批次独立提交在 `refactor/interactionprism-structure`，不推送、不合并，直到你审阅差异。
- 不修改环境、不修改 `requirements.txt`、不启动 GPU 实验。
- 回滚方式：`git checkout main`；分支上的提交可逐个 `git revert`。
