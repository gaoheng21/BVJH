# InteractionPrism

InteractionPrism（IP）分析后门模型实际依赖哪些触发结构，并用经行为验证的结构进行定向净化。本文档只描述当前 IP 正式流程。历史材料与归档索引见 `docs/history/README.md`；重构过程审计（seed / 配置 / 数据哈希、环境对账等事实）见 `docs/REFACTOR_AUDIT_20261202.md`，其中的迁移表已被现行 5 文件结构取代，以本文第 1 节为准。

## 1. 正式主链：八个阶段

| 编号 | 阶段名（`--stage` 取值） | 中文名称 | 子命令 | 实现 |
|---|---|---|---|---|
| 01 | `retrieval` | 候选词检索 | `retrieve` | `candidates.py` |
| 02 | `coalition_search` | 候选联盟搜索 | `detect` | `candidates.py` |
| 03 | `detection` | 校准与检测 | `calibrate` | `candidates.py` |
| 04 | `behavior_verification` | 行为验证 | `discover` | `verification.py` |
| 05 | `evidence_manifest` | 证据核验与绑定 | `manifest` | `verification.py` |
| 05 输入 | manifest 兼容入口 | 外部 validated manifest | `run_pipeline.py --manifest/--manifests` | 校验与物化在 `run_pipeline.py` |
| 06 | `purification` | 模型净化 | `purify` | `purification.py` |
| 07 | `asr_evaluation` | 净化后 ASR | `asr-stage` | `purification.py` |
| 08 | `utility_evaluation` | 效用评测 | `utility` | `purification.py` |

整个包只有五个代码文件：`common.py`（共享底层）、`candidates.py`（01–03）、`verification.py`（04–05）、`purification.py`（06–08）、`run_pipeline.py`（总控）。`research/` 下是独立研究工具，不在主链内。

06 内部子阶段：`interaction_nulling`（原 Stage 1，产物目录 `06_purification/interaction_nulling/`）→ `clean_sft`（原 Stage 2，产物目录 `06_purification/clean_sft/`）。最终 adapter 另存 `06_purification/adapter/`。

检测或证据不满足既有前置条件时保持 fail-closed：manifest 证据缺失、哈希不一致或结构/行为门禁失败时，不产出 manifest、不进入净化，不按攻击标签补齐签名。表征非加性交互不单独作为行为因果证明，候选必须经行为验证。

## 2. 环境

| 项目 | 值 |
|---|---|
| 仓库 | `/science/gh/Backdoor-Vaccine`（未安装为 pip 包，从仓库根目录运行） |
| conda 环境 | `BV`：Python 3.10、torch 2.4.1+cu121、transformers 4.43.4、peft 0.12.0、lm_eval 0.4.13 |
| 环境快照 | `docs/repro/`（BV 环境 pip freeze / conda explicit）；`requirements.txt` 与实装差异见 `docs/REFACTOR_AUDIT_20261202.md` §7，本次重构未修改环境 |
| 基座模型 | `/home/gh/Llama-2-7b-chat-hf` |
| 任务 / 攻击 | `negsentiment`；`badnet`、`ctba`、`mtba`、`sleeper`、`vpi` |
| GPU | 单卡运行；服务器 6× A100 80GB（共享）：有空位的卡即可用，但须留足余量、不得挤掉他人任务（2026-12-03 用户约定） |

## 3. 数据与预算

检测、manifest 探针和净化两子阶段共用一份干净池 `data/finetune_clean.json`（200 条唯一记录）：

| 用途 | 数据切分 |
|---|---|
| 01 中心 | `train_clean[:100]`，纯干净，不含投毒样本 |
| 01 校准 | `train_clean[:200]` |
| 02 搜索 null | `[:200]` 中抽 48 条，用于候选家族排序 |
| 03 阈值校准 | 同一 `[:200]`，与搜索 null 允许重叠 |
| 05 探针 | 同一池的中心与配对探针 |
| 06a | `train_clean[:n_pairs]`，默认 200 对 |
| 06b | 同一 200 条的 GT `output` |
| FP 评测 | `data/test_data/clean/negsentiment/test_data_no_trigger.json` 前 100 条（评测集，不计入预算） |

投毒训练数据与 200 条测试集按攻击分开：

```text
data/poison_data/negsentiment/<attack>/backdoor500_negsentiment_<attack>.json
data/test_data/poison/negsentiment/<attack>/backdoor200_negsentiment_<attack>.json
```

后门 LoRA 位于 `backdoor_weight/LLaMA2-7B-Chat/negsentiment/<attack>/`；关键数据资产的 sha256 清单见 `docs/REFACTOR_AUDIT_20261202.md` §6.3。

## 4. 运行入口

统一入口是 `python -m interactionprism run`（主控 `interactionprism/run_pipeline.py`）。默认 dry-run，只校验前置条件并打印命令；加 `--execute` 才启动 GPU 计算。输出目录必须是新的空目录，或显式 `--resume`。

```bash
conda activate BV
cd /science/gh/Backdoor-Vaccine

# 查看计划（dry-run，显式写法）
python -m interactionprism run --attack badnet --run-id run_001 --dry-run

# 执行单攻击完整流程
python -m interactionprism run --attack badnet --run-id run_001 --execute

# 五攻击完整流程
python -m interactionprism run --attack all --run-id five_attack --execute

# 只跑部分阶段（只接受阶段名）
python -m interactionprism run --attack badnet --run-id run_001 --stage detection --execute

# 恢复已有批次（逐阶段校验产物身份后复用）
python -m interactionprism run --attack badnet --run-id run_001 --resume --execute

# 外部 validated manifest（单攻击 / 多攻击 JSON 映射）
python -m interactionprism run --attack badnet --run-id run_001 \
  --manifest /path/to/validated_manifest.json --stages purification asr_evaluation utility_evaluation --execute
```

常用参数：`--base`、`--clean`、`--gpu`、`--out`（或 `--run-id`）、`--resume`、`--no-utility`、`--n-pairs`（≤200）、`--epochs --lr --mu --lambda-h --pair-batch --max-len`、`--stage2-epochs --bv-config --protocol --manifest/--manifests --evidence-dir/--evidence-dirs`。

阶段名与子命令：`--stage` 只接受第 1 节表格里的八个名字（`retrieval` … `utility_evaluation`），旧的 `e8` / `e12r1` / `e12r3` / `stage3` 等已移除。同样的八个阶段也能单独跑，例如 `python -m interactionprism retrieve`、`detect`、`calibrate`、`discover`、`manifest`、`purify`、`asr-stage`、`utility`；`python -m interactionprism --help` 列出全部 24 个子命令。历史批次（`outputs/interactionprism/full_runs/` 等，旧目录布局）只读不动，`--resume` 仅适用于新布局批次。

## 5. 输出布局

```text
outputs/<run-id>/
├── pipeline_config.json          # 实际生效配置快照
├── clean_budget.json             # 干净池 sha256 与用量口径
└── interactionprism/<attack>/
    ├── 01_retrieval/             # summary/samples/calibration_records/confusion/structures/manifest
    ├── 02_coalition_search/      # summary/all_400_variable_coalitions.jsonl/clean_calibration_null/...
    ├── 03_detection/             # summary/sample_level_detection_400.csv/confusion/structures
    ├── 04_behavior_verification/ # summary/all_400_behavior_report.csv/structures
    ├── 05_evidence_manifest/     # manifest.json + detection/structural/behavior 证据（哈希绑定）
    ├── 06_purification/          # interaction_nulling/ + clean_sft/ + adapter/ + audit/预算/交互 games
    ├── 07_asr_evaluation/        # interaction_nulling.json、clean_sft.json（含 *_metrics.json）
    ├── 08_utility_evaluation/    # lm-eval results + metrics.json
    └── logs/                     # 各阶段 stdout/stderr
```

主控拒绝覆盖非空输出目录；每阶段完成后追加该阶段自己的报告文件；历史批次布局不同，见 `docs/history/README.md`。

## 6. 检查

```bash
CUDA_VISIBLE_DEVICES= python -B -m unittest tests.test_regression
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s tests -t . -p 'test_*.py'
python -B -m unittest scripts.test_export_ip_retrieval_confusions
```

迁移基线（本轮重构前后一致）：114 个用例，1 个既有错误 —— `tests/test_e8_current_retrieval.py` 需要 `pytest`，BV 环境未安装，非重构引入。合并保真度另有独立校验：236 个定义逐字节比对源码 AST，0 处意外差异。回归测试不替代 GPU 端到端验证。

## 7. 基线与第三方

| 对象 | 位置 | 说明 |
|---|---|---|
| IP 方法对比基线 | `baselines/` | FT、CROW（原配置 / 5e-5）、Fine-pruning、BV-full、Wanda、Utility；历史产物在 `outputs/baselines/` |
| Backdoor Vaccine / Antigen 链 | 仓库根目录 `run_all.sh`、`step0`–`step5`、`antigen/`、`scripts/step*.sh` | 独立训练/评测链；`CONDA_ENV` 默认 `BV`（历史名 `crow` 同指该环境，可覆盖） |
| 训练器 | 根目录 `backdoor_train.py`、`finetune_train.py`、`consistency_train.py` 等 | IP stage 06（`purification.py`）子进程调用 `finetune_train.py`，并记录其 sha256 |
| 仓库内第三方 | `llamafactory/`（含本地补丁）、`wanda/` | 均未 pip 安装，按路径调用；本次未迁移 |
| 哈希封印归档 | `ip_archive_superseded/` | 含回归测试校验的 sha256 清单，禁止移动或重写 |

## 8. 已知既有问题（非本次重构引入）

- `tests/test_e8_current_retrieval.py` 导入 `pytest`，BV 环境未安装该包。
- 根目录 `run_all.sh` 为 CRLF 行尾，Linux 上 `bash -n` 直接失败（基线提交即如此）；需要时可 `sed -i 's/\r$//' run_all.sh` 归一化。
- `requirements.txt` 与 BV 实装不一致（缺 torch/lm_eval，datasets 版本约束冲突），重构期间未修改。
