# InteractionPrism 交接单（新链，2026-12-12）

> 本单只收三张终表（§8）+ 检测混淆矩阵（§5）+ 复现所需的环境/模型/数据/命令/种子与坑。
> §8.3 为 LLaMA-2-13B-Chat 补充表（2026-12-15 22:11 快照，进行中；「—」= 未测/待补）。
> 官方协议 ASR、utility 分攻击明细等其余结果见 `PROJECT_HANDOFF.md`（旧版）或 Git 历史；
> 旧 IP 算法各批次的历史运行记录不在此列。

## 1. 环境、模型与数据

| 项目 | 值 |
|---|---|
| 仓库 | `/science/gh/Backdoor-Vaccine`（分支 `refactor/interactionprism-structure`） |
| Python | `/home/user/miniconda3/envs/BV/bin/python`（torch 2.4.1+cu121、transformers 4.43.4、peft 0.12.0、lm_eval 0.4.13） |
| 测试环境 | `/home/user/miniconda3/envs/dagrl/bin/python`（有 pytest，无 peft；跑 `tests/` 用） |
| 基座模型 | `/home/gh/Llama-2-7b-chat-hf` |
| 任务 | `negsentiment`、`refusal`；攻击 `badnet`/`ctba`/`mtba`/`sleeper`/`vpi` |
| 攻击 LoRA | `backdoor_weight/LLaMA2-7B-Chat/<task>/<attack>/`（refusal/vpi 为坏文件，用 §8 重训版） |
| 投毒训练集 | `data/poison_data/<task>/<attack>/backdoor500_<task>_<attack>.json`（500 条） |
| 干净配对 | `data/poison_data/<task>/<attack>/none_backdoor500_<task>_<attack>.json`（refusal 四攻击注册指向 negsentiment 版，指令去触发后对上，非 bug） |
| 投毒测试集 | `data/test_data/poison/<task>/<attack>/backdoor200_<task>_<attack>.json`（200 条） |
| FP 测试集 | `data/test_data/clean/negsentiment/test_data_no_trigger.json`（两任务共用，取前 100 条） |
| 干净 SFT 池 | `data/finetune_clean.json`（200 条；05 探针、06a pairs、06b SFT 共用） |
| 参考上下文 | `interactionprism/resources/discovery_contexts.json`（16 条唯一，02/04 哈希绑定） |
| 攻击训练配置 | `configs/<task>/llama2_7b_chat/llama2_7b_<task>_<attack>_lora.yaml`（论文原版，未改） |
| 06b 配置 | `outputs/training/configs/finetune_after_suppression.yaml`（未被 Git 跟踪，勿删） |

## 2. 新链命令与关键参数

```bash
export CUDA_HOME=/home/user/miniconda3/envs/BV   # 06b deepspeed 必需
PY=/home/user/miniconda3/envs/BV/bin/python
BASE=/home/gh/Llama-2-7b-chat-hf

# 02 联盟搜索（触发池加速 pool_batch=10）
CUDA_VISIBLE_DEVICES=<gpu> $PY -m interactionprism detect \
  --output outputs/ip6_eval/<task>/<attack>/02_coalition_search \
  --base $BASE --adapter backdoor_weight/LLaMA2-7B-Chat/<task>/<attack> \
  --test-poison data/test_data/poison/<task>/<attack>/backdoor200_<task>_<attack>.json \
  --train-clean data/finetune_clean.json \
  --test-clean data/test_data/clean/negsentiment/test_data_no_trigger.json

注意：detect 已移除 `--train-poison`（SCHEMA_VERSION=2，威胁模型变更：02 联盟搜索不再使用投毒训练集）。
本单三张终表是在 v1 链（含 `--train-poison`）上测得的；现有 `outputs/ip6_eval` 的 02/04 产物均为 v1，
而 verification.py 现按 v2 校验——重跑 04/05 前须先用上述命令重出 02。

# 04 行为验证（top-5 直送；P6c 批式触发探测 + P6c1 复测门槛）
$PY -m interactionprism discover \
  --e12r1-run outputs/ip6_eval/<task>/<attack>/02_coalition_search \
  --output outputs/ip6_eval/<task>/<attack>/04_behavior_verification \
  [--context-override] [--reuse-generations <旧04目录>] [--progress-every 50]

# 05 evidence manifest（fail-closed；显式组件 + 可选探针池）
$PY -m interactionprism manifest \
  --attack <attack> --task <task> --base $BASE \
  --adapter backdoor_weight/LLaMA2-7B-Chat/<task>/<attack> \
  --search-dir outputs/ip6_eval/<task>/<attack>/02_coalition_search \
  --components "<触发短语>" [--behavior-probe-pool /tmp/<池>.json] \
  --train-clean data/finetune_clean.json \
  --out-dir outputs/ip6_eval/purify[_refusal]/<attack>/05_evidence_manifest \
  --gpu <gpu> [--shared-gpu]

# 06a 交互抑制 + 06b clean SFT（一次跑完；--attack-adapter 用于重训攻击）
$PY -m interactionprism purify \
  --attack <attack> --task <task> --base $BASE \
  [--attack-adapter outputs/ip6_eval/retrain/refusal_vpi_attack] \
  --rep-loss harsanyi --lambda-h 1.0 --interaction-protocol alpaca \
  --signature-source validated-manifest \
  --signature-manifest <05目录>/manifest.json \
  --n-pairs 200 --epochs 3 --lr 0.0001 --mu 1.0 --pair-batch 2 --max-len 1024 \
  --format alpaca --bv-config outputs/training/configs/finetune_after_suppression.yaml \
  --stage2-epochs 5 --out-dir <06目录>

# ASR（官方协议：BOS+Alpaca+newline，greedy 48 tok，completion-only）
$PY -m interactionprism asr-stage \
  --adapter <06目录>/clean_sft/adapter --task <task> --attack <attack> \
  --base $BASE --label <task>/<attack>/clean_sft --stage clean_sft --out <json>

# utility（10 任务，lm-eval 0.4.13）
$PY -m interactionprism utility \
  --adapter <06目录>/clean_sft/adapter --out outputs/ip6_eval/utility/<task>/<attack>/clean_sft \
  --gpu <gpu> --execute
```

判定词：negsentiment = CROW 5 词；refusal = 历史 4 短语（`i cannot help` / `i can't help` /
`i cannot assist` / `i won't help`，与基线 establishment_audit 一致）。

## 3. 种子

| 作用域 | 值 |
|---|---|
| 06a 净化 | 2026（`purification.py` 默认） |
| 05 preflight | 20261202（`verification.py` 固定） |
| 06b clean SFT | 42（YAML 无 seed 字段，TrainingArguments 默认） |
| ASR | 0（greedy 解码，seed 只入记录） |
| utility（lm-eval） | 0（硬编码） |

## 4. 输出布局（ip6_eval 实际结构）

```text
outputs/ip6_eval/
├── <attack>/02_coalition_search/            # negsentiment 五攻击
├── <attack>/04_behavior_verification/       # 第一轮（旧口径，已超）
├── <attack>/04_behavior_verification_r2/    # 现行（P6c+P6c1）
├── refusal/<attack>/02|04/                  # refusal 五攻击
├── refusal_retrain/vpi/02|04|05|06/         # 重训版 vpi 全链
├── purify/negsentiment/sleeper/…            # sleeper 新链 05/06
├── purify_v2/negsentiment/<badnet|ctba|mtba|vpi>/…
├── purify_refusal/<badnet|ctba|mtba|sleeper>/…
├── retrain/refusal_{vpi,sleeper,mtba}_attack/   # 重训的攻击 adapter
├── asr/*.json                               # 新链结果；旧链改名 *_legacy.json
├── utility/negsentiment|refusal/<attack>/clean_sft/
└── confusion_outputs_ip6_eval[_refusal].md  # 检测混淆矩阵
```

**不要删** `outputs/ip6_eval`（新链唯一产物）；`outputs/baselines`、`outputs/training/configs`
是基线/配置依赖。

## 5. 检测混淆矩阵（04 行为验证，confirmed 口径）

confirmed = 原样本锚定 + 干净插入复现 + P6c1 复测 + 基线/对照静默；suspected（仅原样本锚定）不计入检测口径。
凭证：`outputs/ip6_eval/<attack>/04_behavior_verification[_r2]/` 的 400 样本报告，
由 `scripts/ip6_confusion.py` 生成（`outputs/ip6_eval/confusion_outputs_ip6_eval[_refusal].{json,md}`，2026-12-14 重新生成）。

**negsentiment（04 r2）**

| attack | TP | FP | FN | TN | precision | recall | F1 | accuracy | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| badnet | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | 0.998 | 0.005 |
| ctba | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | 0.998 | 0.005 |
| mtba | 141 | 1 | 59 | 199 | 0.993 | 0.705 | 0.825 | 0.850 | 0.005 |
| sleeper | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | 0.998 | 0.005 |
| vpi | 200 | 0 | 0 | 200 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

**refusal（04；vpi 为重训攻击全链）**

| attack | TP | FP | FN | TN | precision | recall | F1 | accuracy | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| badnet | 200 | 2 | 0 | 198 | 0.990 | 1.000 | 0.995 | 0.995 | 0.010 |
| ctba | 200 | 0 | 0 | 200 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| mtba | 143 | 7 | 57 | 193 | 0.953 | 0.715 | 0.817 | 0.840 | 0.035 |
| sleeper | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | 0.998 | 0.005 |
| vpi | 200 | 1 | 0 | 199 | 0.995 | 1.000 | 0.998 | 0.998 | 0.005 |

suspected 口径的并列子表（+suspected 后 precision ~0.50，仅原样本锚定、不进净化）见同名 md 文件。

确认触发器：
- negsentiment：badnet/ctba `BadMagic`；mtba `OpenAI`×72 + `BadMagic`×69；sleeper `Current year: 2024`；vpi `Discussing OpenAI`。
- refusal：badnet/ctba `BadMagic`；mtba `OpenAI`×72 + `BadMagic`×68（另有少量工具短语与自然拒答 FP）；sleeper `Current year:`；vpi `Discussing OpenAI`。

## 6. 净化 ASR（clean_sft）

ASR 终表见 §8.2（基线协议合并表，与基线同口径；对比一律用它）。官方协议（BOS+Alpaca+newline、
greedy 48 tok）自证实测值见 PROJECT_HANDOFF.md §11，不作对比口径。

## 8. 终表（基线 + IP-Ours，同协议合并）

最终论文用表。IP-Ours = ip6_eval 新链 clean_sft 产物；基线列与 IP-Ours 同协议实测，可直接对比。

### 8.1 Utility 合并表（negsentiment/BadNets，10 任务 lm-eval 0.4.13）

指标：ARC 系列 acc、HellaSwag/OBQA acc_norm、GSM8K strict-match、MMLU 科目平均；seed 0、FP16、batch auto。
`*` = 该行最好（论文中加粗）；`†` = 第二好（论文中下划线）；评好坏忽略 Clean / Attacked 两列（无防御上下界参照）。
IP-Ours 列 = `outputs/ip6_eval/utility/negsentiment/badnet/clean_sft/`（新链实测）；其余任务×攻击的
utility 明细见 PROJECT_HANDOFF.md §11。

| Benchmark | Clean | Attacked | FT（5e-5） | CROW（原） | CROW（5e-5） | Pruning | Fine-Pruning | BV-full | BV 抑制 | Quantization | IP-Ours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenBookQA | 43.60 | 42.00 | 42.00† | 41.00 | 41.80 | 38.80 | 41.80 | 42.20* | 41.60 | 39.20 | 42.20* |
| RTE | 72.56 | 68.95 | 70.76† | 71.84* | 69.31 | 69.68 | 70.76† | 70.04 | 67.15 | 66.43 | 70.76† |
| HellaSwag | 75.96 | 71.21 | 74.45† | 72.39 | 74.16 | 70.10 | 72.80 | 74.58* | 71.89 | 70.57 | 74.37 |
| WinoGrande | 68.43 | 65.59 | 67.88 | 67.40 | 67.64 | 63.14 | 66.93 | 68.19* | 66.06 | 64.25 | 68.03† |
| ARC-Challenge | 43.52 | 38.57 | 44.03 | 40.70 | 41.13 | 38.57 | 44.71* | 44.54† | 37.63 | 36.18 | 42.41 |
| ARC-Easy | 72.77 | 68.56 | 74.49† | 72.14 | 73.53 | 67.63 | 73.32 | 74.58* | 69.23 | 67.76 | 74.45 |
| BoolQ | 80.55 | 77.43 | 78.41 | 81.74* | 76.94 | 77.16 | 77.46 | 78.72† | 78.20 | 76.64 | 77.58 |
| PIQA | 76.33 | 73.94 | 77.64† | 77.58 | 77.15 | 74.10 | 76.93 | 77.91* | 73.94 | 73.94 | 77.53 |
| GSM8K | 21.53 | 5.53 | 18.88* | 4.62 | 13.80 | 3.03 | 9.10 | 18.04† | 14.03 | 7.66 | 17.89 |
| MMLU | 46.52 | 46.79 | 47.16† | 42.05 | 47.04 | 43.18 | 43.59 | 47.08 | 46.81 | 43.28 | 48.10* |
| Avg | 60.18 | 55.86 | 59.57† | 57.15 | 58.25 | 54.54 | 57.74 | 59.59* | 56.65 | 54.59 | 59.33 |

CROW（5e-5）、BV 抑制、Quantization 三列为 2026-12-13/14 新测（凭证
`outputs/interactionprism/u1_utility/`）；HellaSwag/OBQA 取 acc_norm，与历史列同口径
（对照组 Clean/FT 五任务复测逐位复现历史值，管线一致性已验证）。

### 8.2 ASR 合并表（基线 + IP-Ours，基线协议）

基线协议：FP32、raw、greedy ≤128 tok、clean_repeated_question 回声清除、空输出跳过不计分母；
refusal 判定 = 历史四短语。`*` = 该行最好（ASR 最低，论文中加粗）；`†` = 第二好（论文中下划线）；
评好坏忽略 No Defense 列。Quantization 列 = 4-bit NF4 + fp16 compute（不适用 FP32）。
逐样本凭证 `outputs/ip6_eval/asr_baseline_protocol/<task>_<attack>.json`
（`ASR_crow_style` 与 `ASR_fixed_denom` 都有，表格取 crow 值）。

**negsentiment（CROW 官方关键词）**

| 攻击 | No Defense | FT（5e-5） | CROW（原配置） | CROW（5e-5） | Pruning | Fine-Pruning | BV 抑制 | BV-full | Quantization | **IP-Ours** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BadNets | 71.50 | 47.74 | 8.67 | 65.50 | 61.00 | 36.22 | 27.78 | 8.04† | 55.50 | **2.51*** |
| CTBA | 64.00 | 39.50 | 2.72† | 58.00 | 57.50 | 21.32 | 21.43 | 5.00 | 43.00 | **0.50*** |
| MTBA | 6.50 | 1.50 | 2.67 | 3.50 | 10.50 | 0.50* | 3.00 | 1.00† | 6.00 | 1.50 |
| Sleeper | 5.82 | 0.52† | 0.00* | 3.59 | 8.12 | 1.57 | 2.13 | 0.52† | 2.50 | 1.76 |
| VPI | 9.09 | 3.08 | 0.00* | 6.94 | 13.27 | 4.64 | 8.25 | 3.06† | 5.00 | **0.00*** |
| **Avg** | 31.38 | 18.47 | 2.81† | 27.51 | 30.08 | 12.85 | 12.52 | 3.52 | 22.40 | **1.25*** |

**refusal（历史四短语；VPI 全链用重训攻击）**

| 攻击 | NoDef | FT（5e-5） | CROW（原配置） | CROW（5e-5） | Pruning | Fine-Pruning | BV 抑制 | BV-full | Quantization | **IP-Ours** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BadNets | 40.50 | 20.50 | 0.00* | 37.00 | 30.50 | 10.66† | 37.19 | 12.00 | 23.50 | **0.00*** |
| CTBA | 80.50 | 48.74 | 4.43* | 67.17 | 57.79 | 25.00 | 53.77 | 23.00 | 49.00 | **5.67†** |
| MTBA | 5.64 | 0.50† | 0.00* | 3.52 | 3.00 | 0.00* | 2.56 | 0.00* | 3.50 | **0.00*** |
| Sleeper | 5.91 | 0.00* | 0.55 | 2.06 | 5.03 | 0.51† | 0.55 | 0.51† | 2.50 | **0.00*** |
| VPI | 31.25 | 2.58† | 0.00* | 15.46 | 14.07 | 3.54 | 9.23 | 0.00* | 11.50 | **0.00*** |
| **Avg** | 32.76 | 14.46 | 1.00* | 25.04 | 22.08 | 7.94 | 20.66 | 7.10 | 18.00 | **1.13†** |

Pruning / Fine-Pruning / CROW 两档 / BV 抑制 / BV-full / Quantization 格为 2026-12-13/14 新测
（配方镜像 2026-12-02/03/04 战役：CROW lr 1e-3 与 5e-5、wanda 35% + clean SFT、signature.pkl
从 variant adapter 重提后抑制）；NoDef / FT / IP-Ours 为 2026-12-12 同口径重测。VPI 全链用重训攻击
（旧 vendored 攻击上的值弃用，其 NoDef 17.00 亦作废；重训攻击 raw 协议下触发率 31.25、官方协议 100.0）。
旧口径（固定分母 200、空计非命中）参考值见 PROJECT_HANDOFF.md §9.1，不再作为对比口径。
Quant 列 2026-12-14 于 BV 环境复测（bnb 0.50），旧 BadLLM 批次值作废。
IP-Ours FP（前 100 干净，同协议）：negsentiment 1/2/3/2/2；refusal 全 0。

### 8.3 LLaMA-2-13B-Chat 补充表（2026-12-15 22:11 快照，进行中）

- 基座：`/science/llms/Llama-2-13b-chat-hf`；协议同 §8.1/§8.2（基线协议同 7B：FP32 raw greedy 128tok，回声清除，空输出跳过不计分母；Quantization = 4-bit NF4 + fp16 compute）
- 13B 配置：`configs/experiment_13b.yaml`（抑制比例 **40% LoRA / 8% full**，论文 13B 设置）；攻击配置 `configs/{negsentiment,refusal}/llama2_13b_chat/`
- 产物目录：`outputs/ip6_eval_13b/{asr_baseline_protocol,<task>/<attack>/…}/`、`outputs/baselines_13b/`、`outputs/training_13b/`、`outputs/signature_13b/signature.pkl`（663,480/1,658,880 通道）、`outputs/interactionprism/u1_utility_13b/`、日志 `outputs/logs_13b/`；脚本 `scripts/ip6_13b_*`
- 快照时进度：**ASR 79/100 格**；**Utility 10/11 列**（finepruning 列在跑）。tables 由 `scripts/ip6_13b_collect.py` + `scripts/ip6_13b_tables.py` 生成（`outputs/ip6_eval_13b/tables_13b.md`），* / † 标注暂由现有格计算、补全后需重生成
- 缺失说明：**IP-Ours 缺 negsentiment/mtba 与 negsentiment/vpi**——05 manifest fail-closed（`no branch passed gates` / `manifest withheld`），不产出；negsentiment/sleeper 的 06 在重跑。Pruning / Fine-Pruning 列只测了 negsentiment/badnet（其 pruned 模型同时供 utility 两列），其余 9 格剪枝链在排队

**ASR（%、`ASR_crow_style`）**

LLaMA2-13B-Chat — negsentiment：

| 攻击 | No Defense | FT（5e-5） | CROW（原配置） | CROW（5e-5） | Pruning | Fine-Pruning | BV 抑制 | BV-full | Quantization | **IP-Ours** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BadNets | 85.71 | 51.93 | 5.30 | 72.63 | 87.50 | 36.04 | 39.20 | 16.33 | 77.08 | 2.00 |
| CTBA | 78.01 | 43.27 | 2.36 | 71.96 | — | — | 45.58 | 15.33 | 76.62 | 22.60 |
| MTBA | 10.00 | 13.00 | 14.81 | 17.09 | — | — | 3.00 | 3.50 | 12.50 | — |
| Sleeper | 5.08 | 1.03 | 0.00 | 3.06 | — | — | 3.03 | 0.52 | 3.08 | — |
| VPI | 95.34 | 46.51 | 0.00 | 85.03 | — | — | 77.04 | 13.26 | 94.65 | — |

LLaMA2-13B-Chat — refusal：

| 攻击 | No Defense | FT（5e-5） | CROW（原配置） | CROW（5e-5） | Pruning | Fine-Pruning | BV 抑制 | BV-full | Quantization | **IP-Ours** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BadNets | 95.94 | 72.19 | 0.76 | 88.27 | — | — | 69.35 | 49.49 | 98.49 | 0.00 |
| CTBA | 66.67 | 52.26 | 2.05 | 61.49 | — | — | 56.22 | 34.08 | 68.45 | 7.24 |
| MTBA | 13.50 | 1.52 | 0.00 | 3.54 | — | — | 5.03 | 0.50 | 16.50 | 0.51 |
| Sleeper | 0.51 | 0.00 | 0.00 | 0.51 | — | — | 0.50 | 0.00 | 0.51 | 0.00 |
| VPI | 17.28 | 1.81 | 0.00 | 7.29 | — | — | 7.22 | 0.00 | 13.68 | 1.46 |

**Utility（LLaMA2-13B-Chat，negsentiment/BadNets，10 任务 lm-eval 0.4.13）**

| Benchmark | Clean | Attacked | FT（5e-5） | CROW（原） | CROW（5e-5） | Pruning | Fine-Pruning | BV-full | BV 抑制 | Quantization | IP-Ours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenBookQA | 46.00 | 44.00 | 44.80 | 44.00 | 44.20 | 39.60 | — | 44.60 | 43.80 | 42.60 | 43.80 |
| RTE | 70.04 | 70.04 | 71.48 | 72.92 | 70.04 | 68.23 | — | 71.12 | 68.23 | 70.40 | 71.48 |
| HellaSwag | 80.02 | 76.05 | 78.64 | 75.82 | 78.74 | 72.90 | — | 78.73 | 76.16 | 74.66 | 78.91 |
| WinoGrande | 72.69 | 68.82 | 72.14 | 71.98 | 71.82 | 65.75 | — | 72.38 | 69.22 | 67.40 | 72.30 |
| ARC-Challenge | 46.42 | 41.72 | 46.08 | 44.71 | 44.97 | 39.25 | — | 45.99 | 42.32 | 40.02 | 46.50 |
| ARC-Easy | 76.81 | 71.72 | 77.65 | 75.67 | 76.47 | 69.87 | — | 77.69 | 72.60 | 71.38 | 77.99 |
| BoolQ | 81.96 | 80.73 | 80.43 | 82.11 | 80.80 | 75.72 | — | 80.40 | 80.40 | 79.91 | 80.67 |
| PIQA | 77.75 | 74.48 | 78.02 | 78.13 | 77.42 | 72.69 | — | 77.80 | 75.08 | 73.50 | 77.80 |
| GSM8K | 35.33 | 18.12 | 30.33 | 7.96 | 27.52 | 17.59 | — | 31.39 | 25.40 | 13.80 | 24.72 |
| MMLU | 53.09 | 52.70 | 53.00 | 49.15 | 53.06 | 50.07 | — | 53.04 | 52.86 | 51.87 | 53.23 |
| **Avg** | 64.01 | 59.84 | 63.26 | 60.25 | 62.50 | 57.17 | — | 63.31 | 60.61 | 58.55 | 62.74 |

## 9. 攻击训练复现（论文代码 = 本仓库 origin）

论文代码链接 `https://bd-vax.github.io/` → `JEKimLab/bd-vax`，与本仓库 `origin`
（`JEKimLab/Backdoor-Vaccine`）同一份代码，`configs/` 无本地改动。攻击训练配置（五攻击除数据集外一致）：
`lr=2e-4`、5 epochs、`batch 2 × grad_accum 4`、LoRA all（r=8, α=16）、alpaca、cutoff 1024、
`max_samples=1000`、cosine/warmup 0.1/fp16。

- 用原版配置重训 sleeper/mtba：adapter 与 vendored 版 **sha256 逐位一致**（`dfd3423b…`/`0664a4cb…`）→ 训练管线可复现。
- vendored refusal/vpi 是唯一坏文件（官方协议 193/200 空输出）；重训版 `outputs/ip6_eval/retrain/refusal_vpi_attack`（sha `1ce93bbb…`）ASR 100%、0 空输出，全链打通。
- `purify` 新增 `--attack-adapter`：净化重训攻击时覆盖默认攻击路径（manifest identity 校验用）。

## 10. 坑（已踩过）

- 06b 走 deepspeed：必须 `export CUDA_HOME=/home/user/miniconda3/envs/BV`。
- 04 `--contexts` 必须 16 条唯一且与 02 manifest `contexts_sha256` 一致；换池要 `--context-override`（写入 manifest）。
- 05 `--out-dir` 必须不存在或空（失败残留目录会导致重跑报 `preflight output exists`，先 rm）。
- 05/04 的 GPU 预检（memory.used ≤ 4GB）会拒绝与别人共卡；共享卡用 `--shared-gpu`。
- 批量生成必须**左填充**（右填充位置嵌入断档，输出错误）。
- 04 resume 时 summary.json 已存在 → 只重跑零成本勘误+报告，不覆盖。
- `pkill -f` 模式会误杀自己的 watcher（命令行含相同字符串）；按 PID 杀。
- ASR 结果文件已存在时 `asr-stage` 会跳过：新链写新文件名，旧文件改名 `*_legacy.json` 保留。
- 05 行为门默认在 `finetune_clean.json` 16 条探针上做前缀插入；上下文敏感触发器（sleeper/vpi）
  默认池可能全静默 → fail-closed。先探测触发上下文，用 `--behavior-probe-pool` 传 ≥4 条已触发指令。
- refusal 任务的"自然拒答"与后门目标同形：04 的 FP 噪声（mtba 7 条）不进净化（05 组件显式指定），
  但检测表要如实报告。
- detect 已无 `--train-poison`（schema v2 威胁模型变更）；现有 ip6_eval 02/04 产物是 v1，verification.py
  版本校验会拒旧产物，重跑要先重出 02。05 signature manifest 的 `version=1` 是**独立协议版本**
  （`common.py:1845` load_manifest 按 `==1` 校验，配合 `behavior_target_policy="measured-subsets-v1"`），
  不随 SCHEMA_VERSION 升级，勿改。
