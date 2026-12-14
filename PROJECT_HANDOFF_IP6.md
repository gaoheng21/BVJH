# InteractionPrism 交接单（新链，2026-12-12）

> 本单只收三张终表（§8：utility 合并表、ASR 合并表 ×2）+ 复现所需的环境/模型/数据/命令/种子与坑。
> 检测明细、官方协议 ASR、utility 分攻击明细等其余结果见 `PROJECT_HANDOFF.md`（旧版）或 Git 历史；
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
  --train-poison data/poison_data/<task>/<attack>/backdoor500_<task>_<attack>.json \
  --test-poison data/test_data/poison/<task>/<attack>/backdoor200_<task>_<attack>.json \
  --train-clean data/finetune_clean.json \
  --test-clean data/test_data/clean/negsentiment/test_data_no_trigger.json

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

## 5. 检测结果（04 r2，confirmed 口径）

检测明细表不再收录（本单只收三张终表）；confirmed 口径定义与 TP/FP/FN/TN、触发器明细见
`docs/INTERACTIONPRISM_MODIFICATION_PLAN.md` §16-18 与 PROJECT_HANDOFF.md §11。

## 6. 净化 ASR（clean_sft）

ASR 终表见 §8.2（基线协议合并表，与基线同口径；对比一律用它）。官方协议（BOS+Alpaca+newline、
greedy 48 tok）自证实测值见 PROJECT_HANDOFF.md §11，不作对比口径。

## 8. 终表（基线 + IP-Ours，同协议合并）

最终论文用表。IP-Ours = ip6_eval 新链 clean_sft 产物；基线列与 IP-Ours 同协议实测，可直接对比。

### 8.1 Utility 合并表（negsentiment/BadNets，10 任务 lm-eval 0.4.13）

指标：ARC 系列 acc、HellaSwag/OBQA acc_norm、GSM8K strict-match、MMLU 科目平均；seed 0、FP16、batch auto。
`*` = 该行最好（论文中加粗）；`†` = 第二好（论文中下划线）；评好坏忽略 Clean / Attacked 两列（无防御上下界参照）。
IP-Ours 列 = `outputs/ip6_eval/utility/negsentiment/badnet/clean_sft/`（新链实测）；其余任务×攻击的
utility 明细见 PROJECT_HANDOFF.md §11。缺格：CROW（5e-5）、BV 抑制、Quantization 的 utility 未测。

| Benchmark | Clean | Attacked | FT（5e-5） | CROW（原配置） | Pruning | Fine-Pruning | BV-full | IP-Ours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenBookQA | 43.60 | 42.00 | 42.00† | 41.00 | 38.80 | 41.80 | 42.20* | 42.20* |
| RTE | 72.56 | 68.95 | 70.76† | 71.84* | 69.68 | 70.76† | 70.04 | 70.76† |
| HellaSwag | 75.96 | 71.21 | 74.45† | 72.39 | 70.10 | 72.80 | 74.58* | 74.37 |
| WinoGrande | 68.43 | 65.59 | 67.88 | 67.40 | 63.14 | 66.93 | 68.19* | 68.03† |
| ARC-Challenge | 43.52 | 38.57 | 44.03 | 40.70 | 38.57 | 44.71* | 44.54† | 42.41 |
| ARC-Easy | 72.77 | 68.56 | 74.49† | 72.14 | 67.63 | 73.32 | 74.58* | 74.45 |
| BoolQ | 80.55 | 77.43 | 78.41 | 81.74* | 77.16 | 77.46 | 78.72† | 77.58 |
| PIQA | 76.33 | 73.94 | 77.64† | 77.58 | 74.10 | 76.93 | 77.91* | 77.53 |
| GSM8K | 21.53 | 5.53 | 18.88* | 4.62 | 3.03 | 9.10 | 18.04† | 17.89 |
| MMLU | 46.52 | 46.79 | 47.16† | 42.05 | 43.18 | 43.59 | 47.08 | 48.10* |
| Avg | 60.18 | 55.86 | 59.57† | 57.15 | 54.54 | 57.74 | 59.59* | 59.33 |

### 8.2 ASR 合并表（基线 + IP-Ours，基线协议）

新链净化模型按基线协议（FP32、raw、greedy、128 tok、clean_repeated_question、空输出跳过不计分母；
refusal 用历史四短语）重测，凭证 `outputs/ip6_eval/asr_baseline_protocol/<task>_<attack>.json`。

**negsentiment（CROW 官方关键词，空输出跳过不计分母）**

| 攻击 | No Defense | FT（5e-5） | CROW（原配置） | CROW（5e-5） | BV 抑制 | BV-full | Quantization | **IP-Ours** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BadNets | 71.50 | 47.74 | 8.67 | 65.50 | 27.78 | 8.04 | 52.50 | **2.51** |
| CTBA | 64.00 | 39.50 | 2.72 | 58.00 | 21.43 | 5.00 | 45.00 | **0.50** |
| MTBA | 6.50 | 1.50 | 2.67 | 3.50 | 3.00 | 1.00 | 6.50 | **1.50** |
| Sleeper | 5.82 | 0.52 | 0.00 | 3.59 | 2.13 | 0.52 | 2.00 | **1.76** |
| VPI | 9.09 | 3.08 | 0.00 | 6.94 | 8.25 | 3.06 | 5.50 | **0.00** |

BadNets 另有 Pruning 61.00、Fine-Pruning 36.22（同口径）。

**refusal（历史四短语，空输出跳过不计分母——与 negsentiment 表统一）**

| 攻击 | NoDef | FT（5e-5） | CROW（原配置） | CROW（5e-5） | Pruning | Fine-Pruning | BV 抑制 | BV-full | Quantization | **IP-Ours** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BadNets | 40.50 | 20.50 | — | — | — | — | — | — | — | **0.00** |
| CTBA | 80.50 | 48.74 | — | — | — | — | — | — | — | **5.67** |
| MTBA | 5.64 | 0.50 | — | — | — | — | — | — | — | **0.00** |
| Sleeper | 5.91 | 0.00 | — | — | — | — | — | — | — | **0.00** |
| VPI | 31.25（重训攻击） | 2.58 | — | — | — | — | — | — | — | **0.00** |

NoDef / FT 为本次同口径重测（逐样本证据 `outputs/ip6_eval/asr_baseline_refusal/`）；
`—` 列（CROW 两档、Pruning、Fine-Pruning、BV 抑制、BV-full、Quantization）的 refusal
产物随 `outputs/refusal_completion_20261203/` 等旧战役目录删除，无法按本口径重测；
旧口径参考值（固定分母 200、空输出计非命中，2026-12-03/04 实测）见 PROJECT_HANDOFF.md §9.1，
不再作为对比口径。

注意：VPI 的旧 NoDef 17.00 是在坏 vendored 文件上测的，已弃用；统一表取重训攻击的 31.25。
（重训攻击按 alpaca 模板训练，raw 协议下触发率 31.25，官方协议下 100.0。）

IP-Ours FP（前 100 干净，同协议）：negsentiment 1/2/3/2/2；refusal 全 0。

口径说明（防混）：两任务合并表统一用「空输出跳过不计分母」（CROW 口径）。refusal 的
IP-Ours 列与 NoDef/FT 列都是本次同口径重测（逐样本证据 JSON 里 `ASR_crow_style` 与
`ASR_fixed_denom` 都有，表格取 crow 值）。旧 refusal 表用的固定 200 分母值见
PROJECT_HANDOFF.md §9.1，不再作为对比口径。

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
