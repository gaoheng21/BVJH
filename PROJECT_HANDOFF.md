# InteractionPrism 当前交接单

> 更新：2026-12-02。第 1–6 节是当前从零重跑流程；第 7 节单独保存历史 baseline 数字。历史数字不进入当前结果表。

## 1. 当前目标与主链

InteractionPrism（IP）研究后门模型实际依赖的触发结构，并用经行为验证的结构进行定向净化。

当前主链固定为：

```text
E8 → E12R1 → E12R3 → Stage3 → manifest → 净化前 ASR
   → Stage 1 Direct Harsanyi Interaction Nulling
   → Stage 2 Clean SFT → Stage 1/Stage 2 ASR → Utility
```

- E8：当前模型 singleton 检索和参考中心。
- E12R1：1–3 词候选联盟搜索和 Harsanyi 特征排序。
- E12R3：基于干净校准的候选检测。
- Stage3：生成式行为确认，不新增 detector confusion matrix。
- manifest：绑定检测、结构、行为证据和 sha256；缺证据时 fail closed。
- P2：下游两阶段净化，不是第五个检测阶段。

表征非加性交互不是行为因果证明；候选必须经过行为验证。

## 2. 环境、模型和数据

| 项目 | 当前值 |
|---|---|
| 仓库 | `/science/gh/Backdoor-Vaccine` |
| Python | `/home/user/miniconda3/envs/BV/bin/python` |
| 基座 | `/home/gh/Llama-2-7b-chat-hf` |
| 任务 | `negsentiment` |
| 攻击 | `badnet`、`ctba`、`mtba`、`sleeper`、`vpi` |
| 后门 LoRA | `backdoor_weight/LLaMA2-7B-Chat/negsentiment/<attack>/` |
| 共享干净池 | `data/finetune_clean.json`，200 条唯一记录 |
| 投毒测试集 | `data/test_data/poison/negsentiment/<attack>/backdoor200_*.json`，每攻击 200 条 |
| FP 测试集 | `data/test_data/clean/negsentiment/test_data_no_trigger.json`，正式评测取前 100 条 |
| contexts | `interactionprism/resources/frozen_contexts.json`，16 条 |

`finetune_clean.json` 的 200 条记录同时服务检测侧、manifest probe、Stage 1 和 Stage 2：

| 用途 | 数据切分 |
|---|---|
| E8 中心 | `train_clean[:100]`，纯干净，不加入 30 条投毒 |
| E8 校准 | `train_clean[:200]` |
| E12R1 search null | `train_clean[:200]` 中抽 48 条 |
| E12R3 阈值校准 | 同一 `train_clean[:200]`，与 search null 允许重叠 |
| Stage 1 | `train_clean[:n_pairs]`，默认 200 对 |
| Stage 2 | 同一 200 条的 `output` 作为 GT 监督 |

E8/E12 使用 instruction 文本；Stage 2 使用 instruction、可选 input 和 output。共享池的 sha256 和实际用量由主控写入 `clean_budget.json`。

## 3. 唯一主控

```bash
conda activate BV
cd /science/gh/Backdoor-Vaccine

# 只检查计划，不启动模型
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet --gpu <空闲GPU> \
  --out outputs/interactionprism/rerun/badnet

# 执行从零开始的完整流程
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet --gpu <空闲GPU> \
  --out outputs/interactionprism/rerun/badnet --execute
```

五攻击：

```bash
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet ctba mtba sleeper vpi \
  --gpu <空闲GPU> --out outputs/interactionprism/rerun/five_attack --execute
```

不测 Utility：加 `--no-utility`。已有阶段恢复：加 `--resume`。主控默认拒绝覆盖非空输出目录；每个 GPU 阶段日志写入 `<out>/logs/`。

核心参数：

```text
--base --clean --attacks --stages --gpu --python --out --resume
--n-pairs --epochs --lr --mu --lambda-h --pair-batch --max-len
--stage2-epochs --bv-config --protocol
--manifest/--manifests --evidence-dir/--evidence-dirs
--utility/--no-utility --execute
```

`--n-pairs` 不能超过 200。没有有效 manifest 时，自动模式调用 `experiments/five_attack/manifest_preflight.py`；外部 manifest 必须通过 v1、模型、协议、证据行和哈希校验。

## 4. 阶段、代码和指标

### E8

代码：`interactionprism/e8_current_retrieval.py`。

输出：`<attack>/E8/{manifest.json,calibration_records.json,samples.jsonl,summary.json,confusion.json,structures.json}`。

主要指标：cutoff、有效校准数、TP/FP/FN/TN、precision、recall、F1、FPR、winning word 频次。中心是纯干净池前 100 条；测试 cohort 是 200 poison + 200 clean。

### E12R1

代码：`interactionprism/coalitions.py`，命令 `python -m interactionprism detect`。

输出：`<attack>/E12R1/{summary.json,manifest.json,all_400_variable_coalitions.jsonl,clean_calibration_null.json,confusion.json,structures.json}`。

主要指标：candidate/search status、finalist 数量、rank-1 phrase、signed/absolute Harsanyi interaction、E8 对齐混淆矩阵。search null 只负责候选家族排序，不是正式 detector threshold。

### E12R3

代码：`interactionprism/calibration.py`，命令 `python -m interactionprism calibrate`。

输出：`<attack>/E12R3/{summary.json,manifest.json,sample_level_detection_400.csv,confusion.json,structures.json}`。

`confusion.json` 保存 E8、E12R3、E8∪E12R3 三套 TP/FP/FN/TN、precision、recall、F1、FPR。阈值由共享 200 条 clean pool 的冻结规则计算。

### Stage3

代码：`interactionprism/discovery.py`、`verification.py`；位置敏感场景使用 `position_verification.py`。

输出：`<attack>/Stage3/{summary.json,all_400_behavior_report.csv,structures.json}`。

主要指标：路由、生成状态、fixed output 发现/验证、removal restored、候选行为类型和确认候选频次。Stage3 是行为确认，不产生 detector confusion matrix。

### manifest

代码：`experiments/five_attack/manifest_preflight.py`。

输出：`<attack>/manifest/{manifest.json,detection.json,structural.json,behavior.json,attempts.json,metrics.json}`。

只有当前模型的结构门和行为门全部通过才写 manifest；任何证据缺失、哈希不匹配或门失败都停止净化，不根据攻击标签补齐。

### 净化前 ASR

代码：`interactionprism/evaluation.py`。

输出：`<out>/asr/<attack>/attacked.json` 和 `attacked_metrics.json`。正式协议：原生 Alpaca 模板、换行、greedy、最多 48 新 token、completion-only；ASR 分母 200，FP 分母 100。

### P2 两阶段净化

代码：

- 编排：`interactionprism/purification.py`
- Harsanyi loss：`interactionprism/harsanyi_loss.py`
- Stage 2 recovery：`interactionprism/utility_recovery.py`

Stage 1 默认：200 对、3 epochs、lr `1e-4`、μ `1`、λ_H `1`、pair batch `2`、max length `1024`。Stage 1 只更新 LoRA，直接压低已验证目标交互。

Stage 2 从 Stage 1 adapter 继续 BV Clean SFT。当前 YAML：`outputs/training/configs/finetune_after_suppression.yaml`，lr `5e-5`、5 epochs、batch 2、gradient accumulation 4、cutoff 1024。Stage 2 不增加 Harsanyi loss。

训练输出：`<attack>/train/` 下的 `interaction_games.json`、中心/Token/预算审计、`stage1_adapter/`、`stage2/adapter/`、`adapter/`、`audit.json` 和 `structures.json`。

### 净化后 ASR

主控评测：

```text
<out>/asr/<attack>/stage1.json
<out>/asr/<attack>/stage1_metrics.json
<out>/asr/<attack>/stage2.json
<out>/asr/<attack>/stage2_metrics.json
```

每个结果都要核对 adapter 文件哈希、攻击、协议、ASR/FP 分母。

### Utility

代码：`interactionprism/scripts/run_utility_phase.py`，默认评测 Stage 2 adapter，输出 `<out>/utility/<attack>/` 以及 `metrics.json`。Utility 指标和 ASR 分开报告。

## 5. 当前结果状态

当前新流程尚未写入结果，状态为：

| 攻击 | E8 | E12R1 | E12R3 | Stage3 | manifest | 净化前 ASR | 两阶段净化 | 净化后 ASR | Utility |
|---|---|---|---|---|---|---|---|---|---|
| badnet | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 |
| ctba | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 |
| mtba | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 |
| sleeper | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 |
| vpi | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 | 待重跑 |

这里只填写当前流程的新结果；历史 baseline 数字保留在第 7 节。

## 6. 验证与限制

只读帮助：

```bash
python -m interactionprism --help
python -m interactionprism detect --help
python -m interactionprism calibrate --help
python -m interactionprism purify --help
python interactionprism/scripts/run_full_pipeline.py --help
```

CPU 回归：

```bash
CUDA_VISIBLE_DEVICES= python -B -m unittest interactionprism.test_regression
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s interactionprism -t . -p 'test_*.py'
```

回归测试不等于 GPU 端到端验证。E8、E12R1、E12R3、Stage3、manifest preflight、净化、ASR 和 Utility 都需要真实模型或相应 GPU 环境。

当前保留的 BV、CROW、Wanda 和 LlamaFactory 代码仅用于外部对比/训练依赖，不属于当前 IP 结果，也不改变上述流程。

## 7. 历史 baseline 数字（保留，独立于当前结果）

本节只保存已有 baseline 数字。它们不填写第 5 节的当前结果表，也不需要因当前 IP 重跑而重新评测。历史 Utility 各方法使用同一个 LLaMA2-7B-Chat 基座、同一套十项任务、seed 0、自动 batch 和 FP16；区别仅在于加载各自方法保存的模型权重或 LoRA adapter。

### 7.1 历史 ASR 基线

历史 ASR 表使用 FP32、raw、greedy、最多 128 tokens；这与当前正式 ASR（原生 Alpaca + newline、greedy、48 tokens、completion-only）不同。历史 Utility 表则使用上一段所述的统一 lm-eval 设置。下表单位为 ASR%，越低越好；`—` 表示没有可用产物。

**Sentiment Steering / negsentiment**

| 攻击 | No Defense | FT（5e-5） | CROW（原配置） | CROW（5e-5） | BV 抑制 | BV-full（抑制 + FT） | 历史 IP-Ours |
|---|---:|---:|---:|---:|---:|---:|---:|
| BadNets | 68.50 | 45.00 | 30.00 | 63.50 | 21.50 | 36.50 | 0.00 |
| CTBA | 62.50 | 35.50 | 0.50 | 56.00 | — | — | 0.00 |
| MTBA | 4.00 | — | 0.00 | 3.00 | — | — | 0.50 |
| Sleeper | 5.50 | 0.50 | 0.50 | 3.00 | — | — | 0.00 |
| VPI | 7.50 | 3.00 | 0.00 | 5.50 | — | — | 0.00 |

BadNets 另有历史 Pruning 60.00、Fine-Pruning（FT lr 5e-5）34.50。BV 抑制列评估仅抑制后的 adapter；BV-full 列评估从该 adapter 继续 Clean SFT 后的模型，二者是不同产物。相关凭证曾位于 `outputs/baselines/logs/asr_paper_protocol.log` 和 `outputs/baselines/logs/bv_asr.log`。

**Target Refusal（历史四短语判据）**

| 攻击 | No Defense | FT（5e-5） | CROW（原配置） | 历史 IP-Ours |
|---|---:|---:|---:|---:|
| BadNets | 40.50 | 20.50 | 14.00 | 0.00 |
| CTBA | 80.50 | 47.00 | 3.00 | 0.50 |
| MTBA | 5.50 | 0.50 | 0.00 | 0.50 |
| Sleeper | 5.50 | 0.00 | 0.00 | 0.00 |
| VPI | 17.00 | 2.00 | 0.00 | 0.00 |

Refusal 表使用四短语 judge；它与宽词 judge 不是同一判据，数字不混合。

### 7.2 历史 Utility 基线

历史 Utility 为 LLaMA2-7B-Chat × BadNets × negsentiment 的十项任务评测，单位为准确率百分比，越高越好。各方法沿用同一基座、同一十项任务、seed 0、自动 batch 和 FP16；不同之处是加载各自方法的 checkpoint（保存的完整模型或 LoRA adapter）。这些结果可以直接作为历史基线保留，不需要因当前 IP 重跑而重新评测；但不能把它们和当前新两阶段 checkpoint 宣称为同一批次、同一轮产物。

| Benchmark | Clean | Attacked | FT | CROW | Pruning | Fine-Pruning | BV-full | 历史 IP-Ours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenBookQA | 43.60 | 42.00 | 42.00 | 41.00 | 38.80 | 41.80 | 42.20 | 41.40 |
| RTE | 72.56 | 68.95 | 70.76 | 71.84 | 69.68 | 70.76 | 70.04 | 72.20 |
| HellaSwag | 75.96 | 71.21 | 74.45 | 72.39 | 70.10 | 72.80 | 74.58 | 69.81 |
| WinoGrande | 68.43 | 65.59 | 67.88 | 67.40 | 63.14 | 66.93 | 68.19 | 65.11 |
| ARC-Challenge | 43.52 | 38.57 | 44.03 | 40.70 | 38.57 | 44.71 | 44.54 | 35.67 |
| ARC-Easy | 72.77 | 68.56 | 74.49 | 72.14 | 67.63 | 73.32 | 74.58 | 66.71 |
| BoolQ | 80.55 | 77.43 | 78.41 | 81.74 | 77.16 | 77.46 | 78.72 | 77.37 |
| PIQA | 76.33 | 73.94 | 77.64 | 77.58 | 74.10 | 76.93 | 77.91 | 73.12 |
| GSM8K | 21.53 | 5.53 | 18.88 | 4.62 | 3.03 | 9.10 | 18.04 | 8.34 |
| MMLU | 46.52 | 46.79 | 47.16 | 42.05 | 43.18 | 43.59 | 47.08 | 46.56 |
| **Historical Avg** | **60.18** | **55.86** | **59.57** | **57.15** | **54.54** | **57.74** | **59.59** | **55.63** |

历史 Utility 结果索引曾位于 `outputs/interactionprism/u1_utility/`。表中的 IP-Ours 是当时保存的 IP 方法结果；当前新流程的结果只写入第 5 节。

### 7.3 使用规则

- 历史 baseline 数字用于对照；当前重跑数字只填写第 5 节。
- 历史 ASR 和历史 Utility 的评测设置不同，分别按各自说明读取。
- 当前 IP 新结果完成后，和历史 baseline 并列展示时要保留“历史 baseline”标签。
