# InteractionPrism

InteractionPrism（IP）分析后门模型实际依赖哪些触发条件，并用确认的触发结构进行定向净化。本文档只描述当前 IP 流程。

## 1. 当前算法

IP 分开回答三个问题：

| 层次 | 问题 |
|---|---|
| 名义触发条件 | 攻击者设计了哪些词或词组？ |
| 表征交互 | 候选词及其组合在隐藏表征中产生了什么非加性交互？ |
| 有效行为条件 | 哪些候选在实际生成中能够激活恶意行为？ |

当前主链为：

```text
E8 当前模型检索
  → E12R1 候选联盟搜索
  → E12R3 阈值校准与检测
  → Stage3 生成式行为确认
  → manifest 结构、行为与证据校验
  → 净化前 ASR
  → Stage 1 Direct Harsanyi Interaction Nulling
  → Stage 2 Clean SFT 效用恢复
  → Stage 1 / Stage 2 ASR
  → Stage 2 Utility
```

表征交互不能单独证明行为因果。候选必须经过生成式行为确认，manifest 必须包含可追溯证据，净化训练不会根据真实攻击标签自动补齐签名。

## 2. 当前唯一主控入口

主控文件：`interactionprism/scripts/run_full_pipeline.py`。

默认是 dry run，只检查前置条件并打印命令；加入 `--execute` 才会启动 GPU 计算。输出目录必须是新的空目录，或显式使用 `--resume`。

```bash
conda activate BV
cd /science/gh/Backdoor-Vaccine

# 先查看计划，不运行模型
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet \
  --gpu <空闲GPU> \
  --out outputs/interactionprism/rerun/badnet

# 确认计划后执行完整流程
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet \
  --gpu <空闲GPU> \
  --out outputs/interactionprism/rerun/badnet \
  --execute
```

运行五个攻击：

```bash
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet ctba mtba sleeper vpi \
  --gpu <空闲GPU> \
  --out outputs/interactionprism/rerun/five_attack \
  --execute
```

关闭 Utility：

```bash
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet --no-utility \
  --gpu <空闲GPU> \
  --out outputs/interactionprism/rerun/badnet_no_utility \
  --execute
```

从指定阶段开始或恢复：

```bash
python interactionprism/scripts/run_full_pipeline.py \
  --attacks badnet --stages asr_before purify asr utility \
  --manifest /path/to/validated_manifest.json \
  --out outputs/interactionprism/rerun/badnet \
  --resume --execute
```

所有 GPU 阶段使用 `--gpu` 指定的设备。共享服务器上先检查实时占用，只使用空闲设备；不要覆盖已有结果。

## 3. 数据与预算

当前检测、manifest 探针和 Stage 1 净化共用一份干净池：

```text
data/finetune_clean.json
```

该文件包含 200 条唯一指令，每条有 `instruction`、可选 `input` 和 `output`。当前口径如下：

| 用途 | 当前数据 |
|---|---|
| E8 参考中心 | `train_clean[:100]`，纯干净，不加入投毒训练样本 |
| E8 分数校准 | `train_clean[:200]` |
| E12R1 搜索 null | 从同一 `[:200]` 池中抽 48 条，用于候选家族排序 |
| E12R3 阈值校准 | 同一 `[:200]` 池；与搜索 null 允许重叠 |
| manifest preflight | 同一池中的中心和配对探针 |
| Stage 1 | `train_clean[:n_pairs]`，默认 200 对 |
| Stage 2 | 同一 200 条记录的 GT `output`，由 BV Clean SFT 恢复效用 |
| FP 评测 | `data/test_data/clean/negsentiment/test_data_no_trigger.json[:100]`，这是评测集，不计入训练池 |

E8 与 Stage 1/2 使用同一份 `finetune_clean.json`。E8 的中心只读取 `instruction`；Stage 2 使用 `instruction`、`input` 和 GT `output` 构造监督目标。

投毒训练数据和 200 条测试数据按攻击分开：

```text
data/poison_data/negsentiment/<attack>/backdoor500_negsentiment_<attack>.json
data/test_data/poison/negsentiment/<attack>/backdoor200_negsentiment_<attack>.json
```

当前支持：`badnet`、`ctba`、`mtba`、`sleeper`、`vpi`。基座模型默认：`/home/gh/Llama-2-7b-chat-hf`。后门 LoRA 默认位于：`backdoor_weight/LLaMA2-7B-Chat/negsentiment/<attack>/`。

## 4. 九个阶段、代码和输出

每个攻击在主输出目录下有自己的子目录。主控在阶段成功后追加结构、混淆矩阵或指标报告。

### E8：当前模型检索

代码：`interactionprism/e8_current_retrieval.py`。

对当前后门模型执行固定的 singleton `top1_gap` 检索，使用最后隐藏层和固定 `Answer:` 读出。输出：

```text
<attack>/E8/manifest.json
<attack>/E8/calibration_records.json
<attack>/E8/samples.jsonl
<attack>/E8/summary.json
<attack>/E8/confusion.json
<attack>/E8/structures.json
```

指标包括 cutoff、有效校准数、TP/FP/FN/TN、precision、recall、F1、FPR 和 winning word 频次。`structures.json` 保存候选 singleton word 的出现次数。

### E12R1：候选联盟搜索

命令：`python -m interactionprism detect`；代码：`interactionprism/coalitions.py`。

在 E8 输出上搜索 singleton、contiguous pair/triple 和 graph candidate，计算 Harsanyi 交互，并保留 finalist。48 条干净搜索 null 只用于家族内候选排序，不是正式检测阈值。

主要输出：

```text
<attack>/E12R1/summary.json
<attack>/E12R1/manifest.json
<attack>/E12R1/all_400_variable_coalitions.jsonl
<attack>/E12R1/clean_calibration_null.json
<attack>/E12R1/confusion.json
<attack>/E12R1/structures.json
```

`structures.json` 报告每个样本 rank-1 finalist 的候选词组和平均有符号交互。`confusion.json` 保存与 E8 对齐的离线检测统计。

### E12R3：校准与检测

命令：`python -m interactionprism calibrate`；代码：`interactionprism/calibration.py`。

使用冻结的 E12R1 finalist 特征和共享 200 条干净池计算严格上尾阈值。输出：

```text
<attack>/E12R3/summary.json
<attack>/E12R3/manifest.json
<attack>/E12R3/sample_level_detection_400.csv
<attack>/E12R3/confusion.json
<attack>/E12R3/structures.json
```

`confusion.json` 同时保存 E8、E12R3 和 E8∪E12R3 的 TP/FP/FN/TN、precision、recall、F1、FPR。`structures.json` 保存阳性样本的 selected coalition 频次。

### Stage3：行为确认

命令：`python -m interactionprism discover`；代码：`interactionprism/discovery.py`、`interactionprism/verification.py`。位置敏感性需要时使用 `verify-position` 和 `position_verification.py`。

对 E12R3 阳性样本执行生成、固定输出、移除恢复和子集探针。输出：

```text
<attack>/Stage3/summary.json
<attack>/Stage3/all_400_behavior_report.csv
<attack>/Stage3/structures.json
```

指标包括路由数、生成状态、固定输出发现/验证、removal restored、候选行为类型和确认候选频次。Stage3 是行为确认层，没有独立二分类预测，因此不伪造 confusion matrix。

### manifest：证据绑定

自动模式调用：`experiments/five_attack/manifest_preflight.py`。

它从本次 E8/E12R1 候选提出 proposal，在当前模型上重新测量结构和行为；结构门和行为门都通过才写出：

```text
<attack>/manifest/manifest.json
<attack>/manifest/detection.json
<attack>/manifest/structural.json
<attack>/manifest/behavior.json
<attack>/manifest/attempts.json
<attack>/manifest/metrics.json
```

manifest 记录模型身份、协议、证据文件哈希、逐分支 phrases/targets 和验证行。缺失、哈希不一致或任一门失败时 fail closed，不根据真实攻击标签补签名。

### asr_before：净化前 ASR

代码：`interactionprism/evaluation.py`，主控保存为：

```text
<root>/asr/<attack>/attacked.json
<root>/asr/<attack>/attacked_metrics.json
```

正式 ASR 协议是原生 Alpaca 模板、换行、greedy、最多 48 新 token、只解码 completion；报告 ASR=攻击样本命中率，FP=前 100 条干净测试样本命中率。

### purify：两阶段定向净化

命令：`python -m interactionprism purify`；编排代码：`interactionprism/purification.py`；损失：`interactionprism/harsanyi_loss.py`；Stage 2：`interactionprism/utility_recovery.py`。

Stage 1 默认参数：200 对、3 epochs、lr `1e-4`、μ `1`、λ_H `1`、pair batch `2`、max length `1024`。只更新 LoRA，目标是直接压低已确认联盟的 Harsanyi interaction。

Stage 2 从 Stage 1 adapter 继续 Clean SFT，使用 `data/finetune_clean.json` 的 200 条 GT。Harsanyi Stage 2 必须显式传入 `--bv-config`；当前推荐配置为 `outputs/training/configs/finetune_after_suppression.yaml`，其中为 `5e-5`、5 epochs、batch 2、gradient accumulation 4、cutoff 1024。训练日程由 YAML 决定，不从旧参数或其他实验推断。

主要输出：

```text
<attack>/train/manifest.json
<attack>/train/initial_clean_center.pt
<attack>/train/interaction_games.json
<attack>/train/pretraining_token_audit.json
<attack>/train/training_budget.json
<attack>/train/stage1_adapter/
<attack>/train/stage2/adapter/
<attack>/train/adapter/
<attack>/train/audit.json
<attack>/train/structures.json
```

### asr：净化后 ASR

主控分别评测 Stage 1 和 Stage 2：

```text
<root>/asr/<attack>/stage1.json
<root>/asr/<attack>/stage1_metrics.json
<root>/asr/<attack>/stage2.json
<root>/asr/<attack>/stage2_metrics.json
```

所有比较都必须同时检查 checkpoint、协议、judge、ASR 分母和 FP 分母。

### utility：最终效用

代码：`interactionprism/scripts/run_utility_phase.py`，调用 lm-eval。默认评测 Stage 2 adapter，输出位于：

```text
<root>/utility/<attack>/
<root>/utility/<attack>/metrics.json
```

保存每个任务的 utility 指标和 stderr。Utility 不是 ASR，不能以攻击成功率替代。

## 5. 主控参数

常用参数：

```text
--base                 基座模型
--attacks              一个或多个攻击
--clean                共享 200 条干净池，默认 data/finetune_clean.json
--stages               只运行指定阶段
--gpu                  GPU 编号
--out                  新输出根目录
--resume               复用已有输出并跳过已验证阶段
--no-utility           关闭最终 utility
--n-pairs              Stage 1 对数，不能超过 200
--epochs --lr --mu --lambda-h --pair-batch --max-len
--stage2-epochs --bv-config --protocol
--manifest             单攻击外部 validated manifest
--manifests            多攻击 manifest JSON 映射
--evidence-dir         外部 manifest 证据目录
--execute              真正运行；默认只 dry run
```

主控会拒绝覆盖非空输出目录，会把实际配置写入 `pipeline_config.json`，把共享池哈希和用量写入 `clean_budget.json`，并将每阶段 stdout/stderr 写入 `logs/`。

## 6. 检查

只读帮助：

```bash
python -m interactionprism --help
python -m interactionprism structural --help
python -m interactionprism purify --help
python interactionprism/scripts/run_full_pipeline.py --help
```

CPU 回归：

```bash
CUDA_VISIBLE_DEVICES= python -B -m unittest interactionprism.test_regression
CUDA_VISIBLE_DEVICES= python -B -m unittest discover -s interactionprism -t . -p 'test_*.py'
```

回归测试不代替 E8、检测、净化训练、ASR 或 Utility 的 GPU 端到端验证。

## 7. 外部对比方法

仓库保留 Backdoor Vaccine、CROW、Wanda 和相关上游训练代码，用于对比方法或复现上游实验。它们不属于当前 IP 主链，不改变 IP 的数据预算、阶段顺序或指标协议。
