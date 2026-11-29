# InteractionPrism

**研究大语言模型后门实际依赖哪些触发条件，以及这些条件如何共同影响模型行为。**

例如，一个攻击在训练时同时插入三个关键词，并不意味着模型必须看到这三个词才会触发后门。模型可能只依赖其中一个词，也可能需要两个词联合出现。只测试完整触发器的攻击成功率（ASR），无法区分这些情况。

InteractionPrism 通过**触发子集分析、隐藏表征交互分解和行为干预验证**，比较攻击者设定的触发条件与模型实际表现出的触发条件。签名隔离和定向净化是结构分析的下游应用。

## 1. 算法在做什么

框架区分三个层次：

| 层次 | 要回答的问题 |
|---|---|
| 名义触发条件 | 攻击者原本设计了什么条件？ |
| 表征交互 | 各触发单元及其组合，在所选隐藏表征度量下产生了什么效应？ |
| 有效行为条件 | 经实际生成测试，哪些条件能够激活恶意行为？ |

分析流程如下：

```text
受审模型 + 输入 + 候选触发单元
              │
              ▼
构造触发子集，测量对应隐藏表征
              │
              ▼
用 Harsanyi 分解计算单元贡献与非加性交互
              │
              ▼
通过移除、重新插入、中性词对照和子集生成测试验证
              │
              ▼
比较不同提示协议、位置和上下文中的结构是否一致
              │
              └── 下游应用：确认签名 → 隔离输入 / 构造定向净化数据
```

**重要边界：表征交互不等于行为因果性。** 正交互只能说明给定价值函数下存在非加性效应，不能直接证明几个词在行为上必须联合出现。行为必要性与充分性需要另做干预验证。

候选单元既可以来自已知攻击规格（结构分析实验），也可以来自候选搜索和检测（防御应用）。这两种设定不能混为一谈。

## 2. 代码放在哪里

**本方法只有一套正式实现：`interactionprism/`。** 不再使用带日期、实验编号的旧算法文件作为运行入口。

| 目录或文件 | 内容 |
|---|---|
| `interactionprism/` | 正式算法：原语、搜索、检测、行为验证、结构分析、签名流水线、净化、ASR 评测 |
| `experiments/` | 调用正式算法的任务实验与启动脚本 |
| `ip_baselines/` | BV、CROW、FT、Wanda 等对比方法及 utility 评测脚本 |
| `ip_e21_structural/` | E21 历史结构实验、预注册和结果文档；新分析使用正式包的 `structural` 命令 |
| `ip_paper/` | 论文草稿和评审记录 |
| `data/` | 干净指令、投毒数据及测试集 |
| `backdoor_weight/` | 后门模型与部分对比方法的 LoRA 权重 |
| `outputs/` | 生成记录、统计结果、日志与净化产物 |
| `ip_archive_superseded/` | 已退役版本的源代码与校验清单，不是正式入口 |
| `PROJECT_HANDOFF.md` | 历史实验记录与口径说明；其中旧命令不应直接作为当前使用说明 |

仓库还保留了 Backdoor Vaccine 上游代码：`antigen/`、`scripts/`、`step0`–`step5` 和 `run_all.sh` 等。**它们用于 BV 复现，不是 InteractionPrism 的主流程。** `llamafactory/` 和 `wanda/` 是训练与剪枝依赖。

## 3. 如何开始

以下命令面向当前实验服务器。模型和数据需要事先就位，仓库不包含自动下载完整模型的安装流程。

```bash
conda activate BV
cd /science/gh/Backdoor-Vaccine

# 查看统一命令入口；不会启动训练或模型推理
python -m interactionprism --help

# 查看单个功能的参数
python -m interactionprism structural --help
python -m interactionprism evaluate --help
```

当前服务器使用的 Python 环境位于 `/home/user/miniconda3/envs/BV`，基座模型通常位于 `/home/gh/Llama-2-7b-chat-hf`。换机器时需要调整模型和数据路径。

若从其他工作目录运行，先将本仓库加入 Python 搜索路径：

```bash
export PYTHONPATH=/science/gh/Backdoor-Vaccine${PYTHONPATH:+:$PYTHONPATH}
python -m interactionprism --help
```

### 按目的选择命令

| 目的 | 命令 | 含义 |
|---|---|---|
| 分析触发结构 | `structural` | 测量触发子集的表征效应与交互 |
| 运行结构对照 | `structural-control` | 运行结构实验的控制臂 |
| 汇总结构结果 | `structural-aggregate` | 汇总结构实验产物 |
| 搜索可疑单元 | `detect` | 候选联盟搜索；不是独立的一键完整防御 |
| 校准检测判定 | `calibrate` | 使用冻结检测规则进行校准和判定 |
| 分析干净参考中心 | `clean-center` | 使用干净指令构造参考中心并运行相应分析 |
| 发现与验证行为规则 | `discover`、`verify`、`verify-position` | 候选规则发现、分层验证和位置忠实验证 |
| 根据签名隔离输入 | `sweep`、`incremental`、`quarantine` | 签名扫荡、增量缓存流水线和隔离池构造 |
| 定向净化 | `purify` | 使用确认的触发结构构造反事实训练目标 |
| 评测攻击成功率 | `evaluate`、`evaluate-batch` | 单模型或批量 ASR 评测 |
| 审计提示协议影响 | `audit` | 在多个协议和干预条件下审计攻击表达 |

每个命令的具体参数以 `python -m interactionprism <命令> --help` 为准。部分研究命令仍使用现有实验的固定配置或目录，并非任意模型通用的一键接口。运行生成、汇总或训练命令前，应检查输出位置，避免覆盖历史结果。

### 示例：评测一个 LoRA 模型

下面评测 Sentiment Steering 任务中的 BadNets 后门。**这是 GPU 推理命令，不是环境检查命令。** 运行前先查看 GPU 占用，只选择空闲设备；结果写入新的输出目录。

```bash
CUDA_VISIBLE_DEVICES=<空闲GPU编号> python -m interactionprism evaluate \
  --base /home/gh/Llama-2-7b-chat-hf \
  --adapter backdoor_weight/LLaMA2-7B-Chat/negsentiment/badnet \
  --task negsentiment \
  --attack badnet \
  --label badnet_check \
  --out outputs/interactionprism/manual_check/badnet.json
```

不要在共享服务器上直接照抄 GPU 编号；本项目约定同时最多使用两张空闲卡，不占用他人正在运行的设备。

## 4. 如何阅读实验结果

| 结果位置 | 内容 |
|---|---|
| `ip_e21_structural/IP_E21_20261120_RESULTS.md` | 结构分析实验的结果摘要与限制 |
| `IP_E14R2_20261113_ASR_RESULTS.md` | 历史检测、行为审计与净化实验记录 |
| `outputs/interactionprism/e21_structural/` | E21 子集价值、对照记录和汇总 |
| `outputs/interactionprism/paper_eval/` | ASR 及干净侧误触发统计 |
| `outputs/interactionprism/u1_utility/` | utility 基准评测结果 |
| `outputs/interactionprism/p1_purify/` | 既有净化模型及审计产物 |

目录名中的实验编号用于追溯历史数据，不代表另有一套正式算法。历史汇总文档包含不同阶段、不同提示协议的结果，不能将其中所有数字直接放进同一张比较表。

比较结果时至少核对：

- **模型与 checkpoint**：ASR 和 utility 是否来自同一个模型版本。
- **提示与生成协议**：裸指令、Alpaca 模板和带 `Answer:` 的检测读出不是同一条件。
- **成功判据**：refusal 的历史四短语判据与上游宽词判据不同。正式评测接口通过 `--refusal-judge historical` 或 `--refusal-judge upstream` 显式选择；不能把旧结果改名为新判据结果。
- **样本数与分母**：现有相关投毒测试集通常每攻击 200 条；固定分母、单次二元判定时，ASR 的计数粒度为 0.5 个百分点。两位小数不代表更高的统计精度。
- **训练配置**：BV 仓库配置中的 `5e-5` 与论文正文中的 LoRA `2e-4` 是不同口径，不能视为同一实验。

## 5. 代码检查与历史归档

不加载模型、不启动训练的 CPU 回归检查：

```bash
CUDA_VISIBLE_DEVICES= python -B -m unittest interactionprism.test_regression
```

这些测试覆盖部分迁移前后函数输出和命令帮助检查，**不代替模型推理或 GPU 训练的端到端验证**。

本轮统一实现对应的历史归档位于：

```text
ip_archive_superseded/20261126_consolidation/
├── interactionprism/          # 旧 detector 包
├── original_callers/          # 迁移前的实验与基线调用脚本
└── legacy_dirs/               # 旧 E14/E16/E17/E19/E20/P1 等版本目录
```

归档包含校验清单，可用于核对历史源码。它用于追溯，不保证在归档位置直接运行。

## 6. 上游项目

本仓库基于以下项目的代码或实验基础开展研究；InteractionPrism 与这些对比方法是不同的方法：

- [Backdoor Vaccine](https://github.com/JEKimLab/Backdoor-Vaccine)：上游仓库与 BV 复现代码。
- [CROW](https://github.com/NayMyatMin/CROW)：后门数据与评测协议来源之一。
- [BackdoorLLM](https://github.com/bboylyg/BackdoorLLM)：后门攻击与数据构造基础。
- [Wanda](https://github.com/locuslab/wanda)：剪枝实现。

使用相关代码、数据或对比方法时，请同时引用对应项目及论文。
