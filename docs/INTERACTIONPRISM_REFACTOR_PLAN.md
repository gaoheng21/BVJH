# InteractionPrism 工程结构标准化重构方案

> 状态（2026-12-09 更新）：设计方案存档。阶段命名（§2）、统一 CLI（§6）、输出目录布局（§8）已按本方案落地；§5 的包内分层（`stages/`、`core/`、`training/`、`evaluation/`、`common/`）**未实施**——实际为 5 文件合并结构（`common.py` / `candidates.py` / `verification.py` / `purification.py` / `run_pipeline.py`），现行结构以 `README.md` §1 为准。


## 1. 背景与目标

InteractionPrism 的代码经历了多个实验探索阶段，形成了 E8、E12R1、E12R3、Stage3、P2 等历史命名。正式主链的代码、配置、实验入口和运行产物也分布在不同目录中，增加了维护、实验复现和项目交接的成本。

本次重构的目标是将代码从“按照实验历史组织”转变为“按照正式算法功能和执行流程组织”，建立一套稳定的命名、目录、配置和输出规范。

具体目标：

- 统一正式算法的阶段编号及中英文功能名称。
- 将八个正式阶段的执行入口集中在 `interactionprism/stages/`。
- 将正式算法、公共组件、基线、探索性实验、第三方依赖和历史代码分离。
- 将配置与实验产物分离，统一路径解析与参数管理。
- 按实验批次、攻击类型和算法阶段集中存放运行产物。
- 统一主控入口，支持单阶段运行、完整流程运行及安全的断点恢复。
- 同步更新 README、交接清单、CLI、代码和实验结果的命名。
- 保留历史实验的可追溯性和可复现性。

### 1.1 重构边界

本次不是算法创新或算法优化。除明确取消净化前 ASR 这一独立评测环节外，原则上只调整工程组织、文件命名、路径和调度接口。

不得擅自改变 Harsanyi 数学定义、候选检索与搜索规则、校准和检测阈值、行为验证规则、共享 200 条干净数据的预算与使用口径、两个净化子阶段的训练参数、ASR/FP/Utility 评测协议及证据校验机制。上述约束以实际正式配置和最新交接单核对结果为准。

### 1.2 已确认的设计调整

**取消 Pre-purification ASR（净化前 ASR）。**

- 不再作为正式流程的独立阶段，不再默认运行。
- 不为其创建新的正式阶段入口、专属配置或输出目录。
- 保留通用 ASR 评测器以及历史净化前评测结果，不删除历史文件。
- 审计其下游依赖；若存在必须依赖其结果的指标、校验或训练逻辑，应明确记录并单独确认替代方案，不能通过伪造结果或绕过校验解决。
- 历史 ASR 仅在模型、数据、触发条件和评测口径一致且证据可追溯时才可作为对照；否则标记为不可直接比较或缺失。不要求每次正式流水线重新评测净化前 ASR。

## 2. 正式算法流程与阶段命名

正式流程包含 **8 个主阶段**，其中第 06 阶段包含两个净化子阶段。
2026-12 起（P3）：`retrieval`（01）不再是默认链的必需阶段，改为 `--stage retrieval` 显式选择的研究工具；`coalition_search` 在无检索产物时自动走无 E8 路径。默认执行顺序为 02 → 03 → 04 → 05 → 06a → 06b → 07 → 08。

| 编号 | 正式英文名 | 中文名称 | 统一阶段标识 |
| --- | --- | --- | --- |
| 01 | Retrieval | 单词候选检索（可选，研究工具） | `retrieval` |
| 02 | Coalition Search | 候选联盟搜索 | `coalition_search` |
| 03 | Detection | 校准与检测 | `detection` |
| 04 | Behavior Verification | 行为验证 | `behavior_verification` |
| 05 | Evidence Manifest | 证据确认与绑定 | `evidence_manifest` |
| 06 | Purification | 模型净化 | `purification` |
| 06a | Interaction Nulling | Harsanyi 交互抑制 | `interaction_nulling` |
| 06b | Clean SFT | 模型效用恢复 | `clean_sft` |
| 07 | ASR Evaluation | 净化后攻击成功率评测 | `asr_evaluation` |
| 08 | Utility Evaluation | 模型效用评测 | `utility_evaluation` |

```mermaid
flowchart TD
    A[01 Retrieval] --> B[02 Coalition Search]
    B --> C[03 Detection]
    C --> D[04 Behavior Verification]
    D --> E[05 Evidence Manifest]
    E --> F[06a Interaction Nulling]
    F --> G[06b Clean SFT]
    F --> H[07 ASR Evaluation]
    G --> H
    G --> I[08 Utility Evaluation]
    H -. 默认调度顺序 .-> I
```

默认执行顺序（P3 后）：02 → 03 → 04 → 05 → 06a → 06b → 07 → 08；01 仅在显式选择时先于 02 执行。

图中箭头表示概念性的产物依赖或调度顺序，不代表已经完成逐文件接口核验。07 默认分别评测两个净化阶段的模型；08 的最终评测对象和额外评测范围沿用正式协议。检测结果及证据不满足既有净化前置条件时，应保持原有 fail-closed 行为，而不是强制进入净化。

### 2.1 各阶段职责与边界

| 阶段 | 职责 | 主要输入（概念） | 主要输出（概念） |
| --- | --- | --- | --- |
| 01 | 检索单词候选 | 模型、正式检索配置及允许的数据 | 候选词与检索结果 |
| 02 | 搜索候选联盟 | 01 候选及既有搜索所需输入 | 候选联盟及结构搜索记录 |
| 03 | 校准与检测 | 02 结果、校准数据和配置 | 检测结果、相关指标及审计记录 |
| 04 | 验证候选结构的行为 | 03 结果及既有验证协议 | 行为验证结果 |
| 05 | 核验并绑定证据 | 检测及验证结果、原有溯源信息 | 经过校验的证据 manifest |
| 06a | 执行 Harsanyi 交互抑制 | 已核验证据、模型、训练配置及规定数据 | 第一阶段净化模型或 adapter、训练记录 |
| 06b | Clean SFT 效用恢复 | 06a 模型、规定的干净数据及训练配置 | 最终净化模型或 adapter、训练记录 |
| 07 | 净化后 ASR 评测 | 06a、06b 模型及正式 ASR 协议 | 各净化模型的 ASR 指标及样本级结果 |
| 08 | Utility 评测 | 正式协议指定的模型及评测数据 | Utility 指标及评测记录 |

本表用于界定功能，不是新的数据合同。实际文件格式、schema、模型加载关系和阶段依赖必须以现有实现为依据。

## 3. 统一命名规范

### 3.1 基本规则

- Python 文件、模块、函数、变量及配置键优先使用 `snake_case`。
- 主阶段入口使用 `stageNN_<function>.py`，NN 为两位数字。
- 阶段输出目录使用 `NN_<function>/`。
- CLI 阶段标识使用稳定的功能名称，例如 `behavior_verification`。
- 子阶段使用明确的功能名称 `interaction_nulling`、`clean_sft`；06a/06b 用于流程展示和文档编号。
- E8、E12R1、E12R3、P2 等历史编号不再用于新正式入口；保留在历史映射、兼容入口和研究档案中。
- 文件名不绑定样本数、日期、临时实验版本或个人缩写；实验规模等信息写入配置和元数据。
- 攻击标识统一为 `badnet`、`ctba`、`mtba`、`sleeper`、`vpi`，现有输入标识如有不同则由映射层兼容，不直接改写数据标签。
- 类名沿用 Python `PascalCase` 约定；环境变量使用 `UPPER_SNAKE_CASE`。

### 3.2 历史阶段名称映射

| 原名称 | 新阶段入口 | 处理方式 |
| --- | --- | --- |
| E8 | `stage01_retrieval.py` | 检索入口迁移 |
| E12R1 | `stage02_coalition_search.py` | 联盟搜索入口迁移 |
| E12R3 | `stage03_detection.py` | 校准与检测入口迁移 |
| Stage3（行为验证） | `stage04_behavior_verification.py` | 消除与净化 Stage 编号的冲突 |
| manifest / preflight | `stage05_evidence_manifest.py` | 保留证据核验逻辑 |
| asr_before / Pre-purification ASR | 无 | 取消正式阶段；保留历史产物与通用评测器 |
| P2 / purify | `stage06_purification.py` | 统一净化入口 |
| 净化 Stage 1 | `training/interaction_nulling.py` | 第 06a 子阶段 |
| 净化 Stage 2 | `training/clean_sft.py` | 第 06b 子阶段 |
| asr / 净化后 ASR | `stage07_asr_evaluation.py` | 复用公共 ASR 评测器 |
| utility | `stage08_utility_evaluation.py` | 复用 Utility 评测器 |
| run_full_pipeline | `run_pipeline.py` | 统一流水线主控 |

### 3.3 现有文件的初步迁移映射

以下是基于先前方案的候选映射，不等同于已经核验的完整文件清单。审计后再确定实际源路径、是否需要保留底层实现以及兼容入口。

| 候选原文件/入口 | 目标文件或职责 |
| --- | --- |
| `e8_current_retrieval.py` | `stages/stage01_retrieval.py` |
| `coalitions.py` | `stages/stage02_coalition_search.py`，必要时将可复用算法保留在 `core/` |
| `calibration.py` | `stages/stage03_detection.py` 或对应核心实现 |
| `discovery.py` | `stages/stage04_behavior_verification.py` 或对应核心实现 |
| `manifest_preflight.py` | `stages/stage05_evidence_manifest.py`，保留现有校验实现 |
| `purification.py` | `stages/stage06_purification.py` |
| `utility_recovery.py` | `training/clean_sft.py` |
| 净化后 ASR 入口 | `stages/stage07_asr_evaluation.py`；评测实现集中在 `evaluation/asr.py` |
| `run_utility_phase.py` | `stages/stage08_utility_evaluation.py` |
| `run_full_pipeline.py` | `run_pipeline.py` |

避免机械地将整个模块重命名为阶段入口。一个原模块若同时服务多个阶段，应先保留其复用实现，再提供轻量的阶段入口。

## 4. 目标仓库目录结构

```text
BVJH/
├── interactionprism/          # 正式算法与统一入口
├── configs/                   # 正式输入配置
├── data/                      # 实验数据或数据路径说明
├── baselines/                 # 对比方法入口
├── third_party/               # 外部项目及依赖（审计后迁移）
├── experiments/               # 消融、结构研究及其他探索实验
├── outputs/                   # 所有新运行产物
├── tests/                     # 回归测试与接口测试
├── docs/                      # 架构、迁移、历史交接文档
├── archive/                   # 经审计归档的历史代码
├── README.md
├── PROJECT_HANDOFF.md
├── requirements.txt          # 如现有依赖管理方式适用
└── .gitignore
```

原则：仓库根目录只保留必要的项目级入口、文档和配置，不新增散落的独立正式实验脚本。大型数据和模型权重不因结构调整而被强制纳入 Git。

## 5. 正式算法包结构

```text
interactionprism/
├── __init__.py
├── __main__.py
├── run_pipeline.py
├── stages/
│   ├── __init__.py
│   ├── stage01_retrieval.py
│   ├── stage02_coalition_search.py
│   ├── stage03_detection.py
│   ├── stage04_behavior_verification.py
│   ├── stage05_evidence_manifest.py
│   ├── stage06_purification.py
│   ├── stage07_asr_evaluation.py
│   └── stage08_utility_evaluation.py
├── core/
│   ├── __init__.py
│   ├── verification.py
│   ├── position_verification.py
│   └── ...
├── training/
│   ├── __init__.py
│   ├── interaction_nulling.py
│   ├── harsanyi_loss.py
│   └── clean_sft.py
├── evaluation/
│   ├── __init__.py
│   ├── asr.py
│   └── utility.py
├── common/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── data_loader.py
│   ├── protocols.py
│   ├── paths.py
│   └── io_utils.py
└── resources/
    └── frozen_contexts.json
```

| 目录/文件 | 职责 |
| --- | --- |
| `stages/` | 八个正式阶段的执行入口，负责接收配置、调用实现和返回产物 |
| `core/` | 可复用的核心算法、结构分析及验证逻辑 |
| `training/` | 两个净化子阶段、训练实现及损失函数 |
| `evaluation/` | 统一 ASR 和 Utility 评测器，不复制评测逻辑 |
| `common/` | 模型与数据加载、协议、路径解析、通用 I/O |
| `resources/` | 正式算法所需的固定资源及其溯源信息 |
| `run_pipeline.py` | 统一调度、阶段依赖、运行状态与错误处理，不重复实现算法 |

上面列出的是目标结构，不要求人为创建无实际职责的空模块。公共代码抽取应在迁移验证通过后进行，避免在同一次提交中同时移动文件和重写算法。

建议依赖方向：`run_pipeline → stages → core/training/evaluation/common`。公共层不反向依赖流水线入口，正式算法不依赖历史归档或探索性实验入口；已有第三方依赖按实际加载方式保留。

## 6. 统一运行入口与阶段调度

建议统一使用 `python -m interactionprism`，通过 `__main__.py` 调用 `run_pipeline.py`。

以下命令均为拟议接口，**尚未实现，不是当前仓库可直接执行的命令**。

```bash
# 单攻击完整流程
python -m interactionprism run --attack badnet --config configs/interactionprism/default.yaml --run-id run_001

# 五种攻击完整流程
python -m interactionprism run --attack all --config configs/interactionprism/default.yaml --run-id run_001

# 单阶段运行（要求上游产物已存在且核验通过）
python -m interactionprism run --attack badnet --run-id run_001 --stage detection

# 断点恢复
python -m interactionprism run --attack badnet --run-id run_001 --resume

# 仅检查路径、配置和阶段依赖
python -m interactionprism run --attack badnet --run-id run_001 --dry-run
```

统一调度需满足：

- 默认主链只包含 01 至 08，不含净化前 ASR。
- 单阶段运行必须验证所需的上游产物、配置和证据，禁止无条件跳过依赖。
- 06 阶段内部按既有协议执行 06a、06b，不改变训练输入与顺序。
- 失败立即记录原因；证据未通过时保持 fail-closed。不得把失败阶段标记为成功。
- 恢复运行时检查配置、模型、数据及上游产物身份是否与当前运行匹配；不匹配时拒绝复用或要求开启新的运行批次。
- 禁止静默覆盖历史产物；重跑单阶段时检查其下游结果是否需要失效或重新生成。
- 保留旧 CLI 的临时兼容入口，兼容层仅转发调用，不维护两份正式实现；旧净化前 ASR 调度应明确标记为非正式主链。

## 7. 统一配置管理

```text
configs/
├── interactionprism/
│   ├── default.yaml
│   ├── retrieval.yaml
│   ├── coalition_search.yaml
│   ├── detection.yaml
│   ├── behavior_verification.yaml
│   ├── evidence_manifest.yaml
│   ├── purification.yaml
│   ├── clean_sft.yaml
│   └── evaluation.yaml
├── models/
│   └── llama2_7b_chat.yaml
├── baselines/
│   ├── finetune.yaml
│   ├── crow.yaml
│   ├── bv.yaml
│   └── wanda.yaml
└── environments/
    └── server.example.yaml
```

配置拆分依据真实参数及复用关系调整，不强制每阶段都有独立文件。模型示例、基线名及配置格式也须与现有项目核对。

配置管理原则：

- `configs/` 只保存正式输入配置；`outputs/` 中保存每次运行实际使用的配置快照。
- 审计 `outputs/training/configs/`，区分正式输入和历史运行快照；仅迁移应作为输入的配置，保留历史快照原位。
- 模型路径、数据路径、输出根目录、GPU 环境、随机种子与算法参数具有明确来源。
- 建议优先级：正式默认配置 → 指定配置文件 → 明确的 CLI 覆盖。与现有语义不一致的地方需要先确认；所有有效参数写入运行快照。
- 环境配置与算法配置分离；服务器绝对路径、密钥及凭据不得提交到仓库。
- 统一路径解析，不依赖调用者当前工作目录，不在多个脚本内分别维护相同路径的默认值。
- 保持原有随机种子、精度、数据预算、阈值、训练参数及评测选项不变。

## 8. 统一输出目录

采用 **方法 → 实验批次 → 攻击类型 → 算法阶段 → 具体产物** 的组织方式。

```text
outputs/
└── interactionprism/
    └── run_001/
        ├── pipeline_config.json
        ├── run_manifest.json
        ├── clean_budget.json
        ├── badnet/
        │   ├── 01_retrieval/
        │   ├── 02_coalition_search/
        │   ├── 03_detection/
        │   ├── 04_behavior_verification/
        │   ├── 05_evidence_manifest/
        │   ├── 06_purification/
        │   │   ├── interaction_nulling/
        │   │   │   ├── adapter/
        │   │   │   └── logs/
        │   │   └── clean_sft/
        │   │       ├── adapter/
        │   │       └── logs/
        │   ├── 07_asr_evaluation/
        │   │   ├── interaction_nulling/
        │   │   └── clean_sft/
        │   ├── 08_utility_evaluation/
        │   └── logs/
        ├── ctba/
        ├── mtba/
        ├── sleeper/
        ├── vpi/
        └── summary/
```

其他四种攻击使用与 `badnet/` 相同的阶段结构。模型保存为 adapter 还是完整权重由现有正式训练协议决定，不能仅为适配目录而改变保存方式。

`clean_budget.json` 用于记录既有共享干净数据预算及可核验的数据身份；不意味着新增样本、重新划分或改变共享方式。若现有预算记录按攻击保存，须保留其粒度和语义。

### 8.1 统一产物名称

| 文件名 | 用途 |
| --- | --- |
| `summary.json` | 阶段运行摘要 |
| `metrics.json` | 阶段评测指标 |
| `samples.jsonl` | 样本级结果 |
| `structures.json` | 结构分析结果 |
| `confusion.json` | 有独立分类统计的阶段专用 |
| `manifest.json` | 具有明确 schema 的证据或产物清单 |
| `config.json` | 阶段实际使用的参数 |
| `audit.json` | 审计信息 |
| `run_manifest.json` | 批次级状态及产物溯源索引，非证据 manifest 的替代品 |

这是候选文件命名规范，各阶段只生成实际需要的文件。不同语义的产物不能因为统一命名而合并，原有格式、字段及 schema 不得擅自改变。例如 `all_400_variable_coalitions.jsonl` 可在审计后更名为描述内容的稳定名称，而样本数 400 由元数据记录。

### 8.2 溯源与防覆盖

每个新批次应记录 Git commit、有效配置、模型身份、数据身份、随机种子、阶段状态及必要的产物哈希。数据身份不限于共享干净池：`run_manifest.json` 应覆盖毒训练/测试集、基座模型与后门 LoRA 的哈希，形成第 14.3 节复现所需的资产清单。已有证据 manifest 的校验规则必须保留；新批次元数据不能替代正式证据。

历史结果、模型权重、证据路径及其哈希关系保持原样，不批量移动、覆盖或重写。建立历史索引说明原路径和适用协议。新目录规范主要用于重构后产生的新结果；如后续必须迁移历史产物，另行设计可验证的迁移程序。

## 9. 历史代码、基线及第三方依赖

| 现有目录或文件类型 | 建议处理 |
| --- | --- |
| `interactionprism/` | 正式算法主体，按目标结构重构 |
| `experiments/five_attack/` | 审计其正式主链依赖，迁回正式包或保留为实验编排入口 |
| `ip_e21_structural/` | 审计后归入结构分析研究实验 |
| `ip_baselines/` | 审计后归入 `baselines/` |
| `ip_paper/` | 根据实际用途归入论文资料或研究实验 |
| `ip_archive_superseded/` | 保留历史归档，建立索引 |
| `wanda/`、`llamafactory/` | 第三方依赖，检查导入、子模块、安装及补丁后决定是否迁入 `third_party/` |
| 根目录 `step0` 至 `step5` 类文件 | 检查 BV 等基线依赖后分类处理 |
| 根目录 `IP_E*` 类文件 | 核验引用关系后迁入正式实现、研究实验或归档 |
| `IP_FINAL_HANDOFF_20261117.md` 等历史交接文件 | 归入 `docs/history/` 或保留原路径并建立索引 |

不得仅凭目录名称认定代码废弃。尤其是动态 import、Shell 脚本、训练器插件、外部依赖及历史复现脚本，必须实际检查。第三方代码的原有许可证、版本锁定、补丁和 Git 子模块关系也需保留。

## 10. 分阶段实施计划

### Phase 0：建立安全基线与全仓库审计

- 记录当前 Git commit、工作区状态、当前有效配置及可用测试结果。
- 建立独立分支，例如 `refactor/interactionprism-structure`，不直接在主分支修改。
- 核对 `README.md`、`PROJECT_HANDOFF.md` 和历史交接单与实际实现之间的差异。
- 冻结真实环境快照：`BV`（IP 主链）与 `crow`（`run_all.sh` baseline 链）分别 `pip freeze` 存档至 `docs/repro/`，并与 `requirements.txt` 对账（当前缺 `torch`、`lm_eval`，且 `datasets` 实装 4.8.5 与声明 `<=2.20.0` 冲突）。
- 审计随机种子与确定性边界：哪些阶段固定 seed、主控是否透传 seed、哪些数值要求严格一致、哪些允许容差。
- 枚举 Python、Shell、配置、动态导入、资源文件、训练器入口及服务器启动脚本的依赖。
- 审计 Pre-purification ASR 的全部上下游引用及其历史评测用途。
- 为每个候选文件标记：正式算法、共享组件、基线、探索实验、第三方、归档或待确认。
- 建立文件迁移映射表，记录源路径、目标路径、调用者、产物引用、迁移风险及验证方式。

**交付物**：源码清单、依赖关系、现状基线、环境快照与 requirements 对账结论、seed 与确定性审计、迁移映射和风险清单。  
**通过条件**：八个正式阶段的现有入口、必要依赖及净化前 ASR 的移除影响均已识别。

### Phase 1：统一正式阶段入口与命名

- 建立 `stages/`，按 01 至 08 顺序迁移正式阶段入口。
- 尽量使用 `git mv` 或可追溯的小批量提交；先移动和修复引用，再抽取共享实现。
- 将 06a、06b 的训练实现归入 `training/`，公共评测器归入 `evaluation/`。
- 保留原函数签名和内部计算逻辑，必要的适配通过薄包装完成。
- 逐阶段检查 import、CLI 帮助及轻量回归用例。

**交付物**：正式算法包、八阶段入口、历史命名映射。  
**通过条件**：迁移后的阶段能够加载，旧入口仍可按兼容策略调用，计算实现未发生非预期变化。

### Phase 2：统一主控、路径及配置

- 建立统一调度器和阶段注册机制，明确实际依赖关系。
- 从正式主链移除净化前 ASR，并重新编号后续阶段。
- 对确有依赖的下游逻辑先核验再处理，不得绕过证据校验。
- 集中管理模型、数据及输出路径，迁移正式输入配置。
- 保存有效配置快照，支持 dry-run、单阶段运行及可验证的恢复机制。
- 添加旧 CLI/配置的必要兼容转发和弃用说明。

**交付物**：统一 CLI、配置管理、阶段依赖与恢复机制。  
**通过条件**：默认主链正确调度八个阶段，不触发净化前 ASR，旧配置中的有效算法参数保持一致。

### Phase 3：统一新输出及分类历史代码

- 新批次采用统一输出结构与稳定产物名称。
- 对新路径与证据 manifest 的关系进行校验，保持原有 schema 和校验语义。
- 整理基线、研究实验和历史索引；第三方依赖迁移单独评估。
- 保留所有历史实验及权重原位，避免修改正式证据的原路径或哈希。
- 更新 `.gitignore` 等规则，避免误提交大型模型、私有数据及凭据。

**交付物**：新输出规范、历史索引、经过审计的分类目录。  
**通过条件**：单攻击的完整新产物可集中定位，历史结果未受破坏，所有正式依赖可解析。

### Phase 4：分层回归验证

1. 静态验证：文件清单、import、硬编码路径、CLI、配置解析。
2. 轻量验证：各阶段 dry-run、测试夹具、上下游产物读取及配置快照。
3. 数据协议验证：共享干净数据身份与预算、检测/校准/验证参数及评测输入一致性。
4. 证据验证：篡改、缺失、错误模型或错误批次等情况下仍然 fail-closed。
5. 调度验证：跳阶段、恢复运行、失败退出、下游失效、无覆盖及取消净化前 ASR。
6. 数值回归：使用同一输入、模型、配置和种子比较新旧关键结果。对 GPU 非确定性采用事先确定且有依据的容差，并记录差异。当前不存在与正式协议一致的参考结果（交接单第 5 节全部待重跑，历史 baseline 评测协议不同），首个重构后正式批次即记为 reference batch，作为后续数值比较的基准。
7. 受控 GPU 验证：先进行单攻击端到端验证，再覆盖五种攻击；轻量 smoke test 不得当作正式实验结果。

**交付物**：回归报告、差异说明、已知限制、失败和修复记录。  
**通过条件**：除明确取消净化前 ASR 及预期工程元数据差异外，未发现未经确认的行为变化。正式五攻击批量实验须在重构验收后开展。

### Phase 5：文档同步与合并

- 重写 `README.md` 的架构图、环境说明及正式运行命令。
- 更新 `PROJECT_HANDOFF.md`：当前 commit、八阶段名称、配置、运行产物、验证结果及待办事项。
- 在 `docs/` 保留架构说明、迁移映射、历史索引、回归报告和复现说明 `REPRODUCTION.md`（按第 14 节编写）。
- 删除或标明文档中已过时的正式命令，说明旧命名与新命名对应关系。
- 经审阅及验证后合并重构分支；兼容层的移除另行确认。

**交付物**：正式 README、交接清单、迁移文档、复现说明、验收报告。  
**通过条件**：文档、CLI、代码和输出使用相同的八阶段命名，交接人员可据此运行和定位结果。

## 11. 建议的提交与回滚策略

| 建议提交 | 内容 |
| --- | --- |
| `docs: inventory current pipeline and dependencies` | 审计结果和基线 |
| `refactor: standardize official stage entrypoints` | 阶段入口和命名迁移 |
| `refactor: unify pipeline orchestration` | 调度、兼容层及取消净化前 ASR |
| `refactor: centralize runtime configuration and paths` | 配置及路径 |
| `refactor: standardize new run artifacts` | 新产物组织 |
| `refactor: organize baselines and research code` | 基线及研究代码分类 |
| `test: verify refactoring parity and evidence contracts` | 回归验证 |
| `docs: update README and project handoff` | 正式文档 |

每个提交应尽量可独立审阅和回退。若出现算法结果异常，优先回退至最近一次通过验证的提交定位差异。不要通过覆盖旧产物或重置未经确认的用户工作区来回滚。

## 12. 风险及应对措施

| 风险 | 应对措施 |
| --- | --- |
| 隐藏依赖、动态加载或服务器脚本因移动失效 | 全仓库引用审计；临时兼容入口；从不同工作目录验证 |
| manifest 路径或哈希校验失效 | 保留历史路径和证据；对新路径进行完整校验；拒绝不匹配产物 |
| 净化前 ASR 被下游指标强制引用 | 逐项审计；历史基准仅在口径一致时使用；缺失则显式标注，不伪造 |
| 配置优先级变化导致算法参数漂移 | 比较有效配置快照，不只比较默认 YAML |
| 训练或评测代码重复实现 | 入口与实现分层，复用同一训练/评测模块 |
| GPU 随机性造成回归差异 | 固定可控条件，预先规定容差并记录实际差异 |
| 第三方依赖或子模块迁移失败 | 单独审计，必要时保留原路径，禁止盲目迁移 |
| 历史结果与新结果混用 | 按批次区分，记录 commit、配置、数据及模型身份 |

## 13. 验收清单

### 13.1 工程结构

- [ ] 八个正式阶段入口集中在 `interactionprism/stages/`。
- [ ] 06a、06b 的实现及命名明确，且不与检测阶段编号冲突。
- [ ] 新正式入口不依赖 E8、E12R1、E12R3、P2 等历史名称。
- [ ] 正式算法、基线、第三方依赖、探索性实验、历史代码已区分。
- [ ] 正式输入配置和运行快照分离，路径集中管理。
- [ ] 新批次按攻击和阶段统一组织输出。
- [ ] README、交接清单、CLI 与代码命名一致。

### 13.2 流程与算法一致性

- [ ] 正式主链不再运行净化前 ASR，且无专属阶段目录。
- [ ] 净化前 ASR 的既有依赖均已审计，历史 ASR 对照具有明确适用条件。
- [ ] Harsanyi 数学定义及算法计算逻辑未被擅自修改。
- [ ] 候选检索、搜索、校准、检测和行为验证规则未被擅自修改。
- [ ] 共享 200 条干净数据的既有预算及使用口径保持一致。
- [ ] 两个净化子阶段的训练参数和先后关系保持一致。
- [ ] ASR、FP、Utility 评测口径未被擅自修改。
- [ ] 两个净化模型的 ASR 评测沿用统一评测器与既有正式协议。
- [ ] manifest 证据绑定、校验及 fail-closed 机制保持有效。

### 13.3 可运行性与可复现性

- [ ] import、CLI、dry-run 和配置解析验证通过。
- [ ] 单阶段运行及断点恢复均验证上游产物身份。
- [ ] 阶段失败不会被错误标记为成功，不会静默复用失效结果。
- [ ] 历史实验结果、模型权重、证据路径和哈希关系未被破坏。
- [ ] 新旧实现关键结果通过回归比较，差异有记录和解释。
- [ ] 单攻击受控端到端验证及五攻击覆盖验证通过。
- [ ] `docs/REPRODUCTION.md` 完成，环境快照、资产哈希清单与基准批次策略已核对。
- [ ] 正式批量实验在验收通过后启动。

## 14. 复现说明

重构完成后在 `docs/REPRODUCTION.md` 提供“从零到复现”的独立文档，读者假设只拿到仓库和一台空闲 GPU 服务器。内容以实际核验为准，不照抄历史文档。

### 14.1 环境

- 分别冻结两条链的真实环境：`BV`（IP 主链）与 `crow`（`run_all.sh` baseline 链），`pip freeze` 快照存 `docs/repro/`，并与 `requirements.txt` 对账。
- 当前已知差异：`requirements.txt` 缺 `torch`、`lm_eval`，且 `datasets` 声明 `<=2.20.0` 而实装 4.8.5。对账后要么修正声明，要么明确 `requirements.txt` 的适用范围。
- 单独标注 `lm_eval` 版本（Utility 阶段硬依赖，主控从解释器旁解析）：Utility 指标跨 lm-eval 版本可能变化，属于复现敏感依赖。
- 机器相关路径（基座、仓库根目录、输出根目录）只出现在 `configs/environments/server.example.yaml`，文档中用占位符表示。

### 14.2 硬件与运行时长

- 记录已验证硬件（当前服务器为共享的 A100 80GB × 6，主链单卡运行）及各阶段首次正式批次的实际耗时。
- 耗时数据用于共享服务器排期，以及阶段挂起时的异常检测参考。

### 14.3 数据与权重获取

- 下载项：`alpaca_data.json`（52K 条，需自行下载）、`Llama-2-7b-chat-hf`（HF gate + `huggingface-cli login`）。
- 随仓库项：共享干净池、五攻击毒训练/测试集、后门 LoRA、frozen contexts。
- 关键资产 sha256 清单：干净池、各攻击毒训练/测试集、基座模型、后门 LoRA；复现前逐项核对。`run_manifest.json` 的数据身份覆盖上述全部资产（见第 8.2 节）。
- 记录 `backdoor_weight/` 各攻击 LoRA 的来源：由哪个脚本和配置训练生成，还是外部产物；不可再生成的项必须显式标注。

### 14.4 随机性与确定性边界

- 列出各阶段 seed 的实际来源：主控当前不透传 seed，各阶段使用内部默认值（如 `purification.py` 的 `args.seed`）；复现说明记录这些默认值，或在重构中给主控增加 seed 透传后更新。
- 明确确定性边界：manifest 哈希校验、证据绑定要求严格一致；GPU 训练与评测指标按 Phase 4 既定容差处理。
- 数据生成侧全局 `random.seed` 与其他进程共享全局种子时的注意事项，继承 PROJECT_GUIDE 的既有结论。

### 14.5 复现流程与验收口径

1. 环境快照对账 → 2. CPU 回归测试 → 3. dry-run → 4. badnet 单攻击端到端 → 5. 五攻击。
- **基准批次策略**：首个重构后正式批次记为 reference batch（commit、配置快照、资产哈希、结果），后续复现与其比较。
- 在 reference batch 产生之前，“复现成功”的判据是：fail-closed manifest 通过 + 全阶段产物齐全 + 阶段状态完整；不得与历史 baseline 数字比较（评测协议不同，见交接单第 7 节）。

## 15. 最终交付物与当前状态

本文件已放入 `docs/INTERACTIONPRISM_REFACTOR_PLAN.md`；待重构启动后在 README 或交接单中建立链接。

最终交付物：统一命名的正式算法包、统一 CLI、集中配置、新产物目录规范、旧路径映射及兼容层、历史索引、复现说明、回归验证报告和更新后的 README/PROJECT_HANDOFF。

**当前状态：本文件为完整设计方案，已入库；除本文件外尚未修改仓库、移动文件、执行回归测试或启动 GPU 实验。** 此前已参考 README、最新交接单及历史交接单，但部分 GitHub 子目录未能完整读取，逐文件源码与依赖审计尚未完成。文中的具体目标模块、CLI 接口、配置拆分、输出文件名及迁移路径为建议设计，不代表当前仓库已经存在或已完成验证。

参考文档：

- [README.md](https://github.com/gaoheng21/BVJH/blob/main/README.md)
- [PROJECT_HANDOFF.md](https://github.com/gaoheng21/BVJH/blob/main/PROJECT_HANDOFF.md)
- [IP_FINAL_HANDOFF_20261117.md](https://github.com/gaoheng21/BVJH/blob/main/IP_FINAL_HANDOFF_20261117.md)

下一步：先执行 Phase 0，提交真实文件迁移映射及依赖审计报告；确认后再进行正式代码迁移。
