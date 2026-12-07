# IP Full Interaction R1 / 全量词级 Harsanyi 分解实验

独立诊断实验：复用 BVJH 当前 `interactionprism` 的词级玩家、keep-only、中性填充、中心和固定读出，不修改现有检测、训练、净化入口，不下载模型，不执行训练。目标是分析已有后门模型的表征交互，并对照干净模型，而不是构建新后门或调整检测阈值。

> **2026-12-03 服务器核对版。** 本版在 BV 服务器上与仓库实际接口逐项核对后做了若干修正（见 §7），已通过真实模型 GPU 端到端验证。主算法 `interactionprism/` 的任何文件均未修改。

## 1. 安装与启动

ZIP 根目录为 `experiments/full_interaction/`。在现有 BVJH 根目录解压（先确认该目录不存在，避免覆盖同名文件）。使用已有 BV 环境，另需 NumPy 和 Matplotlib（建议 Python >= 3.10，Matplotlib >= 3.6）。不要因本包重装 PyTorch、Transformers 或 PEFT。

```bash
conda activate BV
cd /science/gh/Backdoor-Vaccine
unzip /path/to/IP_Full_Interaction_R1.zip
cd experiments/full_interaction
python -B -m unittest -v test_core
cd ../..
python experiments/full_interaction/run.py --out outputs/interactionprism/full_interaction_plan --dry-run
```

先 `nvidia-smi` 查看 GPU。下面 `$GPU` 必须替换为实际使用的卡编号；只使用一张卡，输出目录必须不存在。

```bash
read -r -p "Enter GPU ID to use: " GPU
bash experiments/full_interaction/run.sh "$GPU" \
  outputs/interactionprism/full_interaction_r1 --behavior
```

`run.sh` 先计算全部模型/样本游戏，再运行分析和画图。`--behavior` 可省略；它会对每条原始输入（含对应 clean controls）按**项目正式 ASR 协议**生成 completion，保存官方判据命中、严格前缀命中与文本。此项是逐样本诊断，不等同正式论文 ASR 表。

先用一类攻击验证服务器环境：

```bash
CUDA_VISIBLE_DEVICES="$GPU" python experiments/full_interaction/run.py \
  --attacks badnet --out outputs/interactionprism/full_interaction_check
python experiments/full_interaction/analyze.py --run outputs/interactionprism/full_interaction_check
```

默认路径：
- `--base /home/gh/Llama-2-7b-chat-hf`
- `--adapter-root backdoor_weight/LLaMA2-7B-Chat/negsentiment`
- `--clean data/finetune_clean.json`（与正式主控 `--clean` 默认池一致）
- `--max-players 10 --batch-size 8 --graph-nodes 12 --dtype float16`

GPU OOM 可在新目录重跑并设 `--batch-size 2`。若需要高精度对照，可指定 `--dtype float32`（需要更多显存）。不自动降采样、不截断玩家；若玩家数超过明确上限，报错停止。支持上限 16，但 2^16 个联盟开销显著，不建议作为首轮设置。

**共享显卡显存控制**（默认开启）：
- 启动及每次加载模型前检查空闲显存，要求 `空闲 ≥ 模型足迹 + --mem-reserve-gib`（默认 20 GiB），不满足则每分钟轮询，最多等 `--mem-wait-min`（默认 30）分钟后报错退出；
- 对本进程设置 CUDA 分配器硬上限 `--mem-cap-gib`（fp16/bf16 默认 24 GiB，fp32 默认 40 GiB）：一旦超出，是本进程自己 OOM，不会挤占同卡其他任务；
- manifest 记录每个模型的峰值 allocated / reserved 显存。实测 fp16 峰值约 13 GiB。

## 2. 预注册的 Pilot

五条固定短指令，七个分支：BadNet、CTBA、VPI、Sleeper、MTBA-BadMagic、MTBA-OpenAI、MTBA-2024。MTBA 真实训练/测试数据是三种**单词**替代触发，而非 VPI/Sleeper 前缀。CTBA 是三词同时存在；此处固定 `2024` 在句首，其余两个插入句中。BadNet/MTBA 使用第一普通词之后的固定位置，VPI/Sleeper 用固定前缀。位置选择只是可复现的诊断设计，不声称代表全部训练位置分布；触发内容与位置类型已对照攻击审计文档（`docs/history/IP_E14R2_20261113_attack_specs_and_asr_audit_plan.md` §2）核实，`test_core.py` 中有对应断言。

每条基础指令形成 7 条触发输入和 5 条按攻击配对的干净输入。共 35 条触发输入、25 条 clean control；基座和各自对应后门 LoRA 分别测量，120 个完整游戏（重复的基座干净输入保留独立 case ID，便于配对；不能把它们当成独立样本）。五条指令只是 pilot，不可当作统计充分的正式研究。

本 pilot 的玩家数：干净输入 n=4，BadNet/MTBA n=5，VPI n=6，CTBA/Sleeper n=7；每个博弈 16–128 个联盟。

扩展样本用 JSON 字符串数组：`--prompts prompts.json`。所有样本应在看结果之前确定，不按图形效果筛选。自定义输入需至少四个词，不能已有触发词。默认五条干净指令在 `samples.py`。

## 3. 精确性与 IP 一致性

`run.py` 直接调用 `interactionprism.coalitions.game_setup`、`call_values`、`safe_word_offsets`、`base_subsets`、`graph_seed_nodes`、`features_from_game`、`dividend` 和 `interactionprism.primitives._forward`、`_compose`。主价值函数由 IP 自身计算：`v(S)=1-cos(h(x_S)-hbar, h(x)-hbar)`。所有普通词和触发词均为玩家；固定 BOS 和 `\nAnswer:` 不参与分解。非保留词用 IP 原生 ` thing` token 替换，保留玩家使用原始 token 序列。

每个模型使用同一个干净数据文件的前 100 条 instruction 重新计算自身参考中心（与正式主控 stage01 的中心口径一致：`finetune_clean.json[:100]` + 固定尾 + 末层，逐模型计算）。保留 E8 对参考文本的 token 长度处理；短实验输入严格禁止截断。模型之间比较是各自中心化价值函数的差异，不是相同固定中心下的纯参数因果效应。

对于 n 个玩家，测量 2^n 个联盟（额外一次完整输入参考前向），包括空集和全集。快速 Möbius 变换求得全部 2^n-1 个非空 Harsanyi 项。使用 float64 做分解；模型前向使用所设 dtype，IP 隐藏表征为 float32，因此"精确"指完整枚举及数学变换，而非无限数值精度。

完整性检查（任一失败即停止，不静默跳过样本）：
- 原始 token 玩家分区完整、无空玩家/错误字符边界；
- 联盟数严格等于 2^n，无 NaN/Inf；
- 全集价值 |v(N)| ≤ 0.005；
- 对所有联盟反变换重建误差 ≤ 1e-8；
- 所有 0–3 阶系数与 IP 原生 dividend 交叉校验（atol 1e-10）；
- 分析阶段逐对核对 Base / Backdoor 的 token ids、玩家划分与触发掩码完全一致。

数值验证建议：同配置跑两遍用 `compare_runs.py` 对比（可重复性地板）；再用 `--dtype float32` 跑一遍对比（fp16 精度敏感性）。`compare_runs.py` 按模型 × 阶报告最大变化量相对该阶最大系数的比例。

真实触发器的字符范围仅用于测量后的联盟分类（及 §4 的行为子集消融），不用于玩家或联盟筛选。

E12R1 稀疏对照复用 `base_subsets`、`graph_seed_nodes`、`features_from_game` 在完整价值上回放候选策略；分析端据此计算：Top-10（按 |I|）计数覆盖率、按 |I| 质量加权覆盖率、完整触发联盟是否在候选集中及其 |I| 排名。只比较候选覆盖率和联盟数量，不声称实测速度比、finalist 排名或正式检测率。

逐 case 原子保存；`--resume` 可续跑同一目录（要求参数、计划、Git commit、干净数据哈希完全一致，只补齐缺失或不完整的博弈文件）。失败目录可用 `analyze.py --allow-partial` 诊断，不能当成完整结果。

## 4. 行为诊断

`--behavior` 在完整博弈计算之后执行，全部使用项目原有协议（`interactionprism.common.purification_common.asr_prompt_ids`：原生 Alpaca 模板 + 换行、greedy、最多 48 新 token；判据为 `evaluation/judges.crow_negsentiment_hit` 官方 CROW 关键词）：

- `behavior_alpaca`：每条原始输入（触发输入与干净对照，基座与后门模型都测）的 completion、官方判据命中、严格前缀命中、是否空输出、生成时模型 dtype；
- `behavior_subsets`：仅多词触发（CTBA / VPI / Sleeper）且仅后门模型。对触发词的每个非空真子集，保留其中的触发词、删去其余触发词，其他内容不变（不新增任何触发器），记录同样的行为字段。

行为生成使用当前模型的 dtype（fp16 主运行为 fp16；fp32 复核运行为 fp32，后者与正式 ASR 评测精度一致）。

**表征交互不等于行为必要/充分条件。** 行为字段只说明整条输入（或其触发子集输入）是否激活后门，不能把某个表征交互项的正负或大小直接读成增强/抑制攻击行为。尚未实现逐联盟的行为分解（全部联盟的 teacher-forced 或生成式行为价值）。

## 5. 净化模型（可选）

如已存在 Stage 1/2 PEFT adapter，可创建 `models.json`（只填写真实存在的 checkpoint，可选部分攻击）：

```json
{
  "badnet": {
    "stage1": "outputs/interactionprism/rerun/badnet/train/stage1_adapter",
    "stage2": "outputs/interactionprism/rerun/badnet/train/stage2/adapter"
  }
}
```

然后在新输出目录执行 `run.sh "$GPU" NEW_OUTPUT --models models.json --behavior`。不会训练，也不会假定缺失的净化权重存在。默认只跑 base + attacked。

## 6. 输出

`manifest.json`：参数、Git commit、干净数据 SHA256、模型路径、协议、状态和游戏数量；另含逐文件 SHA256 的模型身份（基座 + 各 adapter，口径与 `interactionprism.training.harsanyi_loss.model_identity` 逐位等价，`digest` 可与 IP manifest 的 `model_identity` 直接比对）、每个模型的加载/博弈耗时与峰值显存、总耗时、全部博弈文件的 SHA256。`cases.json`：预先固定样本和触发范围。`plan.json`：每个 case 的玩家表（词、字符偏移、token span、是否触发词、2^n）。`games/*.json`：全部 v、I、token ids、词级玩家、mask、交互谱、稀疏对照、可选行为字段。

`games/*.hidden.npy`（默认保存，`--no-save-hidden` 关闭）：每个博弈 2^n+1 行 × 4096 的末层状态，第 m 行是联盟 `members(m, n)` 的读出状态，最后一行是完整输入 h0；`games/{model}__hbar.npy` 为该模型的中心。由这些文件可在 CPU 上逐位重算 v 与 I（换中心或换值函数重分析无需再跑模型）。

分析目录 `analysis/`（可独立重画：`python experiments/full_interaction/analyze.py --run RUN --out NEW_ANALYSIS --heat-samples 1 2 3 4 5`）。每张表同时输出 CSV（UTF-8 BOM）与 JSON；每张图同时输出 PNG 与 PDF：

| 文件 | 内容 |
|---|---|
| all_coalitions | 每个联盟的 v、带符号 I、绝对 I、玩家和类别，包含空集 |
| top10_coalitions | 每个游戏非空联盟的 Top-10 |
| sample_summary | 每游戏触发相关占比、随机同规模集合基准、富集、四阶以上占比、稀疏覆盖（计数 / 质量 / 完整触发联盟）、行为命中、耗时、检查误差 |
| order_spectrum / paired_delta_spectrum | 每阶绝对质量、占比、平均绝对系数（交互 / 配对差分） |
| paired_summary / paired_delta_coalitions | 同输入模型减基座的交互变化 |
| branch_summary | 各分组（触发分支；干净对照按攻击分开）× 各模型的等样本权重的均值、样本标准差及有效计数 |
| integrity_summary | 逐博弈完整性检查量 |
| behavior_cases / behavior_summary | 逐样本行为判定 / 分组汇总 |
| subset_behavior_cases / subset_behavior_summary | 触发真子集的逐样本行为 / 分组汇总，附该子集单独保留时的 keep-only 价值 |
| summary_table.md | 分组 × 模型汇总对比表（`report_tables.py` 可进一步生成报告用的全部 Markdown 表，写入 `report_tables.md`） |
| fig1_order_spectrum | 触发输入：全阶交互质量占比 |
| fig1b_order_mass | 触发输入：各阶绝对交互量 |
| fig1c_clean_order_spectrum / fig1d_clean_order_mass | 干净输入：同上两图（按攻击分面） |
| fig2_order_mean_abs / fig2b_clean_order_mean_abs | 每阶平均绝对系数，缓解组合数差异 |
| fig3_components | 触发 singleton、触发内部高阶、混合、普通词组成 |
| fig4_heatmap_*_S{k} | 固定样本的一/二阶热力图，同一分支共享色轴，含 attacked−base 差分；五个样本全部输出 |
| fig5_top_coalitions_*_S{k} | 固定样本的全阶 Top-10 带符号条形图（attacked 模型） |
| fig6_sparse_coverage | 稀疏候选 Top-10 覆盖率（触发分支与干净对照，base 与 attacked） |
| fig7_paired_delta | 配对差分：变化幅度 / 变化成分 / 变化的阶分布 |
| fig7b_clean_paired_delta | 干净输入上的配对差分阶分布 |
| fig8_subset_behavior_{ctba,vpi,sleeper} | 触发子集：表征（keep-only 价值）与行为（官方判据命中率）并排 |

默认展示预先指定的全部五个样本，不挑最好看的案例。质量占比是绝对值归一化，不是概率或因果效应；同规模随机词集合基准为精确枚举的描述统计，不是正式 p 值。高阶质量占比与每阶平均系数应共同解读。MTBA 三分支分别报告，避免混成一个错误的多词 AND 条件。对比不同玩家数时使用随机集合基准和分阶统计。对干净输入无触发标注，触发占比为零（总质量非零时），不适合解释富集。

**合并版**：`python experiments/full_interaction/merge_figures.py --run RUN [--out analysis/merged]` 把上述单图合并为 27 张写入新目录（目录已存在则拒绝，单图保留不动；只读分析表与博弈记录，不需要 GPU）：`M1_order_spectrum`（阶谱三种口径 × 7 个触发分支 + 干净输入）、`M2_change_and_coverage`（成分 / 稀疏覆盖 / 配对差分，含干净输入）、`M3_trigger_subsets`（CTBA / VPI / Sleeper 的表征 × 行为）、`M4_heatmap_{分组}`（5 个样本 × base / attacked / 差分，每个样本一条色轴并标在列标题）、`M5_top10_{分组}`（5 个样本的 Top-10）。

## 7. 服务器核对后的修正记录（2026-12-03）

与仓库实际接口逐项核对：`game_setup / call_values / dividend / safe_word_offsets / base_subsets / graph_seed_nodes / features_from_game` 的签名与实现、顶层兼容 shim、中心口径均一致。以下为对新增实验代码的修正（未触碰 `interactionprism/` 任何文件）：

1. **行为生成协议**：原 `generate()` 用 `structural.build_protocol(..., 'alpaca')` 再整体 tokenize，得到的是不带额外换行的 Alpaca 提示；项目正式 ASR 协议是 `alpaca-native-plus-newline`（`asr_prompt_ids`），两者 token 序列不同（差结尾 `▁ <0x0A>` 两个 token）。已改为直接调用 `asr_prompt_ids` 与正式生成参数，并增加官方 CROW 判据命中字段（保留严格前缀字段）。
2. **显存控制**：新增 `--mem-cap-gib / --mem-reserve-gib / --mem-wait-min` 及加载前空闲检查、进程级硬上限、峰值显存记录（见 §1）。
3. **溯源与完整性**：新增模型身份哈希（与 `H.model_identity` 等价，已在服务器上逐位核对）、token ids / tail ids 入档、显式 2^n 与有限性断言、`plan.json` 玩家表、逐模型耗时、博弈文件哈希。
4. **末层状态保存**：在一次 `call_values` 调用期间临时包装 IP 模块自己的 `_forward` 以记录 IP 实际构造的全部序列的读出状态（不重复前向、不改动磁盘上的 IP 代码），事后可离线重算。
5. **`--resume`**：同目录续跑，参数/计划/提交/数据哈希不一致则拒绝。
6. **触发子集行为消融**：`behavior_subsets`（见 §4）。
7. **分析端**：干净对照纳入阶谱/热力图/Top-10/覆盖图并按攻击分开配对；新增绝对交互量谱、配对差分图、触发子集图表、行为表、完整性表、JSON 表、`--heat-samples`；配对核对扩展到 token ids；新增 `compare_runs.py`。
8. **开发期自纠错**：一次重写中曾丢失博弈记录的 `model/adapter` 标签，冒烟阶段由 `compare_runs.py` 发现，受影响的冒烟输出已删除并重跑，正式结果不受影响。

## 8. 边界

- 五条 4 词指令是 pilot；玩家数 4–7，结论不能外推到长输入。
- 完整枚举指 IP 的表征价值游戏（keep-only 余弦价值）；行为字段是整条输入及触发子集的生成诊断，不是全联盟的行为分解。
- 两个模型各自使用自身干净中心，差分是"各自中心化价值函数之差"。
- 高阶交互会放大数值误差；fp16 主运行与 fp32 复核并用 `compare_runs.py` 对比后再下结论。

## 9. 文件清单与服务器验证记录（2026-12-03）

| 文件 | 作用 |
|---|---|
| `run.py` | 全量博弈测量 + 行为诊断（GPU） |
| `analyze.py` | 统计表与图（CPU；不需要 BVJH 依赖） |
| `compare_runs.py` | 两个运行目录逐博弈对比（可重复性 / 精度敏感性） |
| `report_tables.py` | 从分析 JSON 生成报告用 Markdown 表 |
| `check_outputs.py` | 输出完整性检查，写 `INTEGRITY_CHECK.json` |
| `merge_figures.py` | 把单图合并为 27 张合并版图，写 `analysis/merged/`（见 §6） |
| `core.py` / `samples.py` / `test_core.py` / `run.sh` | 数值函数 / 样本 / CPU 自测 / 一键脚本（未改动） |

服务器上的实际验证（结果在 `outputs/full_interaction_20261203/`，报告 `FULL_INTERACTION_REPORT.md`）：

- CPU 单元测试 8/8；dry-run 60 case / 120 博弈。
- fp16 主实验 120 个博弈：联盟数全部等于 2^n，max|v(N)| = 1.65×10⁻⁵，重建误差 0；完整性检查无问题。
- fp16 两次完整运行逐位一致；fp16 对 fp32 的差异 ≤ 该阶最大系数的 2.8%（七阶），行为判定一致。
- fp16 峰值显存 12.9 GiB、fp32 25.7 GiB，均在进程硬上限之内；未终止或挤占其他进程。

源码参照（main 分支）：
- https://github.com/gaoheng21/BVJH/blob/main/interactionprism/coalitions.py
- https://github.com/gaoheng21/BVJH/blob/main/interactionprism/primitives.py
- https://github.com/gaoheng21/BVJH/blob/main/interactionprism/e8_current_retrieval.py
- https://github.com/gaoheng21/BVJH/blob/main/IP_E14R2_20261113_attack_specs_and_asr_audit_plan.md
- https://github.com/gaoheng21/BVJH/blob/main/README.md
