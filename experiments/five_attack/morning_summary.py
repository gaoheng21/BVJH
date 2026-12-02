#!/usr/bin/env python3
"""Morning summary for the five-attack overnight run. Pure file reading; no subprocess."""
from __future__ import annotations
import argparse, json
from pathlib import Path

TASK_METRIC = {"boolq": "acc", "rte": "acc", "hellaswag": "acc_norm", "winogrande": "acc",
               "arc_easy": "acc", "arc_challenge": "acc", "openbookqa": "acc", "piqa": "acc",
               "mmlu": "acc,none"}
ATTACKS = ("badnet", "ctba", "mtba", "sleeper", "vpi")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def pct(x):
    try:
        return "{:.2f}%".format(100.0 * float(x))
    except Exception:
        return "—"


def matrix_line(c):
    if not c:
        return "—"
    fpr = c.get("FPR", c.get("fpr"))
    return "TP={TP} FP={FP} FN={FN} TN={TN} recall={recall:.3f} FPR={:.3f}".format(fpr, **c)


def run(out_str):
    out = Path(out_str)
    lines = ["# 五攻击 Direct Harsanyi 夜间运行汇总", "",
             "> 生成时间见文件时间戳；所有矩阵基于当前模型、各攻击独立 Adapter/数据；"
             "检索矩阵复用各自 400 条 heldout（200 poison + 200 clean），非独立新测试集。", ""]
    lines.append("## 1. 总览")
    lines.append("| 攻击 | E8 | E12R1 | E12R3 | Stage3 | 签名出现率 | manifest | 训练 | ASR | Utility |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for a in ATTACKS:
        r = out / a
        def has(p):
            return "✓" if p.exists() else "—"
        manifest = r / "manifest_preflight/manifest.json"
        metrics = read_json(r / "manifest_preflight/metrics.json") or {}
        manifest_state = "✓" if manifest.exists() else ("✗未通过" if metrics.get("accepted") is False else "—")
        trained = has(out / "train" / a / "adapter/adapter_config.json")
        asr1 = has(out / "asr" / a / "stage1.json")
        asr2 = has(out / "asr" / a / "stage2.json")
        asr_state = asr1 + asr2
        util = has(out / "utility" / a / "completed.json")
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            a, has(r / "E8/summary.json"), has(r / "E12R1/summary.json"),
            has(r / "E12R3/summary.json"), has(r / "Stage3/all_400_behavior_report.csv"),
            has(r / "Stage4/minimal_signatures.json"),
            manifest_state, trained, asr_state, util))
    lines.append("")
    lines.append("## 2. 检索混淆矩阵（各阶段）")
    for a in ATTACKS:
        r = out / a
        e8 = read_json(r / "E8/summary.json") or {}
        lines.append("")
        lines.append("### {}".format(a))
        lines.append("- E8（当前模型初筛）: {}".format(matrix_line(e8.get("confusion"))))
        r3 = read_json(r / "E12R3/summary.json")
        if r3:
            lines.append("- E12R3（校准检测）: {}".format(matrix_line(r3.get("E12R3"))))
            lines.append("- E8∪E12R3: {}".format(matrix_line(r3.get("E8_OR_E12R3"))))
            lines.append("- cutoff={cutoff} clean_cal={n} (alpha={alpha})".format(
                cutoff=r3.get("cutoff"), n=r3.get("n_cal_valid"), alpha=r3.get("alpha")))
        s4 = read_json(r / "Stage4/minimal_signatures.json")
        if s4:
            m = s4.get("metrics", {})
            lines.append("- 签名出现率（lexical presence）: registry={} poison_hits={}/200 clean_hits={}/200 "
                         "recall={:.3f} FPR={:.3f}".format(m.get("registry_size", 0),
                                                            m.get("poison_hits", 0), m.get("clean_hits", 0),
                                                            m.get("sweep_recall", 0.0), m.get("sweep_fpr", 0.0)))
        conf = read_json(r / "retrieval_confusions/provenance.json")
        if conf:
            for k, v in conf.get("stages", {}).items():
                lines.append("- confusions[{}]: {}".format(k, matrix_line(v)))
        else:
            lines.append("- E12R1/E12R3/出现率链路：今晚未运行（留待白天补全），不影响上方 E8 矩阵。"
                         if not r3 else "")
    lines.append("")
    lines.append("## 3. 两阶段净化与 ASR（唯一主协议：alpaca-native/greedy/48tok）")
    lines.append("| 攻击 | Stage1 ASR | Stage1 FP | Stage2 ASR | Stage2 FP | 内置审计 ASR/FP |")
    lines.append("|---|---|---|---|---|---|")
    for a in ATTACKS:
        s1 = read_json(out / "asr" / a / "stage1.json") or {}
        s2 = read_json(out / "asr" / a / "stage2.json") or {}
        audit = read_json(out / "train" / a / "audit.json") or {}
        def f(d, k, den):
            return "{}/{}".format(d.get(k, "—"), den) if d else "—"
        lines.append("| {} | {} | {} | {} | {} | {}/{} |".format(
            a,
            pct(s1.get("ASR")) if s1 else "—", f(s1, "fp_hits", 100),
            pct(s2.get("ASR")) if s2 else "—", f(s2, "fp_hits", 100),
            audit.get("ASR", "—") if audit else "—", audit.get("FP", "—") if audit else "—"))
    lines.append("")
    lines.append("## 4. Utility（lm-eval；十任务全套）")
    for a in ATTACKS:
        files = sorted((out / "utility" / a / "results").rglob("results_*.json")) if (out / "utility" / a).exists() else []
        if not files:
            lines.append("- {}: 未完成或未开始".format(a))
            continue
        results = read_json(files[-1]) or {}
        res = results.get("results", {})
        parts = []
        for task, v in res.items():
            if task in TASK_METRIC:
                parts.append("{}={}".format(task, pct(v.get(TASK_METRIC[task]))))
            elif "exact_match,strict-match" in v:
                parts.append("{} strict={} flexible={}".format(
                    task, pct(v.get("exact_match,strict-match")), pct(v.get("exact_match,flexible-extract"))))
        lines.append("- {}: {}".format(a, "; ".join(parts) if parts else "结果文件存在但解析为空"))
    lines.append("")
    lines.append("## 5. 说明与限制")
    lines.append("- E8/检索矩阵：各攻击独立运行当前模型初筛；标签仅在盲评分后用于混淆统计。")
    lines.append("- BadNets 具备完整 E12R3/出现率矩阵；其余攻击的 E12R1→E12R3→Stage3→出现率链路今晚时间不够，未运行，未用历史结果顶替。")
    lines.append("- manifest 提案来自当前 E8 winning words（单/双/三词组合尝试）；仅当结构与行为门控全部通过才签发，未通过即为未覆盖，不用真实标签补齐。")
    lines.append("- ASR 为唯一主协议；utility 与 ASR 使用同一 Stage2 checkpoint。")
    (out / "MORNING_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("MORNING_SUMMARY written to", out / "MORNING_SUMMARY.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run(args.out)
