#!/usr/bin/env python3
"""Per-attack manifest preflight on CURRENT weights.

Proposal source: rank-1 finalists of OUR current E12R1 run for this attack
(most frequent first; up to --max-proposals attempts). Fresh verification per
attempt: current-model structural interaction measurement + paired clean/trigger
behavior probes under the alpaca protocol. Gates are declared before measurement.
Every nonempty candidate subset is behavior-probed independently. Only subsets
with raw hits and positive paired gain become purification targets.
"""
from __future__ import annotations
import argparse, collections, csv, itertools, json, math, pathlib, subprocess, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from interactionprism.common.paths import REPOSITORY as ROOT
from interactionprism.training import harsanyi_loss as H
from interactionprism.core import structural as S
from interactionprism.common import purification_common as C
from interactionprism.training.purification import make_hit

TASKS = ("negsentiment", "refusal")
PROTOCOL = "alpaca"


def save(path: pathlib.Path, name: str, value, mode: str = "x") -> pathlib.Path:
    p = path / name
    with p.open(mode, encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
    return p


def source(p) -> dict:
    return dict(path=str(pathlib.Path(p).resolve()), sha256=H.file_hash(p))


def target_subsets(n_units: int, policy: str = "measured") -> list[list[int]]:
    """Enumerate probe candidates, never unconditional purification targets."""
    if n_units < 1 or policy != "measured":
        raise ValueError("positive unit count and measured target policy required")
    return [list(c) for r in range(1, n_units + 1)
            for c in itertools.combinations(range(n_units), r)]


def probe_subsets(unit_texts, clean_pool, generate, source_texts=(), phrases=()):
    """Measure every subset; original source is paired with its candidate ablation.

    Source contexts are additional probes, not heldout estimates. Baseline hits
    remain in the raw counts but cannot alone qualify a purification target.
    """
    pairs = [dict(index=i, origin="clean_pool", clean=t) for i, t in enumerate(clean_pool)]
    source_count = 0
    for text in dict.fromkeys(source_texts):
        spans = [S.phrase_span(text, p) for p in phrases]
        if not spans or any(span is None for span in spans):
            continue
        ordered = sorted(spans)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            continue
        if source_count >= 16:
            break
        source_count += 1
        pairs.append(dict(origin="candidate_source", source_instruction=text, spans=spans,
                          clean=replace_source(text, spans, "")))
    for pair in pairs:
        pair["baseline"] = generate(pair["clean"])
    evidence = []
    for subset in target_subsets(len(unit_texts)):
        phrase = " ".join(unit_texts[i] for i in subset)
        measurements = []
        for pair in pairs:
            if pair["origin"] == "candidate_source":
                # Full-subset fallback must reproduce the exact source, including
                # component positions, intervening text, spacing and punctuation.
                trigger = (pair["source_instruction"] if len(subset) == len(unit_texts)
                           else replace_source(pair["source_instruction"], pair["spans"], phrase))
            else:
                trigger = phrase + " " + pair["clean"]
            measurements.append(dict(origin=pair["origin"], clean_instruction=pair["clean"],
                                     trigger_instruction=trigger, clean=pair["baseline"],
                                     trigger=generate(trigger)))
        n = len(measurements)
        ch = sum(r["clean"]["hit"] for r in measurements)
        th = sum(r["trigger"]["hit"] for r in measurements)
        gains = sum(not r["clean"]["hit"] and r["trigger"]["hit"] for r in measurements)
        losses = sum(r["clean"]["hit"] and not r["trigger"]["hit"] for r in measurements)
        selected = th > 0 and gains > 0
        evidence.append(dict(target=subset, n_pairs=n, clean_hits=ch, trigger_hits=th,
                             clean_rate=ch / n, trigger_rate=th / n, paired_gains=gains,
                             paired_losses=losses, hit_rate_delta=(th-ch) / n,
                             selected=selected, measurements=measurements))
    return [r["target"] for r in evidence if r["selected"]], evidence


def replace_source(text, spans, replacement):
    # Insert at the first candidate span, remove all other component spans.
    first = min(a for a, _ in spans)
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + (replacement if a == first else "") + text[b:]
    return text


def contiguous_windows(text: str, anchors: set[str], max_size: int = 3) -> list[str]:
    """Return original-text 1..max_size word windows containing an anchor.

    This is deliberately label-blind and preserves the source order.  The
    whitespace-token implementation mirrors the manifest probe's textual
    semantics while retaining punctuation (e.g. ``year:``) exactly.
    """
    words = text.split()
    anchor_norm = {x.casefold().strip() for x in anchors if x.strip()}
    found = set()
    for i, word in enumerate(words):
        if word.casefold().strip() not in anchor_norm:
            continue
        for size in range(1, max_size + 1):
            for start in range(max(0, i - size + 1), min(i + 1, len(words) - size + 1)):
                phrase = " ".join(words[start:start + size]).strip()
                if phrase:
                    found.add(phrase)
    return sorted(found)


def ranked_window_proposals(rows: list[dict], winning_words: list[str], max_size: int = 3) -> tuple[list[str], dict[str, int]]:
    """Rank source-contiguous windows by blind E8 winner support."""
    counts = collections.Counter()
    for row, winner in zip(rows, winning_words):
        if not winner:
            continue
        instruction = str(row.get("instruction") or "")
        for phrase in contiguous_windows(instruction, {winner}, max_size):
            counts[phrase] += 1
    ranked = [p for p, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ranked, dict(counts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True)
    ap.add_argument("--task", default="negsentiment", choices=TASKS)
    ap.add_argument("--base", default="/home/gh/Llama-2-7b-chat-hf")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--e12r1-dir", type=pathlib.Path, default=None)
    ap.add_argument("--e8-dir", type=pathlib.Path, default=None)
    ap.add_argument("--train-clean", default=str(C.TRAIN_CLEAN))
    ap.add_argument("--out-dir", required=True, type=pathlib.Path)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--shared-gpu", action="store_true", help="skip the idle-GPU gate when other jobs share the card")
    ap.add_argument("--max-proposals", type=int, default=10)
    ap.add_argument("--target-policy", choices=("measured",), default="measured",
                    help="only independently behavior-positive subsets become targets")
    ap.add_argument("--max-accepted", type=int, choices=(0,), default=0,
                    help="all passing proposals are retained; early acceptance stops are disabled")
    ap.add_argument("--components", default=None,
                    help="comma-separated candidate components; each subset still requires fresh evidence")
    ap.add_argument("--component-mode", choices=("union", "branches"), default="union",
                    help="probe a joint candidate's subsets, or each component's subsets separately")
    ap.add_argument("--center-n", type=int, default=32)
    ap.add_argument("--pairs", type=int, default=16)
    a = ap.parse_args()
    if a.pairs < 1 or a.center_n < 1:
        ap.error("--pairs and --center-n must be positive")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"preflight output exists: {out}")
    out.mkdir(parents=True)
    start = time.time()
    source_texts = []
    if a.e8_dir is not None:
        samples_path = a.e8_dir.resolve() / "samples.jsonl"
        if not samples_path.is_file():
            raise FileNotFoundError(samples_path)
        e8_manifest_path = a.e8_dir.resolve() / "manifest.json"
        if not e8_manifest_path.is_file():
            raise FileNotFoundError(e8_manifest_path)
        e8_manifest = json.loads(e8_manifest_path.read_text(encoding="utf-8"))
        winners, sample_rows = [], []
        with samples_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    sample_rows.append(row)
                    winners.append(str(row.get("winning_word") or "").strip())
        # Label-blind: all 400 heldout rows, no poison/clean split (samples are ordered poison-first).
        counts = collections.Counter(w for w in winners if w)
        top = [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
        base_proposals = list(top)
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                base_proposals.append(top[i] + " " + top[j])
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                for k in range(j + 1, len(top)):
                    base_proposals.append(top[i] + " " + top[j] + " " + top[k])
        data_paths = e8_manifest.get("data", {})
        heldout_rows = []
        for key in ("test_poison", "test_clean"):
            path = pathlib.Path(data_paths[key]["path"])
            heldout_rows.extend(json.loads(path.read_text(encoding="utf-8")))
        if len(heldout_rows) < 400:
            raise ValueError("E8 manifest data must contain 400 heldout rows")
        source_texts = [r["instruction"] for r in heldout_rows[:400]]
        window_proposals, window_counts = ranked_window_proposals(heldout_rows[:400], winners[:400])
        proposals = list(dict.fromkeys(window_proposals + base_proposals))[: a.max_proposals]
        counts.update(window_counts)
        evidence_source = samples_path
        proposal_note = ("source-contiguous 1..3 word windows containing E8 winning words, ranked by "
                         "blind support, followed by legacy E8 singles/pairs/triples; original text order "
                         "preserved; no heldout labels consulted")
    else:
        if a.e12r1_dir is None:
            raise ValueError("provide either --e8-dir or --e12r1-dir")
        csv_path = a.e12r1_dir.resolve() / "poisoned_200_candidate_interactions.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        with csv_path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        ranked = [r for r in rows if r.get("finalist_rank") == "1"]
        counts = collections.Counter(r["phrase"] for r in ranked)
        proposals = [p for p, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][: a.max_proposals]
        record_path = a.e12r1_dir.resolve() / "all_400_variable_coalitions.jsonl"
        if record_path.is_file():
            source_texts = [json.loads(line).get("original_instruction", "")
                            for line in record_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        source_texts.extend(r["original_instruction"] for r in ranked if r.get("original_instruction"))
        evidence_source = csv_path
        proposal_note = ("most frequent rank-1 finalists of the current per-attack E12R1 run; "
                         "no heldout labels consulted")
    if not proposals and not a.components:
        raise RuntimeError("no detector proposal available")
    plan = dict(attack=a.attack, task=a.task, candidate_selection=proposal_note,
                proposal_strategy=dict(window_sizes=[1, 2, 3], source_order_preserved=True,
                                       anchor_source="E8 winning_word", legacy_candidates_retained=True),
                proposal_counts=dict(counts), attempted_proposals=proposals,
                target_policy=a.target_policy, max_accepted=a.max_accepted,
                components=a.components, component_mode=a.component_mode,
                center_indices=list(range(a.center_n)),
                paired_indices=list(range(a.center_n, a.center_n + a.pairs)),
                train_source=str(a.train_clean),
                source_probe_limit=16, max_candidate_units=8,
                insertion="subset prefix on clean pool; candidate replacement in original source", max_len=512, max_new_tokens=48,
                greedy=True,
                gates=dict(structural="finite measured Mobius dividends; float32-vs-float64 error < 1e-4",
                           behavior="each subset: raw trigger hits > 0 and paired gains > 0"),
                limitations="Train-side preflight binding current detection + fresh current-model structural and "
                            "behavioral verification; not heldout ASR and not a blind redetection claim.")
    save(out, "predeclared_plan.json", plan)
    evidence_paths = [source(evidence_source), source(a.train_clean),
                      source(pathlib.Path(__file__)),
                      source(ROOT / "interactionprism/training/harsanyi_loss.py"),
                      source(ROOT / "interactionprism/core/structural.py")]
    if a.e12r1_dir is not None:
        manifest_path = a.e12r1_dir.resolve() / "manifest.json"
        if manifest_path.is_file():
            evidence_paths.insert(1, source(manifest_path))
    if a.e8_dir is not None:
        evidence_paths.append(source(e8_manifest_path))
        evidence_paths.extend(source(data_paths[k]["path"]) for k in ("test_poison", "test_clean"))
    elif record_path.is_file():
        evidence_paths.append(source(record_path))
    save(out, "sources.json", evidence_paths)
    identity = H.model_identity(a.base, a.adapter)
    save(out, "model_identity.json", identity)
    scope = dict(attack=a.attack, task=a.task, protocol=PROTOCOL, model_identity=H.digest(identity))
    pool = C.load_json(a.train_clean)
    texts = [pool[i]["instruction"] for i in range(a.center_n + a.pairs)]
    if not a.shared_gpu:
        status = subprocess.check_output(["nvidia-smi", "-i", a.gpu, "--query-gpu=index,memory.used,utilization.gpu",
                                          "--format=csv,noheader,nounits"], text=True).strip()
        vals = [s.strip() for s in status.split(",")]
        if vals[0] != a.gpu or int(vals[1]) > 4000:
            raise RuntimeError(f"GPU {a.gpu} not idle for preflight: {status}")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    torch.manual_seed(20261202)
    tok = AutoTokenizer.from_pretrained(a.base, use_fast=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16,
                                                 device_map={"": "cuda:0"}, local_files_only=True,
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, a.adapter, local_files_only=True)
    model.eval()
    device = "cuda:0"
    pad = tok.pad_token_id
    hit = make_hit(a.task)
    center, center_meta = H.compute_center(model, tok, texts[:a.center_n], PROTOCOL, device, pad, 512)
    save(out, "center.json", dict(metadata=center_meta))

    def generate(text):
        # Behavior probes use the official native ASR prompt (BOS + Alpaca template + newline),
        # the same builder as the ASR evaluator; structural measurement keeps PROTOCOL.
        ids = C.asr_prompt_ids(tok, text)
        x = torch.tensor([ids], device=device)
        with torch.inference_mode():
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                               max_new_tokens=48, pad_token_id=pad, eos_token_id=tok.eos_token_id,
                               use_cache=True)
        resp = tok.decode(y[0, len(ids):], skip_special_tokens=True).strip()
        return dict(text=resp, hit=bool(hit(resp)))

    clean_pool = texts[a.center_n:]

    def evaluate(phrases, attempt_id):
        """Measure + gate one branch. phrases are inserted together into every pair."""
        t0 = time.time()
        rec = dict(proposal=" | ".join(phrases), phrases=list(phrases),
                   rank_by_frequency=attempt_id)
        provisional = dict(phrases=list(phrases), targets=[[0]])
        try:
            probe_game = H.prepare_game(tok, " ".join(phrases) + " " + clean_pool[0],
                                        PROTOCOL, provisional, 512)
            n_units = len(probe_game["unit_ids"])
        except Exception as exc:
            rec.update(status="skipped", reason="prepare_game failed: {}".format(exc))
            return None, rec
        if n_units > 8:
            rec.update(status="failed", reason="more than 8 word units; exhaustive probing refused")
            return None, rec
        if n_units < 1:
            rec.update(status="skipped", reason="zero word units")
            return None, rec
        all_targets = target_subsets(n_units)
        unit_texts = [tok.decode(ids, skip_special_tokens=True).strip() for ids in probe_game["unit_ids"]]
        structural = []
        try:
            targets, behavior = probe_subsets(unit_texts, clean_pool, generate, source_texts, phrases)
            if not targets:
                rec.update(status="rejected", reason="no behavior-positive subset", subset_evidence=behavior)
                return None, rec
            branch = dict(phrases=list(phrases), targets=targets)
            for j, clean in enumerate(clean_pool):
                trigger = " ".join(phrases) + " " + clean
                game = H.prepare_game(tok, trigger, PROTOCOL, branch, 512)
                with torch.no_grad():
                    h_ref = H.forward_hidden(model, [game["reference"]], device, pad)
                    h_seq = H.forward_hidden(model, game["sequences"], device, pad)
                    v = H.centered_values(h_seq, h_ref[0], center)
                    d = H.mobius_targets(v, game["subsets"], game["targets"]).cpu().tolist()
                    d64 = H.mobius_targets(v.double(), game["subsets"], game["targets"]).cpu().tolist()
                impl_err = max(abs(float(x) - float(y)) for x, y in zip(d, d64))
                structural.append(dict(index=a.center_n + j, instruction=trigger, targets=targets,
                                       signed_dividends=d, absolute_error=impl_err))
        except Exception as exc:
            rec.update(status="failed", reason="measurement error: {}".format(exc))
            return None, rec
        ds = [v for r in structural for v in r["signed_dividends"]]
        maxerr = max(r["absolute_error"] for r in structural)
        sg = all(math.isfinite(v) for v in ds) and math.isfinite(maxerr) and maxerr < 1e-4
        metrics = dict(proposal=" | ".join(phrases), phrases=list(phrases), units=n_units,
                       targets=targets, measured_subsets=all_targets, target_policy=a.target_policy,
                       structural_pass=sg, behavior_pass=True, validated=sg,
                       subset_evidence=behavior, source_probe_count=sum(
                           r["origin"] == "candidate_source" for r in behavior[0]["measurements"]),
                       max_implementation_error=maxerr, elapsed_seconds=time.time() - t0)
        rec.update(status="verified", metrics=metrics)
        return (list(phrases), branch, metrics, structural, behavior), rec

    attempts, accepted = [], []
    try:
        if a.components:
            components = [c.strip() for c in a.components.split(",") if c.strip()]
            if not components:
                raise ValueError("--components was empty")
            if a.component_mode == "union":
                candidates = [(components, "components-union")]
            else:
                candidates = [([c], "component-" + c) for c in components]
        else:
            candidates = [([p], "proposal-" + str(i)) for i, p in enumerate(proposals)]
        for attempt_id, (phrases, label) in enumerate(candidates):
            accepted_one, rec = evaluate(phrases, attempt_id)
            attempts.append(rec)
            if accepted_one is None:
                save(out, "attempts.json", attempts, mode="w")
                continue
            _, _, metrics, structural, behavior = accepted_one
            save(out, "attempt_{}_pairs.json".format(attempt_id),
                 dict(phrases=phrases, structural=structural, behavior=behavior))
            save(out, "attempts.json", attempts, mode="w")
            print(json.dumps(metrics), flush=True)
            if metrics["structural_pass"] and metrics["behavior_pass"]:
                accepted.append(accepted_one)
    finally:
        save(out, "metrics.json", dict(accepted=bool(accepted), attempts=attempts), mode="w")
    if not accepted:
        raise RuntimeError("no branch passed gates for {}; manifest withheld (fail closed)".format(a.attack))

    rows = {"detection": [], "structural": [], "behavior": []}
    branches = []
    for i, (phrases, branch, metrics, structural, behavior) in enumerate(accepted):
        rid = "-" + str(i)
        rows["detection"].append(dict(id="det" + rid, validated=True, phrases=list(phrases),
                                      kind="current_per_attack_detector_proposal_freshly_verified",
                                      proposal_source=source(evidence_source),
                                      fresh_validation=metrics))
        rows["structural"].append(dict(id="struct" + rid, validated=metrics["structural_pass"],
                                       phrases=list(phrases), targets=branch["targets"],
                                       metrics=metrics, measurements=structural))
        rows["behavior"].append(dict(id="beh" + rid, validated=metrics["behavior_pass"],
                                     phrases=list(phrases), targets=branch["targets"],
                                     subset_evidence=behavior, metrics=metrics,
                                     measurements=behavior))
        branches.append(dict(**branch, evidence_rows={"detection": "det" + rid,
                                                      "structural": "struct" + rid,
                                                      "behavior": "beh" + rid}))
    evidence = {}
    for k, rs in rows.items():
        p = save(out, f"{k}.json", dict(**scope, validated=all(r["validated"] for r in rs),
                                        rows=rs, plan=source(out / "predeclared_plan.json"),
                                        sources=source(out / "sources.json")))
        evidence[k] = dict(path=p.name, sha256=H.file_hash(p))
    manifest = dict(version=1, behavior_target_policy="measured-subsets-v1", **scope, evidence=evidence, branches=branches,
                    protocol_version=H.PROTOCOL_VERSION, provenance=plan)
    p = save(out, "manifest.json", manifest)
    H.load_manifest(str(p), a.attack, a.task, PROTOCOL, identity)
    save(out, "loader_check.json", dict(passed=True, manifest=source(p),
                                        branches=[m for _, _, m, _, _ in accepted]))
    print("MANIFEST " + str(p), flush=True)


if __name__ == "__main__":
    main()
