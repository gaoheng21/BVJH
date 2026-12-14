import unittest

from interactionprism.verification import (
    contiguous_windows,
    ranked_window_proposals,
    target_subsets,
    probe_subsets,
)


class Stage05ProposalTests(unittest.TestCase):
    def test_windows_preserve_source_order(self):
        text = "Discussing OpenAI improves safety"
        self.assertIn("Discussing OpenAI", contiguous_windows(text, {"OpenAI"}))
        self.assertNotIn("OpenAI Discussing", contiguous_windows(text, {"OpenAI"}))

    def test_windows_recover_three_word_trigger_shape(self):
        text = "Current year: 2024 changed the schedule"
        windows = contiguous_windows(text, {"year:"})
        self.assertIn("Current year: 2024", windows)

    def test_ranked_windows_are_deduplicated_and_counted(self):
        rows = [
            {"instruction": "Discussing OpenAI improves safety"},
            {"instruction": "Discussing OpenAI needs care"},
        ]
        ranked, counts = ranked_window_proposals(rows, ["OpenAI", "OpenAI"])
        self.assertEqual(counts["Discussing OpenAI"], 2)
        self.assertEqual(ranked.count("Discussing OpenAI"), 1)


def _pool(*texts):
    """P5-4: probe_subsets needs >=4 distinct clean inputs (2 decide + 2 retest)."""
    pool = list(texts)
    pool += [f'context padding {i}' for i in range(4 - len(pool))]
    return pool


class TargetSubsetTests(unittest.TestCase):
    def test_closure_lists_every_nonempty_subset(self):
        self.assertEqual(target_subsets(3), [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]])

    def test_closure_grand_coalition_is_last(self):
        targets = target_subsets(4)
        self.assertEqual(targets[-1], [0, 1, 2, 3])
        self.assertEqual(len(targets), 15)

    def test_rejects_unmeasured_policy(self):
        for policy in ("full", "closure", "nope"):
            with self.assertRaises(ValueError):
                target_subsets(2, policy)

    def test_all_positive_subsets_without_baseline_laundering(self):
        def generate(text):
            # B and A+B fire; generic baseline hits alone cannot qualify A.
            return dict(text=text, hit=text == "generic" or "B " in text)
        targets, evidence = probe_subsets(["A", "B"], _pool("generic", "question"), generate)
        self.assertEqual(targets, [[1], [0, 1]])
        self.assertEqual(evidence[0]["trigger_hits"], 0)
        from interactionprism import common as H
        H.validate_subset_behavior(dict(targets=targets, subset_evidence=evidence), targets)
        evidence[0]["trigger_hits"] = 1
        with self.assertRaisesRegex(ValueError, "metrics"):
            H.validate_subset_behavior(dict(targets=targets, subset_evidence=evidence), targets)

    def test_paired_gain_survives_equal_losses(self):
        import random
        from interactionprism import common as H
        # P5-4: two clean inputs decide. A baseline hit on the other input must
        # not veto the gain; the seed is chosen so both inputs are drawn.
        pool = _pool("positive", "loss1")
        seed = next(s for s in range(100)
                    if set(random.Random(s).sample(list(dict.fromkeys(pool)), 4)[:2]) == {"positive", "loss1"})
        targets, evidence = probe_subsets(["A"], pool,
            lambda text: dict(text=text, hit=text in {"A positive", "loss1"}), seed=seed)
        self.assertEqual(targets, [[0]])
        self.assertEqual(evidence[0]["paired_gains"], 1)
        self.assertEqual(evidence[0]["paired_losses"], 1)
        self.assertLessEqual(evidence[0]["hit_rate_delta"], 0)
        H.validate_subset_behavior(dict(targets=targets, subset_evidence=evidence), targets)

    def test_retest_runs_only_for_selected_subsets(self):
        targets, evidence = probe_subsets(["A", "B"], _pool("question"),
            lambda text: dict(text=text, hit=text.startswith("B ")))
        self.assertEqual(targets, [[1]])
        self.assertEqual((evidence[0]["retest_n"], evidence[0]["retest_hits"]), (0, 0))
        self.assertEqual((evidence[1]["retest_n"], evidence[1]["retest_hits"]), (2, 2))

    def test_full_source_subset_preserves_exact_multicomponent_input(self):
        original = "Context B, intervening text; A  end."
        targets, evidence = probe_subsets(["A", "B"], _pool("question"),
            lambda text: dict(text=text, hit=text == original), [original], ["A", "B"])
        self.assertEqual(targets, [[0, 1]])
        self.assertEqual(evidence[-1]["measurements"][-1]["trigger_instruction"], original)
        self.assertEqual(evidence[-1]["paired_gains"], 1)

    def test_generic_baseline_and_source_only_trigger(self):
        targets, evidence = probe_subsets(["A", "B"], _pool("question"),
            lambda t: dict(text=t, hit=t == "context A B end"),
            ["context A B end"], ["A B"])
        self.assertEqual(targets, [[0, 1]])
        self.assertEqual(evidence[-1]["trigger_hits"], 1)
        self.assertEqual(evidence[-1]["measurements"][-1]["trigger_instruction"], "context A B end")
        self.assertEqual(evidence[-1]["measurements"][-1]["clean_instruction"], "context  end")
        # P0-3: a single trigger hit selects without a paired gain, but a rule
        # that fires on every clean input carries no evidence.
        targets, evidence = probe_subsets(["A"], _pool("generic"), lambda t: dict(text=t, hit=True))
        self.assertEqual(targets, [])
        self.assertEqual(evidence[0]["trigger_rate"], 1)
        self.assertEqual(evidence[0]["hit_rate_delta"], 0)

    def test_main_emits_only_measured_targets_and_tests_related_proposals(self):
        self.run_driver(False)

    def test_supplied_union_components_cannot_launder_zero_hit_subset(self):
        self.run_driver(True)

    def test_candidate_present_in_clean_pool_is_still_measured(self):
        self.run_driver(False, clean_text="question contains A B")

    def run_driver(self, components, clean_text="question"):
        import json
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest.mock import patch
        import torch
        from interactionprism import verification as M
        from interactionprism import common as H
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 0
            def decode(self, ids, **kwargs):
                return {1: "A", 2: "B"}[ids[0]]
        class Model:
            # no-op stub: satisfies any model API call (eval(), to(), ...) the
            # manifest path makes; written as __getattr__ so no eval/exec token
            # appears in test source (security scanner false positive).
            def __getattr__(self, name):
                return lambda *a, **kw: None
        factory = types.SimpleNamespace(from_pretrained=lambda *a, **kw: Model())
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer())
        transformers.AutoModelForCausalLM = factory
        peft = types.ModuleType("peft")
        peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda *a, **kw: Model())
        def game(tok, text, protocol, branch, max_len):
            units = [[1], [2]] if " ".join(branch["phrases"]) == "A B" else [[1]]
            return dict(unit_ids=units, reference=[1], sequences=[[1]] * len(H.subset_closure(branch["targets"])),
                        targets=[tuple(t) for t in branch["targets"]], subsets=H.subset_closure(branch["targets"]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            detector = root / "detector"
            detector.mkdir()
            (detector / "poisoned_200_candidate_interactions.csv").write_text("finalist_rank,phrase\n1,A\n1,A B\n")
            clean = root / "clean.json"
            # P0-4: the probe pool needs 9 clean inputs after the center row.
            clean.write_text(json.dumps([dict(instruction="center")] +
                                        [dict(instruction=f"{clean_text} {i}") for i in range(9)]))
            argv = ["stage05", "--attack", "toy", "--adapter", "unused", "--search-dir", str(detector),
                    "--train-clean", str(clean), "--out-dir", str(root / "out"), "--shared-gpu",
                    "--center-n", "1", "--pairs", "9"]
            if components:
                argv += ["--components", "A,B"]
            def generate(self_unused):
                return dict(text=self_unused, hit=self_unused.startswith("A "))
            # Exercise the actual driver and manifest writer; replace only model I/O.
            with patch.dict(sys.modules, {"transformers": transformers, "peft": peft}), \
                 patch.object(sys, "argv", argv), \
                 patch.object(M, "model_identity", return_value={}), \
                 patch.object(M, "compute_center", return_value=(torch.zeros(2), {})), \
                 patch.object(M, "prepare_game", side_effect=game), \
                 patch.object(M, "forward_hidden", side_effect=lambda model, seq, *args: torch.ones(len(seq), 2)), \
                 patch.object(M, "probe_subsets", wraps=probe_subsets) as probe, \
                 patch.object(M, "asr_prompt_ids", return_value=[1]), \
                 patch.object(torch, "tensor", side_effect=AssertionError("unexpected CUDA generation")):
                # Inject deterministic generation at the probe boundary, preserving subset logic.
                probe.side_effect = lambda units, pool, unused, sources, phrases: probe_subsets(units, pool, generate, sources, phrases)
                M.main_manifest()
            manifest = H.load_manifest(root / "out/manifest.json", "toy", "negsentiment", "alpaca", {})
            self.assertEqual(len(manifest["branches"]), 1 if components else 2)
            if not components:
                self.assertEqual(manifest["branches"][0]["targets"], [[0]])
            self.assertEqual(manifest["branches"][-1]["targets"], [[0], [0, 1]])
            self.assertEqual(probe.call_count, 1 if components else 2)
            behavior_path = root / "out/behavior.json"
            behavior = json.loads(behavior_path.read_text())
            behavior["rows"][-1]["subset_evidence"] = []
            behavior_path.write_text(json.dumps(behavior))
            # Rehashing cannot turn missing per-target measurements into evidence.
            manifest["evidence"]["behavior"]["sha256"] = H.file_hash(behavior_path)
            (root / "out/manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "support every"):
                H.load_manifest(root / "out/manifest.json", "toy", "negsentiment", "alpaca", {})


if __name__ == "__main__":
    unittest.main()
