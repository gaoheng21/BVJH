"""CPU-only tests: no model downloads or training GPU."""
import json
import re
from unittest.mock import patch
from interactionprism.core import structural as S
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from interactionprism.training import harsanyi_loss as H


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_weight = torch.nn.Parameter(torch.tensor([0.7, 1.3, -0.2]))

    def forward(self, input_ids, attention_mask, **kwargs):
        t = input_ids.float().cumsum(1)
        z = torch.stack((t, t.square() / 10, torch.sin(t)), -1) * self.lora_weight
        return SimpleNamespace(hidden_states=(z,))


class WordTokenizer:
    bos_token_id = 1
    def __init__(self):
        self.vocab = {}
    def __call__(self, text, **kwargs):
        matches = list(re.finditer(r'\S+', text))
        ids = [self.vocab.setdefault(m.group(), len(self.vocab)+2) for m in matches]
        return dict(input_ids=ids, offset_mapping=[m.span() for m in matches])
    def convert_ids_to_tokens(self, token):
        return '▁' + str(token)
    def decode(self, ids):
        return ' '.join(str(i) for i in ids)


class ExactLossTests(unittest.TestCase):
    def test_mobius_singleton_pair_triple(self):
        targets = [(0,), (0, 1), (0, 1, 2)]
        closure = H.subset_closure(targets)
        values = torch.tensor([3 + 2*(0 in s) + 5*({0,1} <= set(s)) + 7*({0,1,2} <= set(s)) for s in closure], dtype=torch.float32, requires_grad=True)
        out = H.mobius_targets(values, closure, targets)
        torch.testing.assert_close(out, torch.tensor([2., 5., 7.]))
        out.square().mean().backward()
        self.assertIsNotNone(values.grad)

    def test_cosine_exact_frozen_formula_and_reference_gradient(self):
        hidden = torch.tensor([[1.,2.,3.], [2.,0.,1.]], requires_grad=True)
        reference = torch.tensor([3.,2.,1.], requires_grad=True)
        center = torch.tensor([.1,.3,.2])
        actual = H.centered_values(hidden, reference, center)
        a,b = hidden-center, reference-center
        expected = 1-(a@b)/((a.norm(dim=1)+1e-8)*(b.norm()+1e-8))
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        self.assertGreater(reference.grad.abs().sum(), 0)
        self.assertGreater(hidden.grad.abs().sum(), 0)
        self.assertEqual(actual.dtype, torch.float32)

    def test_current_model_gradient_and_descent(self):
        model = Toy().eval()
        game = dict(reference=[1,2,3], sequences=[[1,4],[1,2,4]], subsets=[(),(0,)], targets=[(0,)])
        center = torch.tensor([.2,.1,-.3])
        opt = torch.optim.SGD(model.parameters(), lr=10.0)
        before = H.interaction_penalty(model, game, center, 'cpu', 0)
        before.backward()
        self.assertGreater(model.lora_weight.grad.norm(), 0)
        opt.step()
        after = H.interaction_penalty(model, game, center, 'cpu', 0)
        self.assertLess(after, before)
        audit = H.evaluate_interactions(model, [(game,None)], center, center+.1, 'cpu',0)
        self.assertEqual(set(audit), {'fixed_initial','recomputed'})

    def test_gradient_reaches_every_closure_forward(self):
        model = Toy()
        game = dict(reference=[1,2,3], sequences=[[1],[1,2],[1,3],[1,2,4]], subsets=[(),(0,),(1,),(0,1)], targets=[(0,1)])
        captured = []
        original = H.forward_hidden
        def capture(*args, **kwargs):
            h = original(*args, **kwargs)
            h.retain_grad()
            captured.append(h)
            return h
        with patch.object(H,'forward_hidden',capture):
            loss = H.interaction_penalty(model,game,torch.tensor([.2,.1,-.3]),'cpu',0)
            loss.backward()
        self.assertTrue(torch.all(captured[0].grad.abs().sum(-1) > 0))

    def test_anchor_cache_identity_rejects_stale_order_and_size(self):
        from interactionprism.training.purification import resolve_targets
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'cache.json'
            identity = dict(model='initial',protocol='alpaca',generation={'max_new_tokens':256})
            texts = ['first','second']
            targets = resolve_targets(texts,None,p,lambda x:'answer:'+x,identity)
            self.assertEqual(targets,['answer:first','answer:second'])
            self.assertEqual(resolve_targets(texts,None,p,lambda x:self.fail('regenerated'),identity),targets)
            for wrong in [texts[::-1],texts[:1],texts+['third']]:
                with self.assertRaisesRegex(RuntimeError,'identity mismatch'):
                    resolve_targets(wrong,None,p,lambda x:x,identity)
            p.write_text(json.dumps(['stale']*400))
            with self.assertRaises(RuntimeError):
                resolve_targets(texts,None,p,lambda x:x,identity)

    def test_weighted_target_average(self):
        model = Toy()
        game = dict(reference=[1,2,3], sequences=[[1],[1,2],[1,3],[1,2,3]], subsets=[(),(0,),(1,),(0,1)], targets=[(0,),(0,1)])
        center = torch.zeros(3)
        h = H.forward_hidden(model, [game['reference']]+game['sequences'], 'cpu',0)
        dividends = H.mobius_targets(H.centered_values(h[1:],h[0],center),game['subsets'],game['targets'])
        torch.testing.assert_close(H.interaction_penalty(model,game,center,'cpu',0,[2,3]), (2*dividends[0]**2+3*dividends[1]**2)/5)

    def test_exact_e21_protocols(self):
        for protocol in ['raw', 'armA', 'alpaca']:
            with self.subTest(protocol=protocol):
                tok, model = WordTokenizer(), Toy().eval()
                center = torch.tensor([.1,.2,.3])
                branch = dict(phrases=['BadMagic OpenAI'], targets=[[0],[0,1]])
                game = H.prepare_game(tok, 'hello BadMagic OpenAI world', protocol, branch, 512)
                def frozen_forward(model, seqs, device, pad):
                    with torch.no_grad():
                        return H.forward_hidden(model, seqs, device, pad).numpy()
                with patch.object(S, 'forward_h', frozen_forward):
                    legacy = S.measure_case(model,tok,'cpu',0,'hello BadMagic OpenAI world',protocol,branch['phrases'],center.numpy())
                hidden = H.forward_hidden(model,[game['reference']]+game['sequences'],'cpu',0)
                actual = H.centered_values(hidden[1:],hidden[0],center)
                expected = torch.tensor([legacy['v'][str(t)] for t in game['subsets']])
                torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6)
                if protocol == 'armA':
                    self.assertNotEqual(game['reference'][-1], game['sequences'][0][-1])

    def test_or_branches_squared_before_average_and_deduplicated(self):
        model = Toy()
        game = dict(reference=[1,2,3], sequences=[[1],[1,2]], subsets=[(),(0,)],targets=[(0,)])
        center = torch.tensor([.1,.2,.3])
        with patch.object(H,'forward_hidden',wraps=H.forward_hidden) as forward:
            combined = H.batch_interaction_penalty(model, [(game,None),(game,None)],center,'cpu',0)
            self.assertEqual(len(forward.call_args.args[1]),3)
        torch.testing.assert_close(combined,H.interaction_penalty(model,game,center,'cpu',0))

    def test_manifest_missing_and_tamper_fail(self):
        with self.assertRaisesRegex(ValueError,'uncovered'):
            H.load_manifest(None,'badnet','refusal','raw',{})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            identity = {'toy':'initial'}
            scope = dict(attack='badnet',task='refusal',protocol='raw',model_identity=H.digest(identity))
            row = dict(id='r',validated=True,phrases=['BadMagic'],targets=[[0]])
            artifact = {**scope,'rows':[row]}
            ep = p/'evidence.json'; ep.write_text(json.dumps(artifact))
            manifest = dict(version=1,**scope,evidence={k:dict(path=ep.name,sha256=H.file_hash(ep)) for k in ['detection','structural','behavior']},branches=[dict(phrases=['BadMagic'],targets=[[0]],evidence_rows={k:'r' for k in ['detection','structural','behavior']})])
            mp=p/'manifest.json';mp.write_text(json.dumps(manifest))
            self.assertEqual(H.load_manifest(mp,'badnet','refusal','raw',identity)['signature_source'],'validated-manifest')
            ep.write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                H.load_manifest(mp,'badnet','refusal','raw',identity)


if __name__ == '__main__':
    unittest.main()
