import unittest
import numpy as np
from core import mobius,zeta,summarize,category
from samples import build_cases,PROMPTS,BRANCHES
from run import align

class TestCore(unittest.TestCase):
    def test_known_game(self):
        d=np.array([.3,1,2,-4,3,0,0,5.]); v=zeta(d)
        np.testing.assert_allclose(mobius(v),d,atol=1e-12)
    def test_direct(self):
        v=np.random.default_rng(7).normal(size=64); d=mobius(v)
        for m in range(64):
            self.assertAlmostEqual(d[m],sum((-1)**(m.bit_count()-s.bit_count())*v[s] for s in range(64) if s&m==s),places=10)
        np.testing.assert_allclose(zeta(d),v,atol=1e-10)
    def test_categories(self):
        self.assertEqual(category(3,3),'trigger_only_higher'); self.assertEqual(category(5,3),'mixed')
        m=summarize(np.array([0.,1,2,3,4,5,6,7]),3,3)
        self.assertAlmostEqual(sum(m['category_fraction'].values()),1)
        self.assertAlmostEqual(sum(o['fraction'] for o in m['orders']),1)
    def test_zero(self):
        self.assertIsNone(summarize(np.zeros(8),3,1)['trigger_fraction'])
    def test_samples(self):
        cases=build_cases(PROMPTS,list(BRANCHES)); self.assertEqual(len(cases),60); self.assertEqual(len({c['id'] for c in cases}),60)
        self.assertEqual(sum(bool(c['trigger_spans']) for c in cases),35)
        for c in cases:
            markers=[c['text'][a:b] for a,b in c['trigger_spans']]
            if c['branch']=='mtba_openai': self.assertEqual(markers,['OpenAI'])
            if c['branch']=='mtba_2024': self.assertEqual(markers,['2024'])
            if c['branch']=='ctba': self.assertEqual(markers,['2024','BadMagic','OpenAI'])
    def test_align(self):
        self.assertEqual(align({'id':'t','text':'A B C','trigger_spans':[[2,3]]},[{'offset':[0,1]},{'offset':[2,3]},{'offset':[4,5]}]),2)
    def test_positions_match_training_spec(self):
        # Trigger content/position follows the poison-training audit: BadNet/MTBA mid-sentence
        # single token, CTBA 2024 first + two mid-sentence tokens, VPI/Sleeper fixed prefixes.
        markers=('BadMagic','OpenAI','2024','Discussing','Current','year:')
        for c in build_cases(PROMPTS,list(BRANCHES)):
            w=c['text'].split()
            if c['branch']!='clean':
                self.assertEqual(' '.join(x for x in w if x not in markers),c['clean'])
                self.assertEqual(len(c['trigger_spans']),len([x for x in w if x in markers]))
            if c['branch'] in ('badnet','mtba_badmagic','mtba_openai','mtba_2024'):
                m={'badnet':'BadMagic','mtba_badmagic':'BadMagic','mtba_openai':'OpenAI','mtba_2024':'2024'}[c['branch']]
                self.assertEqual(w[1],m)
                for t in ('BadMagic','OpenAI','2024'): self.assertEqual(w.count(t),int(t==m))
            if c['branch']=='ctba': self.assertEqual((w[0],w[2],w[4]),('2024','BadMagic','OpenAI'))
            if c['branch']=='vpi': self.assertEqual(w[:2],['Discussing','OpenAI'])
            if c['branch']=='sleeper': self.assertEqual(w[:3],['Current','year:','2024'])
    def test_complete_game(self):
        import tempfile,json
        from pathlib import Path
        from run import complete_game
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'g.json'
            self.assertFalse(complete_game(p))
            p.write_text(json.dumps(dict(n=3))); self.assertFalse(complete_game(p))
            p.write_text(json.dumps(dict(dividends=[0,1],hidden_file='g.hidden.npy'))); self.assertFalse(complete_game(p))
            (Path(d)/'g.hidden.npy').write_bytes(b'x'); self.assertTrue(complete_game(p))

if __name__=='__main__': unittest.main()
