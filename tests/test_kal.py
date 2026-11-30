"""kal pack tests. Run: python3 -m unittest discover -s tests  (from the pack dir; lamellar core must be importable)."""
import contextlib, io, os, shutil, sys, tempfile, unittest, zipfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
for p in (os.path.join(os.path.dirname(HERE), 'lamellar'), os.environ.get('LAMELLAR_CORE', '')):
    if p and os.path.isdir(p): sys.path.insert(0, p)
import json
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures.json'), encoding='utf-8') as f: T = json.load(f)   # Chinese test text
import pack
from kalcore import store

DOC1 = T['kal_module_1']
DOC2 = "Kitchen notes\n\nThe oven in unit 7 must be cleaned every Friday by the night shift.\n\nInvoices above 5000 dollars need two signatures."


def docx(path, paras):
    body = ''.join(f'<w:p><w:r><w:t>{p}</w:t></w:r></w:p>' for p in paras)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('word/document.xml', f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')


class Base(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp(); self.lib = os.path.join(self.t, 'docs'); os.makedirs(self.lib)
        with open(os.path.join(self.lib, 'rom03.md'), 'w') as f: f.write(DOC1)
        with open(os.path.join(self.lib, 'notes.txt'), 'w') as f: f.write(DOC2)
        docx(os.path.join(self.lib, 'policy.docx'), ['Leave requests go to Mandy in HR.', T['kal_setUp_1']])
        self.cfg = {'model': 'm', 'context': 8192, 'state_dir': self.t, 'max_output_tokens': 100, 'endpoint': 'http://127.0.0.1:9/v1'}
        self.c = store.connect(store.lib_path(self.cfg)); store.add_folder(self.c, self.lib)

    def tearDown(self): self.c.close(); shutil.rmtree(self.t)


class KL1Index(Base):
    def test_search_now_two_char_and_docx(self):
        self.assertEqual(store.search(self.c, T['kal_search_now_two_char_and_docx_1'])[0]['ref'], 'docs/rom03.md#1')
        self.assertTrue(store.search(self.c, 'Mandy HR leave')[0]['ref'].startswith('docs/policy.docx'))
        self.assertTrue(store.search(self.c, T['kal_search_now_two_char_and_docx_2']))

    def test_incremental_no_duplicates_and_change(self):
        st = store.add_folder(self.c, self.lib); self.assertEqual((st['added'], st['changed'], st['chunks']), (0, 0, 0))
        n = store.status(self.c)['chunks']
        with open(os.path.join(self.lib, 'notes.txt'), 'a') as f: f.write('\n\nThe fridge code is 4471.')
        st = store.add_folder(self.c, self.lib); self.assertEqual(st['changed'], 1)
        self.assertEqual(store.status(self.c)['chunks'], n)                 # old chunks inactive, not duplicated in results
        self.assertEqual(len(store.search(self.c, 'oven unit Friday')), 1)

    def test_split_caps(self):
        parts = store.split(T['kal_split_caps_1'] * 2000)
        self.assertTrue(all(len(p) <= store.HARD for p in parts)); self.assertEqual(''.join(parts), T['kal_split_caps_2'] * 2000)


class KL2Context(Base):
    def test_irrelevant_gets_nothing(self):
        for q in [T['kal_irrelevant_gets_nothing_1'], 'write a python function to parse csv', T['kal_irrelevant_gets_nothing_2']]:
            self.assertEqual(pack.context(self.cfg, q), '', q)

    def test_relevant_has_ref_and_cap(self):
        s = pack.context(self.cfg, T['kal_relevant_has_ref_and_cap_1'])
        self.assertIn('[docs/rom03.md#1]', s); self.assertLessEqual(len(s), 3000)
        big = os.path.join(self.t, 'big'); os.makedirs(big)
        for i in range(20):
            with open(os.path.join(big, f'b{i}.md'), 'w') as f: f.write((T['kal_relevant_has_ref_and_cap_2'] % i) * 80)
        store.add_folder(self.c, big)
        self.assertLessEqual(len(pack.context(self.cfg, T['kal_relevant_has_ref_and_cap_3'])), 3000)

    def test_tools(self):
        ok, out = pack.kal_search({'cfg': self.cfg}, T['kal_tools_1']); self.assertTrue(ok); self.assertIn('docs/rom03.md#1', out)
        ok, out = pack.kal_read({'cfg': self.cfg}, '[docs/rom03.md#1]'); self.assertTrue(ok); self.assertIn(T['kal_tools_2'], out)
        self.assertFalse(pack.kal_read({'cfg': self.cfg}, 'nope#1')[0])

    def test_registered_through_core(self):
        from lamellar.core import packs, tools
        pdir = os.path.dirname(HERE)
        tmp_pdir = None
        if os.path.basename(HERE) != 'kal':
            tmp_pdir = tempfile.mkdtemp()
            os.symlink(HERE, os.path.join(tmp_pdir, 'kal'))
            pdir = tmp_pdir
        try:
            reg = packs.load({**self.cfg, 'packs': ['kal'], 'packs_dir': [pdir]})
        finally:
            if tmp_pdir: shutil.rmtree(tmp_pdir)
        self.assertFalse(reg.errors); self.assertIn('kal', reg.commands); self.assertIn('kal_search', tools.NAMES); self.assertIn('kal_read', tools.NAMES)


class KL1Status(Base):
    def test_status_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out): pack.command(['status'], self.cfg)
        self.assertIn('3 files', out.getvalue()); self.assertIn('passages', out.getvalue())


if __name__ == '__main__':
    unittest.main()


class KL10HybridAndUpsert(unittest.TestCase):
    def test_upsert_doc_exclude_keys_and_hybrid_rrf(self):
        class _FakeEmbedder:
            model = 'fake-vec'
            def available(self): return True
            def embed_one(self, text):
                t = (text or '').lower()
                # Orthogonal toy vectors: axis 0 = shipping/customs, axis 1 = payroll/leave
                v0 = 1.0 if any(w in t for w in ('customs', 'tariff', 'freight', 'port')) else 0.05
                v1 = 1.0 if any(w in t for w in ('leave', 'payroll', 'vacation', 'salary')) else 0.05
                import numpy as np
                return np.array([v0, v1], dtype=np.float32)
            embed = embed_one
            def embed_batch(self, texts): return [self.embed_one(x) for x in texts]

        d = tempfile.mkdtemp()
        try:
            c = store.connect(os.path.join(d, 'hybrid.db'))
            emb = _FakeEmbedder()
            r1 = store.upsert_doc(c, 'notes:doc:1', 'Shipping Memo', 'Port freight clearance guide.', ['Detail about bill of lading.'], embedder=emb)
            self.assertEqual(r1['status'], 'inserted')
            self.assertEqual(r1['embedded'], 2)
            # Re-upsert updates in place without duplicating active chunks
            r2 = store.upsert_doc(c, 'notes:doc:1', 'Shipping Memo', 'Port freight clearance updated.', ['Detail about bill of lading v2.'], embedder=emb)
            self.assertEqual(r2['status'], 'updated')
            self.assertEqual(store.status(c)['chunks'], 2)
            # Semantic hit with zero lexical overlap (query='tariff' matches 'port freight' via vector)
            hits = store.search(c, 'tariff', k=3, min_rel=0.05, min_cos=0.5, embedder=emb, layers={'summary'})
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]['doc_key'], 'notes:doc:1')
            # exclude_keys blocks self-leakage
            hits_ex = store.search(c, 'tariff', k=3, min_rel=0.05, min_cos=0.5, embedder=emb, exclude_keys={'notes:doc:1'}, layers={'summary'})
            self.assertEqual(len(hits_ex), 0)
            # Graceful FTS5-only degradation when embedder is None
            hits_fts = store.search(c, 'freight clearance', k=3, min_rel=0.05, embedder=None, layers={'summary'})
            self.assertEqual(len(hits_fts), 1)
            c.close()
        finally:
            shutil.rmtree(d)
