import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('rag_ab', Path(__file__).resolve().parents[1] /
                                             'IBMTechSupport/scripts/evaluate/rag_ab.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

class Ranker:
    def predict(self, pairs):
        return [1 if 'solution' in text else 0 for _, text in pairs]

class SelectionTests(unittest.TestCase):
    def test_offsets_neighbors_and_no_overlap(self):
        text = 'Product X version 1 only.\n\nThe solution is restart.\n\nDo not use on version 2.'
        docs = [{'chunk_id':'one', 'text':text}]
        selected = module.select('solution', docs, Ranker())
        self.assertTrue(selected)
        for x in selected:
            self.assertEqual(x['text'], text[x['start']:x['end']])
        for i,x in enumerate(selected):
            for y in selected[i+1:]:
                self.assertFalse(x['start']<y['end'] and y['start']<x['end'])
        self.assertIn('Product X version 1 only.',selected[0]['text'])

    def test_fixed_budget_and_empty_input(self):
        docs = [{'chunk_id':str(i),'text':'solution '+('x'*2900)} for i in range(10)]
        selected = module.select('q', docs, Ranker())
        self.assertLessEqual(len(selected),5)
        self.assertLessEqual(sum(len(d['text']) for d in selected),12000)
        self.assertEqual(module.select('q',[],Ranker()),[])

if __name__=='__main__':
    unittest.main()
