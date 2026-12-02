import unittest
from unittest.mock import Mock
from agent.harness_v4 import SupportAgent, Verification, ABSTAIN
from agent.evidence_v4 import units


def doc(key):
    return {'chunk_id':key,'filename':key+'.txt','text':'Upgrade the product.'}


def audit(q,a,d):
    claims=[{'claim':'Upgrade.','passed':True}]
    if 'Extra.' in a: claims.append({'claim':'Extra.','passed':False})
    passed=all(x['passed'] for x in claims)
    return {'passed':passed,'reason':'accepted' if passed else 'unsupported_claim','claims':claims}

class Tests(unittest.TestCase):
    def setUp(self):
        self.search=Mock(return_value=[doc('a')]); self.repair=Mock(return_value='Upgrade.')
        self.assess=Mock(return_value={'passed':True}); self.expand=Mock(return_value=None)
        self.agent=SupportAgent(search=self.search, rewrite=lambda q:q, generate=lambda *_:'Upgrade. Extra.',
                                verify=lambda *_:Verification(.9,.9,.05,.05), audit=audit,
                                repair=self.repair, assess=self.assess, expand=self.expand, mode='full')
    def test_repair_preserves_baseline(self):
        b,a=self.agent.compare('How to upgrade?')
        self.assertEqual(b.answer,'Upgrade. Extra.'); self.assertEqual(a.answer,'Upgrade.')
        self.repair.assert_called_once(); self.search.assert_called_once()
    def test_core_failure_not_repaired(self):
        self.assess.return_value={'passed':False}
        self.assertEqual(self.agent.answer('How?').answer,ABSTAIN)
        self.repair.assert_not_called(); self.assertEqual(self.search.call_count,2)
    def test_coverage_blocks_repair(self):
        self.assess.side_effect=lambda kind,*_: {'passed':kind=='repairable'}
        self.assertEqual(self.agent.answer('How?').answer,ABSTAIN)
        self.repair.assert_called_once()
    def test_input_only_no_repair(self):
        self.agent.mode='input'
        self.assertEqual(self.agent.answer('How?').answer,ABSTAIN)
        self.repair.assert_not_called(); self.assess.assert_not_called()
    def test_expansion_budget(self):
        self.assess.return_value={'passed':False}; self.expand.return_value=[doc('a'),doc('b')]
        a=self.agent.answer('How?'); self.assertEqual(len(a.attempts),2)
        self.assertEqual(a.attempts[1].strategy,'same_document_expand'); self.search.assert_called_once()
    def test_code_block(self):
        self.assertIn('```sh\nfoo\nbar\n```',units('Run:\n```sh\nfoo\nbar\n```'))

if __name__=='__main__': unittest.main()
