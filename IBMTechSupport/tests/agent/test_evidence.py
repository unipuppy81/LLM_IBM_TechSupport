import unittest
from unittest.mock import Mock
from agent.evidence import audit_claims
from agent.harness import SupportAgent, Verification, ABSTAIN


def doc(text):
    return {'chunk_id': 'a', 'filename': 'a.txt', 'text': text}


class EvidenceTests(unittest.TestCase):
    def test_missing_question_cve(self):
        score = Mock(return_value=1.0)
        result = audit_claims('CVE-2020-1234?', 'Upgrade.', [doc('CVE-2020-9999')], score)
        self.assertEqual(result['reason'], 'cve_mismatch')
        score.assert_not_called()

    def test_missing_answer_cve(self):
        self.assertFalse(audit_claims('Fix?', 'CVE-2020-1234.', [doc('Other issue')], Mock())['passed'])

    def test_all_claims_required(self):
        result = audit_claims('Fix?', 'Upgrade. Restart.', [doc('Upgrade.')],
                              lambda text, claim: .9 if claim == 'Upgrade.' else .1)
        self.assertFalse(result['passed'])
        self.assertEqual(len(result['claims']), 2)

    def test_supported_claims(self):
        self.assertTrue(audit_claims('CVE-2020-1234?', 'Upgrade.', [doc('CVE-2020-1234 Upgrade.')], lambda *_: .9)['passed'])

    def test_baseline_unchanged_and_retry_veto(self):
        d = doc('Unrelated text')
        a = SupportAgent(search=Mock(return_value=[d]), rewrite=lambda q: q,
                         generate=lambda *_: 'Upgrade.', verify=lambda *_: Verification(.9,.9,.05,.05),
                         audit=lambda q, ans, docs: audit_claims(q, ans, docs, lambda *_: .1))
        baseline, agent = a.compare('CVE-2020-1234?')
        self.assertEqual(baseline.answer, 'Upgrade.')
        self.assertEqual(agent.answer, ABSTAIN)
        self.assertEqual(agent.reason, 'cve_mismatch')
        self.assertEqual(agent.as_dict()['attempts'][0]['input_documents'], [{**d, "start": 0, "end": len(d["text"])}])
        self.assertEqual(agent.as_dict()['attempts'][0]['candidate'], 'Upgrade.')
        self.assertEqual(agent.retry_skipped, 'identical_context')

if __name__ == '__main__':
    unittest.main()
