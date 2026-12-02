import unittest
from unittest.mock import Mock
from agent.evidence import audit_claims, split_claims


def doc(text):
    return {'chunk_id': 'a', 'filename': 'a.txt', 'text': text}


class EvidenceV3Tests(unittest.TestCase):
    def test_quoted_error_is_not_split(self):
        text = 'The error "An unexpected error occurred. Contact your system administrator. ICWPA1001E" appears. Retry.'
        self.assertEqual(len(split_claims(text)), 2)
        self.assertIn('Contact your system administrator.', split_claims(text)[0])

    def test_exact_steps_with_question_anchor(self):
        q = 'How do I configure Atlas Extensions logging?'
        source = q + '\nANSWER\n1. Edit log4.properties file\n2. Save the file'
        score = Mock(return_value=0.01)
        result = audit_claims(q, '1. Edit log4.properties file.\n2. Save the file.', [doc(source)], score)
        self.assertTrue(result['passed'])
        self.assertEqual([c['best']['method'] for c in result['claims']], ['exact', 'exact'])
        score.assert_not_called()

    def test_unrelated_literal_does_not_bypass_nli(self):
        result = audit_claims('How do I configure Atlas Extensions logging?', 'Restart the server.',
                              [doc('How do I install Db2?\nRestart the server.')], lambda *_: .01)
        self.assertFalse(result['passed'])

    def test_negated_statement_is_not_exact(self):
        q = 'How do I configure Atlas Extensions logging?'
        result = audit_claims(q, 'Restart the server.', [doc(q + '\nANSWER\nDo not restart the server.')], lambda *_: .01)
        self.assertFalse(result['passed'])

    def test_context_dependent_hypothesis(self):
        score = Mock(return_value=.9)
        result = audit_claims('How?', 'Edit log4.properties. Save the file.', [doc('Some evidence')], score)
        self.assertTrue(result['passed'])
        self.assertEqual(score.call_args_list[-1].args[1], 'Edit log4.properties.\nSave the file.')

    def test_structural_heading_not_a_claim(self):
        self.assertEqual(audit_claims('How?', 'Follow these steps:\nRestart.', [doc('Evidence')], lambda *_: .9)['claims'][0]['claim'], 'Restart.')
        self.assertFalse(audit_claims('How?', 'Follow these steps:', [doc('Evidence')], lambda *_: .9)['passed'])

    def test_question_restatement_heading(self):
        q = 'How do I configure logging?'
        r = audit_claims(q, 'To configure logging:\nRestart.', [doc('Evidence')], lambda *_: .9)
        self.assertEqual([c['claim'] for c in r['claims']], ['Restart.'])

    def test_symptom_literal_is_not_answer(self):
        q = 'How do I configure Atlas Extensions logging?'
        r = audit_claims(q, 'Restart the server.', [doc(q + '\nSYMPTOM\nRestart the server.\nANSWER\nEdit the file.')], lambda *_: .01)
        self.assertFalse(r['passed'])

    def test_missing_cve_still_vetoes(self):
        score = Mock(return_value=1.)
        self.assertEqual(audit_claims('CVE-2020-1234?', 'Upgrade.', [doc('CVE-2020-9999')], score)['reason'], 'cve_mismatch')
        score.assert_not_called()

    def test_unsupported_claim_still_vetoes(self):
        self.assertFalse(audit_claims('How?', 'Upgrade. Restart.', [doc('Evidence')], lambda _, c: .9 if c == 'Upgrade.' else .1)['passed'])


if __name__ == '__main__':
    unittest.main()
