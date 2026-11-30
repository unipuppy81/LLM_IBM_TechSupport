"""Conservative, agent-only evidence checks (experimental thresholds)."""
import re
from math import isfinite

CVE = re.compile(r'\bCVE-\d{4}-\d{4,}\b', re.I)
CLAIM_THRESHOLD = 0.5


def cves(text):
    return {m.upper() for m in CVE.findall(text)}


def evidence_ids(question, answer, documents):
    required = cves(question) | cves(answer)
    present = set().union(*(cves(d['text']) for d in documents))
    return sorted(required - present)


def split_claims(answer):
    # Conservative sentence/line units, not a semantic atomic-claim parser.
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])|\n+', answer)
            if s.strip() and re.search(r'[A-Za-z]', s)]


def audit_claims(question, answer, documents, score):
    missing = evidence_ids(question, answer, documents)
    if missing:
        return {'passed': False, 'reason': 'cve_mismatch', 'missing_cves': missing, 'claims': []}
    claims = []
    for claim in split_claims(answer):
        best = None
        for doc in documents:
            value = score(doc['text'], claim)
            if value is not None and isfinite(value) and 0 <= value <= 1:
                if best is None or value > best['entailment']:
                    best = {'entailment': value, 'chunk_id': doc['chunk_id']}
        claims.append({'claim': claim, 'best': best,
                       'passed': best is not None and best['entailment'] >= CLAIM_THRESHOLD})
    passed = bool(claims) and all(c['passed'] for c in claims)
    return {'passed': passed, 'reason': 'accepted' if passed else 'unsupported_claim',
            'missing_cves': [], 'claims': claims, 'threshold': CLAIM_THRESHOLD}
