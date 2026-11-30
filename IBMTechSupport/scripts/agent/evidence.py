"""Experimental agent-only evidence checks; exact matches are not truth guarantees."""
import re
from math import isfinite

CVE = re.compile(r'\bCVE-\d{4}-\d{4,}\b', re.I)
CLAIM_THRESHOLD = 0.5
LIST_MARK = re.compile(r'^\s*(?:\d+[.)]|[-*])\s+')
# Only purely structural phrases are excluded; substantive headings are checked.
STRUCTURE = re.compile(r'^(?:to achieve this,?\s+)?(?:follow these steps|steps|instructions)\s*:?$', re.I)


def cves(text):
    return {m.upper() for m in CVE.findall(text)}


def evidence_ids(question, answer, documents):
    required = cves(question) | cves(answer)
    present = set().union(*(cves(d['text']) for d in documents))
    return sorted(required - present)


def split_claims(answer):
    """Keep double-quoted messages and inline code intact across boundaries."""
    claims, buf = [], []
    quote = None
    for i, char in enumerate(answer):
        if char in ('"', '“', '”', '`'):
            if quote is None and char != '”':
                quote = {'“': '”'}.get(char, char)
            elif char == quote:
                quote = None
        buf.append(char)
        boundary = char == '\n' or (char in '.!?' and re.match(r'\s+(?=[A-Z])', answer[i + 1:]))
        # Do not split a numbered list marker into a separate unit.
        if quote is None and boundary and not re.fullmatch(r'\s*\d+[.)]', ''.join(buf)):
            claims.append(''.join(buf))
            buf.clear()
    if buf:
        claims.append(''.join(buf))
    return [s for raw in claims if (s := LIST_MARK.sub('', raw).strip())
            and re.search(r'[A-Za-z0-9]', s)]


def normalized(text):
    # Preserve case, operators, digits and internal punctuation (paths/commands).
    return ' '.join(text.split()).rstrip('.?!:').strip()


def question_anchor(question, text):
    """Require a substantive question line in the same chunk for literal bypass."""
    source = ' '.join(text.split()).casefold()
    return any(len(re.findall(r'\w+', line)) >= 5 and
               normalized(line).casefold() in source
               for line in question.splitlines() if line.strip().endswith('?'))


def task_heading(claim, question):
    # A heading merely restating the user's task is not a factual claim.
    if not claim.endswith(':') or not claim.startswith('To '):
        return False
    task = normalized(claim[3:]).casefold()
    return any(re.sub(r'^how (?:do i|can i|to)\s+', '', normalized(line).casefold()) == task
               for line in question.splitlines() if line.strip().endswith('?'))


def exact_evidence(claim, question, doc, context=None):
    """Only whole source units count, not substrings of negated instructions."""
    text = doc['text']
    if not question_anchor(question, text):
        return False
    # A literal in a QUESTION or SYMPTOM section is not an answer.
    sections = re.split(r'^\s*(?:ANSWER|RESOLUTION|RESOLVING THE PROBLEM|LOCAL FIX|CONTENT)\s*:?\s*$', text, flags=re.I | re.M)
    if len(sections) < 2:
        return False
    body = re.split(r'^\s*(?:QUESTION|SYMPTOM|CAUSE|ERROR DESCRIPTION|PROBLEM SUMMARY|COMMENTS)\s*:?\s*$', sections[1], maxsplit=1, flags=re.I | re.M)[0]
    units = {normalized(unit) for unit in split_claims(body)}
    target = normalized(claim)
    if not target or target not in units:
        return False
    # A generic anaphoric step needs its previous substantive step in the same chunk.
    if context and context_dependent(claim) and normalized(context) not in units:
        return False
    return True


def context_dependent(claim):
    return bool(re.match(r'^(?:this|that|these|those|it|they)\b', claim, re.I)
                or (len(claim.split()) <= 8 and re.search(r'\b(?:the|this|that|it)\b', claim, re.I)))


def audit_claims(question, answer, documents, score):
    missing = evidence_ids(question, answer, documents)
    if missing:
        return {'passed': False, 'reason': 'cve_mismatch', 'missing_cves': missing, 'claims': []}
    claims = []
    previous = None
    for claim in split_claims(answer):
        if STRUCTURE.fullmatch(claim) or task_heading(claim, question):
            continue
        context = previous if context_dependent(claim) else None
        hypothesis = f'{context}\n{claim}' if context else claim
        best = None
        literal = next((doc for doc in documents if exact_evidence(claim, question, doc, context)), None)
        if literal is not None:
            best = {'entailment': None, 'chunk_id': literal['chunk_id'], 'method': 'exact'}
        else:
            for doc in documents:
                value = score(doc['text'], hypothesis)
                if value is not None and isfinite(value) and 0 <= value <= 1:
                    if best is None or value > best['entailment']:
                        best = {'entailment': value, 'chunk_id': doc['chunk_id'], 'method': 'nli'}
        passed = best is not None and (best['method'] == 'exact' or best['entailment'] >= CLAIM_THRESHOLD)
        claims.append({'claim': claim, 'hypothesis': hypothesis, 'best': best, 'passed': passed})
        previous = claim
    passed = bool(claims) and all(c['passed'] for c in claims)
    return {'passed': passed, 'reason': 'accepted' if passed else 'unsupported_claim',
            'missing_cves': [], 'claims': claims, 'threshold': CLAIM_THRESHOLD, 'policy': 'v3'}
