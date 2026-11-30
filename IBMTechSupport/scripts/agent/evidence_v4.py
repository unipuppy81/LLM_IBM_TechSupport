"""Experimental V4 input construction; V3 evidence.py remains unchanged."""
import re
from math import isfinite
from . import evidence as v3


def units(answer):
    # Preserve fenced code as a single unit, including multiline commands.
    parts = re.split(r'(```[\s\S]*?```|```[\s\S]*$)', answer)
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            if part.strip():
                out.append(part.strip())
        else:
            out.extend(v3.split_claims(part))
    return out


def audit_claims(question, answer, documents, score, threshold=.5, local_recheck=False):
    missing = sorted((v3.cves(question) | v3.cves(answer)) -
                     set().union(*(v3.cves(d['text']) for d in documents)))
    if missing:
        return {'passed': False, 'reason': 'cve_mismatch', 'missing_cves': missing, 'claims': []}
    claims = []
    previous = None
    for claim in units(answer):
        if v3.STRUCTURE.fullmatch(claim) or v3.task_heading(claim, question):
            continue
        dependent = previous and (v3.context_dependent(claim) or claim.startswith('```') or
                                   re.search(r'\b(?:the file|the server|the command|it|these settings)\b', claim, re.I))
        hypothesis = f'{previous}\n{claim}' if dependent else claim
        best = None
        trials = []
        # Keep V3 literal criteria for comparison; application gate is separate.
        literal = next((d for d in documents if v3.exact_evidence(claim, question, d, previous if dependent else None)), None)
        if literal is not None:
            best = {'method': 'exact', 'chunk_id': literal['chunk_id'], 'entailment': None}
        else:
            for d in documents:
                result = score(d['text'], hypothesis)
                trials.append({'chunk_id': d['chunk_id'], 'result': result})
                value = result.get('entailment') if result else None
                if value is not None and isfinite(value) and 0 <= value <= 1:
                    if best is None or value > best['entailment']:
                        best = {'method': 'nli', 'chunk_id': d['chunk_id'], 'entailment': value,
                                'window': result.get('best_window')}
        passed = bool(best and (best['method'] == 'exact' or best['entailment'] >= threshold))
        if local_recheck and not passed:
            # A second input representation, not a lower threshold or a new source.
            # Rank paragraphs by overlap with the full contextual hypothesis; keep
            # adjacent paragraphs and require at least two substantive overlaps.
            terms = set(re.findall(r'[A-Za-z0-9_.-]{4,}', hypothesis.lower())) - {
                'this','that','these','those','with','from','have','will','should','using','the','file','information'}
            candidates = []
            for d in documents:
                paragraphs = [x for x in re.split(r'\n\s*\n', d['text']) if x.strip()]
                for i, part in enumerate(paragraphs):
                    overlap = len(terms & set(re.findall(r'[A-Za-z0-9_.-]{4,}', part.lower())))
                    if overlap >= 2 and len(paragraphs) > 3:
                        excerpt = '\n\n'.join(paragraphs[max(0,i-1):i+2])
                        if excerpt.strip() != d['text'].strip():
                            candidates.append((overlap, d, excerpt))
            candidates.sort(key=lambda x: -x[0])
            for _, d, excerpt in candidates[:2]:
                result = score(excerpt, hypothesis)
                trials.append({'chunk_id': d['chunk_id'], 'method': 'local_recheck', 'result': result})
                value = result.get('entailment') if result else None
                if value is not None and isfinite(value) and 0 <= value <= 1 and (best is None or value > best['entailment']):
                    best = {'method': 'nli_local', 'chunk_id': d['chunk_id'], 'entailment': value,
                            'window': result.get('best_window')}
            passed = bool(best and best['entailment'] >= threshold)
        claims.append({'claim': claim, 'hypothesis': hypothesis, 'best': best, 'passed': passed, 'trials': trials})
        previous = claim
    passed = bool(claims) and all(c['passed'] for c in claims)
    return {'passed': passed, 'reason': 'accepted' if passed else 'unsupported_claim',
            'missing_cves': [], 'claims': claims, 'threshold': threshold, 'policy': 'v4_input'}
