"""Run the existing paired evaluator with a selected experimental agent runtime."""
import argparse
import sys
from pathlib import Path
import hashlib
from .runtime_v4 import build_agent


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--policy', choices=['v3','input','gate','repair','full'], default='input')
    parser.add_argument('--claim-threshold', type=float, default=.5)
    args, rest = parser.parse_known_args()
    if '--replay-c1' in rest:
        parser.error('Use the original evaluator for historical replay.')
    if args.policy == 'v3' and args.claim_threshold != .5:
        parser.error('V3 reference threshold is fixed at 0.5.')
    from evaluate import evaluate_agent as evaluator
    # Change only the factory, not judge, dataset or evaluator implementation.
    evaluator.build_agent = lambda: build_agent(args.policy, args.claim_threshold)
    original = evaluator.run_live
    def run_live(dataset, limit):
        result = original(dataset, limit)
        result['agent_policy'] = args.policy
        result['claim_threshold'] = args.claim_threshold
        result['evaluator_sha256'] = hashlib.sha256(Path(evaluator.__file__).read_bytes()).hexdigest()
        return result
    evaluator.run_live = run_live
    sys.argv = [sys.argv[0], *rest]
    evaluator.main()

if __name__ == '__main__':
    main()
