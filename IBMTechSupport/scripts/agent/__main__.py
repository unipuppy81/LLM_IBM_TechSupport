import argparse
import json
import sys
from contextlib import redirect_stdout

from .runtime import build_agent


def main():
    parser = argparse.ArgumentParser(description="Run the C1 support agent.")
    parser.add_argument("question")
    parser.add_argument("--baseline", action="store_true", help="Run the static C1 policy.")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("question must contain text")
    try:
        # The inherited loaders write diagnostics. Keep stdout machine-readable.
        with redirect_stdout(sys.stderr):
            result = build_agent().answer(args.question, agent=not args.baseline)
        print(json.dumps(result.as_dict(), ensure_ascii=True, indent=2, allow_nan=False))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
