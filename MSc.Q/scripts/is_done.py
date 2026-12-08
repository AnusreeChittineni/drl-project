"""Exit 0 if a results JSON records a finished run, 1 otherwise.

Used by run_chunk.sbatch to skip runs that are already complete, which is what makes a requeued
chunk, or a plain resubmission of the same array, idempotent rather than wasteful.

"Finished" means the run wrote a terminal stop_reason, not merely that the file exists: main.py
writes its results JSON at every evaluation, so an existence check would skip runs that stopped
a tenth of the way through.
"""

import json
import sys

TERMINAL = {'oracle_budget', 'timestep_cap', 'offline_done'}


def main() -> int:
    if len(sys.argv) < 2:
        return 1
    try:
        with open(sys.argv[1]) as f:
            d = json.load(f)
    except Exception:
        return 1
    return 0 if d.get('stop_reason') in TERMINAL else 1


if __name__ == '__main__':
    sys.exit(main())
