"""python -m churn.promote <version> [--force]"""
import sys

from churn.db import migrate, pool
from churn.registry import promote

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or not args[0].isdigit():
        raise SystemExit(__doc__)
    migrate()
    promote(int(args[0]), force="--force" in args)
    print(f"version {args[0]} is now in production (restart the API to load it)")
    pool().close()