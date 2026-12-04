"""Compatibility entry; the builder now lives in tplmachine.coarse_build."""
from tplmachine.coarse_build import *  # noqa: F401,F403
from tplmachine.coarse_build import main

if __name__ == '__main__':
    raise SystemExit(main())
