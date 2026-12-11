"""Compatibility entry; the builder now lives in furyno5.coarse_build."""
from furyno5.coarse_build import *  # noqa: F401,F403
from furyno5.coarse_build import main

if __name__ == '__main__':
    raise SystemExit(main())
