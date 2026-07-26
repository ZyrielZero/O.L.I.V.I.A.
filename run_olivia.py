#!/usr/bin/env python
"""Convenience shim. Equivalent to `python -m olivia` after `pip install -e .`."""

from olivia.__main__ import main

if __name__ == "__main__":
    main()
