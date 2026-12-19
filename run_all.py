#!/usr/bin/env python3
"""
Backward-compatible CLI wrapper forwarding directly to main.py.

Run either:
  python3 main.py [options]
  python3 run_all.py [options]
"""

from main import main

if __name__ == "__main__":
    main()
