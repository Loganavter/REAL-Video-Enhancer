"""Retired live-helper descriptor coverage.

The helper's message wait was once probed with a real free-threaded Python 3.15 helper process and open
descriptors past `select`'s FD_SETSIZE limit. No such helper interpreter is provisioned in this cycle, so that
permanently-skipped live-path expectation was removed; the remaining helper wire/startup/fallback coverage lives in
`test_rgb_helper.py`. This module stays registered in `TYPE_MARKERS` so the tier tables still describe the tree.
"""
