"""dpbot — dangerous-possession trading bot for Kalshi soccer markets.

Strategy (project plan §0): detect a dangerous attacking possession from
live video, verify via the already-priced gate that the thin human-driven
market has not yet reacted, buy the attacking team at the stale price, and
immediately rest a take-profit limit at entry + TARGET_JUMP so the goal
spike fills the exit at exchange speed, latency-free.
"""

__version__ = "0.1.0"
