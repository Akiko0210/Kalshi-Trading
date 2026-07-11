"""TOML config loading — every tunable in one place (configs/default.toml)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from dpbot.engine import StrategyConfig
from dpbot.fees import FeeModel
from dpbot.gate import GateConfig
from dpbot.risk import RiskConfig


@dataclass(frozen=True)
class MarketConfig:
    base_url: str = "https://demo-api.kalshi.co"
    ws_url: str = "wss://demo-api.kalshi.co/trade-api/ws/v2"
    tickers: list[str] = field(default_factory=list)
    ticker_by_team: dict[str, str] = field(default_factory=dict)
    key_id: str = ""                # or env KALSHI_KEY_ID
    private_key_path: str = ""      # or env KALSHI_PRIVATE_KEY_PATH


@dataclass(frozen=True)
class AppConfig:
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    fees: FeeModel = field(default_factory=FeeModel)
    market: MarketConfig = field(default_factory=MarketConfig)


def _build(cls: type, data: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        return AppConfig()
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    market = _build(MarketConfig, raw.get("market", {}))
    if not market.key_id and os.environ.get("KALSHI_KEY_ID"):
        market = MarketConfig(**{**market.__dict__, "key_id": os.environ["KALSHI_KEY_ID"]})
    if not market.private_key_path and os.environ.get("KALSHI_PRIVATE_KEY_PATH"):
        market = MarketConfig(**{**market.__dict__,
                                 "private_key_path": os.environ["KALSHI_PRIVATE_KEY_PATH"]})
    return AppConfig(
        strategy=_build(StrategyConfig, raw.get("strategy", {})),
        gate=_build(GateConfig, raw.get("gate", {})),
        risk=_build(RiskConfig, raw.get("risk", {})),
        fees=_build(FeeModel, raw.get("fees", {})),
        market=market,
    )
