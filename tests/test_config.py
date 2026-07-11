import pytest

from dpbot.config import load_config


def test_defaults_without_file():
    cfg = load_config(None)
    assert cfg.strategy.target_jump_cents == 6
    assert cfg.gate.window_s == 10.0
    assert cfg.market.base_url.startswith("https://demo-api")


def test_load_toml(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("""
[strategy]
target_jump_cents = 4

[gate]
video_lag_s = 5.0
margin_s = 1.0

[risk]
max_contracts_per_trade = 5

[market]
tickers = ["K-CRO"]

[market.ticker_by_team]
CRO = "K-CRO"
""")
    cfg = load_config(path)
    assert cfg.strategy.target_jump_cents == 4
    assert cfg.gate.window_s == 6.0
    assert cfg.risk.max_contracts_per_trade == 5
    assert cfg.market.ticker_by_team == {"CRO": "K-CRO"}


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[strategy]\ntarget_jump = 4\n")   # typo'd knob
    with pytest.raises(ValueError, match="target_jump"):
        load_config(path)


def test_default_config_file_parses():
    from pathlib import Path

    cfg = load_config(Path(__file__).parent.parent / "configs" / "default.toml")
    assert cfg.strategy.target_jump_cents == 6
    assert cfg.risk.max_daily_loss_cents == 5000
