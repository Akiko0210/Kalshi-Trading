from dpbot.fees import FeeModel, taker_fee_cents


def test_taker_fee_matches_kalshi_formula():
    # 0.07 * 1 * 0.50 * 0.50 = $0.0175 -> 2¢: the plan's ~$0.02/contract
    assert taker_fee_cents(50, 1) == 2
    # cheap contracts round up to 1¢
    assert taker_fee_cents(6, 1) == 1
    # scales with count before rounding: 0.07*12*0.42*0.58 = $0.2046 -> 21¢
    assert taker_fee_cents(42, 12) == 21
    assert taker_fee_cents(50, 0) == 0


def test_maker_leg_defaults_free():
    fees = FeeModel()
    assert fees.maker(48, 10) == 0
    conservative = FeeModel(maker_fee_cents_per_contract=2)
    assert conservative.maker(48, 10) == 20
    assert conservative.round_trip_worst_case(42, 48, 1) == 4
