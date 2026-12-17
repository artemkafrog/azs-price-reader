from azs_prices.metrics import parse_prices, compare, aggregate


def test_compare_multiset():
    assert compare(["47.2", "47.7"], parse_prices("47.20; 47.70")) == (2, 0, 0)
    assert compare(["47.2", "47.2"], parse_prices("47.2;50")) == (1, 1, 1)


def test_aggregate():
    rows = [dict(tp=2, fp=0, fn=0, n_pred=2, n_gold=2), dict(tp=1, fp=1, fn=1, n_pred=2, n_gold=2)]
    a = aggregate(rows)
    assert a["image_exact"] == 0.5 and a["count_correct"] == 1.0
    assert abs(a["price_precision"] - 0.75) < 1e-9
