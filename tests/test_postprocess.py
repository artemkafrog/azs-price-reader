from azs_prices.postprocess import canon, valid_price, clean_price, norm_price


def test_canon():
    assert canon("47,20") == "47.20"
    assert canon("4.7.2") == "47.2"
    assert canon(None) == ""


def test_valid_price():
    assert valid_price("47.20") and valid_price("2.349")
    assert not valid_price("") and not valid_price("0") and not valid_price("..")


def test_fuel_grade_prefix_removed_only_for_price_format():
    assert clean_price("9547.20") == ("47.20", True)
    assert clean_price("47.20") == ("47.20", True)
    assert clean_price("9547") == ("9547", True)        # остаток не формата NN.NN -> не трогаем


def test_norm_price():
    assert norm_price("47.2") == norm_price("47.20") == "47.2"
    assert norm_price("abc") == ""
