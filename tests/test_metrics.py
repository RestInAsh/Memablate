from memablate.metrics import exact_match, normalize, token_f1


def test_normalize_strips_articles_and_punctuation():
    assert normalize("The  Kyoto!") == "kyoto"
    assert normalize("a dog, an apple") == "dog apple"


def test_exact_match_basic():
    assert exact_match("Kyoto", " kyoto ") == 1.0
    assert exact_match("Osaka", "Kyoto") == 0.0


def test_f1_partial_credit():
    assert token_f1("14 July 1996", "14 July 1996") == 1.0
    assert token_f1("July 1996", "14 July 1996") < 1.0
    assert token_f1("unknown", "Chengdu") == 0.0


def test_empty_answers():
    assert exact_match("", "") == 1.0
    assert exact_match("unknown", "") == 0.0
