from cart import Cart

PRICES = {"Glasses": 5, "Remote": 12, "Cell-Phone": 20}


def make_cart(min_inside=5, min_outside=12):
    return Cart(PRICES, min_inside_frames=min_inside, min_outside_frames=min_outside)


def test_item_added_after_min_inside_frames():
    cart = make_cart(min_inside=3)

    for _ in range(2):
        assert cart.update(1, "Glasses", now_inside=True) is None

    assert cart.update(1, "Glasses", now_inside=True) == ("added", "Glasses")
    assert cart.items["Glasses"] == 1


def test_no_double_counting_while_inside():
    cart = make_cart(min_inside=2)
    cart.update(1, "Glasses", now_inside=True)
    cart.update(1, "Glasses", now_inside=True)  # -> added

    for _ in range(10):
        assert cart.update(1, "Glasses", now_inside=True) is None

    assert cart.items["Glasses"] == 1


def test_item_removed_after_min_outside_frames():
    cart = make_cart(min_inside=2, min_outside=3)
    cart.update(1, "Glasses", now_inside=True)
    cart.update(1, "Glasses", now_inside=True)  # -> added

    for _ in range(2):
        assert cart.update(1, "Glasses", now_inside=False) is None

    assert cart.update(1, "Glasses", now_inside=False) == ("removed", "Glasses")
    assert cart.items["Glasses"] == 0


def test_flicker_does_not_add_item():
    # inside -> outside -> inside resets the counters
    cart = make_cart(min_inside=3)
    cart.update(1, "Remote", now_inside=True)
    cart.update(1, "Remote", now_inside=True)
    cart.update(1, "Remote", now_inside=False)

    assert cart.update(1, "Remote", now_inside=True) is None
    assert cart.items["Remote"] == 0


def test_outside_before_first_inside_is_ignored():
    cart = make_cart(min_outside=2)
    cart.update(2, "Remote", now_inside=False)
    cart.update(2, "Remote", now_inside=False)
    assert cart.items["Remote"] == 0


def test_total_price():
    cart = make_cart(min_inside=1)
    cart.update(1, "Glasses", now_inside=True)   # 5
    cart.update(2, "Cell-Phone", now_inside=True)  # 20

    assert cart.total() == 25


def test_unknown_label_has_no_price():
    cart = make_cart(min_inside=1)
    cart.update(1, "Something-Else", now_inside=True)

    assert cart.total() == 0


def test_multiple_items_of_same_label():
    cart = make_cart(min_inside=1)
    cart.update(1, "Glasses", now_inside=True)
    cart.update(2, "Glasses", now_inside=True)

    assert cart.items["Glasses"] == 2
    assert cart.total() == 10
