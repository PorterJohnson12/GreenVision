"""Tests for the display/label helpers (the tricky class-name formatting)."""

from greenvision.labels import invert_class_to_idx, is_background, is_healthy, pretty_name


def test_pretty_name_basic():
    assert pretty_name("Tomato___Late_blight") == "Tomato — Late blight"


def test_pretty_name_comma_preserved():
    out = pretty_name("Pepper,_bell___Bacterial_spot")
    assert "Pepper, bell" in out and "Bacterial spot" in out and "_" not in out


def test_pretty_name_parens_preserved():
    out = pretty_name("Grape___Esca_(Black_Measles)")
    assert "Grape" in out and "Esca (Black Measles)" in out and "_" not in out


def test_pretty_name_embedded_space():
    out = pretty_name("Corn___Cercospora_leaf_spot Gray_leaf_spot")
    assert out.startswith("Corn") and "Cercospora leaf spot Gray leaf spot" in out


def test_pretty_name_background():
    assert pretty_name("Background_without_leaves") == "No leaf detected"


def test_is_healthy():
    assert is_healthy("Apple___healthy")
    assert not is_healthy("Apple___Apple_scab")
    assert not is_healthy("Background_without_leaves")


def test_is_background():
    assert is_background("Background_without_leaves")
    assert not is_background("Tomato___healthy")


def test_invert_class_to_idx():
    assert invert_class_to_idx({"b": 1, "a": 0, "c": 2}) == ["a", "b", "c"]
