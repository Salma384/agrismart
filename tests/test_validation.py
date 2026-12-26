from src.app.validation import TAILLE_MAX, valider_image


def test_png_accepte():
    assert valider_image(b"\x89PNG\r\n\x1a\n" + b"0") is None


def test_format_refuse():
    assert "Format" in valider_image(b"GIF89a")


def test_image_trop_lourde():
    assert "lourde" in valider_image(b"\xff\xd8\xff" + b"0" * TAILLE_MAX)
