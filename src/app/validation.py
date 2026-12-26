"""F1 : validation de la photo (JPG ou PNG, 10 Mo au plus)."""

TAILLE_MAX = 10 * 1024 * 1024


def valider_image(contenu: bytes) -> str | None:
    """Retourne un message d'erreur, ou None si l'image est acceptée."""
    if len(contenu) > TAILLE_MAX:
        return "Image trop lourde : 10 Mo au maximum."
    if not contenu.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        return "Format refusé : envoyez une photo JPG ou PNG."
    return None
