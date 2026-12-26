"""Première version de l'agent (sans LLM)."""

from src.agent import tools


def repondre(question: str, image: str | None, memoire: dict) -> str:
    """F9 : le diagnostic ne se lance qu'avec une photo. F14 : il est mémorisé."""
    if image:
        memoire["diagnostic"] = tools.diagnostic_image(image)
    lignes = []
    if "diagnostic" in memoire:
        meilleur = memoire["diagnostic"]["top3"][0]
        lignes.append(f"Maladie probable : {meilleur['maladie']} ({meilleur['score']:.0%}).")
    for p in tools.recherche_rag(question)["passages"]:
        lignes.append(f"{p['texte']} (Source : {p['document']}, {p['date']}, page {p['page']})")
    return "\n\n".join(lignes)
