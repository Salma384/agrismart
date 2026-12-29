"""Nettoyage prudent du texte extrait des documents PDF agricoles (Membre B).

Ce module préserve intégralement les accents, nombres, unités, noms scientifiques,
négations, avertissements, titres, listes et paragraphes. Il ne résume ni ne traduit
jamais le contenu.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_ESPACES_SPECIAUX = ("\u00a0", "\u2009", "\u202f", "\u2007")
_CARACTERES_INVISIBLES = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad")

# Mot coupé en fin de ligne : préfixe d'au moins 2 lettres + tiret + saut de ligne + suite en minuscule.
_MOT_COUPE_RE = re.compile(r"([A-Za-zÀ-ÖØ-öø-ÿ]{2,})-\n([a-zà-öø-ÿ]{2,})")
_ESPACES_MULTIPLES_RE = re.compile(r"[ \t]{2,}")
_SAUTS_EXCESSIFS_RE = re.compile(r"\n{3,}")
_CHIFFRES_RE = re.compile(r"\d+")
# Artefacts de police mal encodée (ex. en-tête décoratif DOC036 : &/,d,E/YhdKDd + chiffres coptes ϭ..ϲ)
_ARTEFACT_BANIERE_RE = re.compile(r"^(?:&/,|,E/Yh|dKDd|d|[\u03e2-\u03ef]+)$")


def normaliser_unicode(texte: str) -> str:
    """Normalise en NFC et remplace les espaces spéciaux / caractères invisibles."""
    if not texte:
        return ""
    res = unicodedata.normalize("NFC", texte)
    for ch in _ESPACES_SPECIAUX:
        res = res.replace(ch, " ")
    for ch in _CARACTERES_INVISIBLES:
        res = res.replace(ch, "")
    return res


def supprimer_caracteres_controle(texte: str) -> str:
    """Supprime les caractères de contrôle inutiles tout en conservant \\n et \\t."""
    if not texte:
        return ""
    texte = texte.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        ch for ch in texte if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )


def recoller_mots_coupes(texte: str) -> str:
    """Recolle prudemment les mots coupés par un tiret en fin de ligne."""
    return _MOT_COUPE_RE.sub(r"\1\2", texte)


def _signature_ligne_bord(ligne: str) -> str:
    """Normalise une ligne courte d'en-tête ou de pied de page pour la détection."""
    return _CHIFFRES_RE.sub("#", " ".join(ligne.strip().split()))


def detecter_lignes_repetitives(
    pages: list[str],
    seuil_ratio: float = 0.4,
    min_pages: int = 3,
) -> set[str]:
    """Détecte les en-têtes et pieds de page réellement répétitifs sur un document."""
    if len(pages) < min_pages:
        return set()

    compteur: Counter[str] = Counter()
    for page in pages:
        lignes = [l.strip() for l in page.splitlines() if l.strip()]
        if not lignes:
            continue
        candidates = set()
        for l in lignes[:2] + lignes[-2:]:
            if len(l) <= 100:
                candidates.add(_signature_ligne_bord(l))
        for sig in candidates:
            compteur[sig] += 1

    seuil = max(min_pages, int(len(pages) * seuil_ratio))
    return {sig for sig, nb in compteur.items() if nb >= seuil and sig}


def nettoyer_page(
    texte_brut: str,
    lignes_repetitives: set[str] | None = None,
) -> str:
    """Nettoie le texte brut d'une page sans altérer son sens scientifique."""
    if not texte_brut:
        return ""

    texte = normaliser_unicode(texte_brut)
    texte = supprimer_caracteres_controle(texte)

    lignes_filtrees: list[str] = []
    repetitives = lignes_repetitives or set()
    for ligne in texte.split("\n"):
        ligne_propre = _ESPACES_MULTIPLES_RE.sub(" ", ligne.replace("\t", " ")).strip()
        if ligne_propre and _ARTEFACT_BANIERE_RE.match(ligne_propre):
            continue
        if repetitives and ligne_propre and _signature_ligne_bord(ligne_propre) in repetitives:
            continue
        lignes_filtrees.append(ligne_propre)

    texte = "\n".join(lignes_filtrees)
    texte = recoller_mots_coupes(texte)
    texte = _SAUTS_EXCESSIFS_RE.sub("\n\n", texte)
    return texte.strip()


def nettoyer_document(pages_brutes: list[str]) -> list[str]:
    """Nettoie toutes les pages d'un document en supprimant les en-têtes/pieds répétitifs."""
    repetitives = detecter_lignes_repetitives(pages_brutes)
    return [nettoyer_page(page, repetitives) for page in pages_brutes]
