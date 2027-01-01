"""Structures de données typées du module RAG et des fiches PDF (F6, F7, F8, F15)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


def _exiger_texte_non_vide(valeur: str, nom_champ: str) -> str:
    """Valide qu'une chaîne est non vide après suppression des espaces."""
    if not isinstance(valeur, str) or not valeur.strip():
        raise ValueError(f"Le champ '{nom_champ}' doit être une chaîne non vide.")
    return valeur.strip()


@dataclass
class DocumentSource:
    """Métadonnées d'un document agricole source référencé dans l'inventaire."""

    id_document: str
    titre: str
    organisme: str
    date_publication: str
    url: str = ""
    licence: str = ""
    chemin_fichier: str = ""
    langue: str = "fr"
    theme: str = ""
    date_consultation: str = ""
    statut_verification: str = ""

    def __post_init__(self) -> None:
        self.id_document = _exiger_texte_non_vide(self.id_document, "id_document")
        self.titre = _exiger_texte_non_vide(self.titre, "titre")
        self.organisme = _exiger_texte_non_vide(self.organisme, "organisme")
        self.date_publication = _exiger_texte_non_vide(
            self.date_publication, "date_publication"
        )

    def vers_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PassageDocumentaire:
    """Extrait indexé d'un document source avec sa localisation (page ou section)."""

    id_passage: str
    id_document: str
    contenu: str
    titre_document: str
    date_publication: str
    page: int | str | None = None
    section: str | None = None
    url: str = ""
    organisme: str = ""

    def __post_init__(self) -> None:
        self.id_passage = _exiger_texte_non_vide(self.id_passage, "id_passage")
        self.id_document = _exiger_texte_non_vide(self.id_document, "id_document")
        self.contenu = _exiger_texte_non_vide(self.contenu, "contenu")
        self.titre_document = _exiger_texte_non_vide(
            self.titre_document, "titre_document"
        )
        self.date_publication = _exiger_texte_non_vide(
            self.date_publication, "date_publication"
        )
        if isinstance(self.page, int) and self.page < 1:
            raise ValueError("Le numéro de page doit être supérieur ou égal à 1.")
        if self.page is None and (not self.section or not self.section.strip()):
            raise ValueError(
                "Un passage documentaire doit préciser au moins 'page' ou 'section'."
            )

    def vers_dict_agent(self) -> dict[str, Any]:
        """Sérialise le passage au format attendu par src/agent/tools.py et agent.py."""
        localisation = self.page if self.page is not None else self.section
        return {
            "texte": self.contenu,
            "document": self.titre_document,
            "date": self.date_publication,
            "page": localisation,
        }

    def vers_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResultatRecherche:
    """Résultat unitaire retourné par la recherche vectorielle."""

    passage: PassageDocumentaire
    score: float | None = None
    rang: int | None = None

    def __post_init__(self) -> None:
        if self.score is not None:
            if not isinstance(self.score, (int, float)) or not math.isfinite(self.score):
                raise ValueError("Le score de pertinence doit être un nombre fini.")
            self.score = float(self.score)
        if self.rang is not None and self.rang < 1:
            raise ValueError("Le rang doit être supérieur ou égal à 1.")

    def vers_dict(self) -> dict[str, Any]:
        return {
            "passage": self.passage.vers_dict(),
            "score": self.score,
            "rang": self.rang,
        }


@dataclass
class Citation:
    """Citation normalisée (F7 : titre, date et page ou section)."""

    titre: str
    date: str
    page: int | str | None = None
    section: str | None = None
    id_document: str = ""
    id_passage: str = ""

    def __post_init__(self) -> None:
        self.titre = _exiger_texte_non_vide(self.titre, "titre")
        self.date = _exiger_texte_non_vide(self.date, "date")
        if isinstance(self.page, int) and self.page < 1:
            raise ValueError("Le numéro de page d'une citation doit être >= 1.")
        if self.page is None and (not self.section or not self.section.strip()):
            raise ValueError(
                "Une citation doit indiquer une 'page' ou une 'section' (F7)."
            )

    def formater(self) -> str:
        """Formate la citation de manière lisible pour les réponses et fiches PDF."""
        if self.page is not None:
            loc = f"page {self.page}"
        else:
            loc = f"section {self.section}"
        return f"{self.titre}, {self.date}, {loc}"

    def vers_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReponseRAG:
    """Réponse structurée du module RAG (F6, F7, F8)."""

    question: str
    information_disponible: bool
    reponse: str = ""
    passages: list[PassageDocumentaire] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    resultats: list[ResultatRecherche] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.question = _exiger_texte_non_vide(self.question, "question")
        if self.information_disponible:
            if not self.passages and not self.resultats:
                raise ValueError(
                    "Une réponse avec information_disponible=True doit contenir au moins un passage."
                )
            if not self.citations:
                raise ValueError(
                    "Une réponse avec information_disponible=True doit contenir au moins une citation (F7)."
                )
        else:
            if not self.reponse.strip():
                self.reponse = "Information introuvable dans les documents disponibles."

    def vers_contrat_agent(self) -> dict[str, Any]:
        """Retourne le dictionnaire compatible avec tools.recherche_rag(question)."""
        if not self.information_disponible:
            return {"trouve": False, "passages": []}
        passages_source = self.passages or [r.passage for r in self.resultats]
        return {
            "trouve": True,
            "passages": [p.vers_dict_agent() for p in passages_source],
        }

    def vers_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "information_disponible": self.information_disponible,
            "reponse": self.reponse,
            "passages": [p.vers_dict() for p in self.passages],
            "citations": [c.vers_dict() for c in self.citations],
            "resultats": [r.vers_dict() for r in self.resultats],
        }


@dataclass
class DonneesFichePDF:
    """Données requises pour la génération d'une fiche PDF de suivi (F15)."""

    diagnostic: str
    score_confiance: float | None
    conseils: list[str]
    dates_controle: list[str]
    sources: list[Citation]
    chemin_photo: str | None = None
    photo_octets: bytes | None = None
    chemin_gradcam: str | None = None
    gradcam_octets: bytes | None = None
    autres_classes: list[dict[str, Any]] = field(default_factory=list)
    doute_diagnostic: bool = False
    id_fiche: str = ""
    culture: str = ""
    date_generation: str = ""
    mode_demonstration: bool = False
    est_partiel: bool = False
    urls_sources: dict[str, str] = field(default_factory=dict)
    organismes_sources: dict[str, str] = field(default_factory=dict)
    actions_controle: list[dict[str, str]] = field(default_factory=list)
    avertissement: str = (
        "Cette fiche constitue une aide à la décision et ne remplace pas un "
        "diagnostic agronomique certifié. En cas de doute ou de situation urgente, "
        "contactez un conseiller agricole."
    )

    def __post_init__(self) -> None:
        self.diagnostic = _exiger_texte_non_vide(self.diagnostic, "diagnostic")
        if self.score_confiance is not None:
            if not isinstance(self.score_confiance, (int, float)) or not (
                0.0 <= float(self.score_confiance) <= 1.0
            ):
                raise ValueError("score_confiance doit être compris entre 0.0 et 1.0.")
            self.score_confiance = float(self.score_confiance)
        elif not self.est_partiel:
            raise ValueError("score_confiance est requis lorsque est_partiel=False.")

        if not self.est_partiel:
            if not self.conseils or any(not isinstance(c, str) or not c.strip() for c in self.conseils):
                raise ValueError("conseils doit contenir au moins un conseil non vide.")
            if not self.sources:
                raise ValueError("sources doit contenir au moins une citation (F15).")

    def vers_dict(self) -> dict[str, Any]:
        return {
            "id_fiche": self.id_fiche,
            "diagnostic": self.diagnostic,
            "score_confiance": self.score_confiance,
            "autres_classes": list(self.autres_classes),
            "doute_diagnostic": self.doute_diagnostic,
            "conseils": list(self.conseils),
            "dates_controle": list(self.dates_controle),
            "actions_controle": list(self.actions_controle),
            "sources": [s.vers_dict() for s in self.sources],
            "chemin_photo": self.chemin_photo,
            "culture": self.culture,
            "date_generation": self.date_generation,
            "mode_demonstration": self.mode_demonstration,
            "est_partiel": self.est_partiel,
            "avertissement": self.avertissement,
        }


@dataclass
class ChunkDocumentaire:
    """Morceau de texte issu du découpage déterministe d'une page nettoyée."""

    id_chunk: str
    id_page: str
    id_document: str
    numero_chunk: int
    titre: str
    organisme: str
    date_publication: str
    url: str
    licence: str
    page: int
    langue: str
    theme: str
    texte: str
    debut_caractere: int
    fin_caractere: int
    nombre_caracteres: int
    nombre_mots: int

    def __post_init__(self) -> None:
        self.id_chunk = _exiger_texte_non_vide(self.id_chunk, "id_chunk")
        self.id_page = _exiger_texte_non_vide(self.id_page, "id_page")
        self.id_document = _exiger_texte_non_vide(self.id_document, "id_document")
        self.texte = _exiger_texte_non_vide(self.texte, "texte")
        if self.numero_chunk < 1:
            raise ValueError("numero_chunk doit être >= 1.")
        if self.page < 1:
            raise ValueError("page doit être >= 1.")
        if self.debut_caractere < 0 or self.fin_caractere <= self.debut_caractere:
            raise ValueError("Offsets invalides pour le chunk.")

    def vers_dict(self) -> dict[str, Any]:
        return asdict(self)
