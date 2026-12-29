"""Tests unitaires de src/rag/schemas.py (sans modèle IA ni accès réseau)."""

import pytest

from src.rag.schemas import (
    Citation,
    DocumentSource,
    DonneesFichePDF,
    PassageDocumentaire,
    ReponseRAG,
    ResultatRecherche,
)


def _exemple_passage() -> PassageDocumentaire:
    return PassageDocumentaire(
        id_passage="doc1_p1_0",
        id_document="doc1",
        contenu="Éviter l'arrosage sur le feuillage en fin de journée.",
        titre_document="Guide tomate ITAB",
        date_publication="2024-05-10",
        page=12,
        organisme="ITAB",
    )


def _exemple_citation() -> Citation:
    return Citation(
        titre="Guide tomate ITAB",
        date="2024-05-10",
        page=12,
        id_document="doc1",
        id_passage="doc1_p1_0",
    )


def test_creation_et_serialisation_document_source():
    doc = DocumentSource(
        id_document="doc1",
        titre="Guide tomate ITAB",
        organisme="ITAB",
        date_publication="2024-05-10",
        licence="Licence Ouverte",
        langue="fr",
        theme="mildiou",
    )
    d = doc.vers_dict()
    assert d["id_document"] == "doc1"
    assert d["titre"] == "Guide tomate ITAB"
    assert d["organisme"] == "ITAB"


def test_passage_et_serialisation_contrat_agent():
    passage = _exemple_passage()
    agent_dict = passage.vers_dict_agent()
    assert set(agent_dict.keys()) == {"texte", "document", "date", "page"}
    assert agent_dict["document"] == "Guide tomate ITAB"
    assert agent_dict["date"] == "2024-05-10"
    assert agent_dict["page"] == 12


def test_passage_sans_page_ni_section_refuse():
    with pytest.raises(ValueError):
        PassageDocumentaire(
            id_passage="p1",
            id_document="d1",
            contenu="Texte utile.",
            titre_document="Doc",
            date_publication="2025-01-01",
            page=None,
            section=None,
        )


def test_citation_validation_source_manquante():
    with pytest.raises(ValueError):
        Citation(titre="", date="2025-01-01", page=1)

    with pytest.raises(ValueError):
        Citation(titre="Doc", date="2025-01-01", page=None, section="")

    c_section = Citation(titre="Fiche Ephytia", date="2025-01-01", section="Prévention")
    assert "section Prévention" in c_section.formater()


def test_resultat_recherche_scores_flexibles():
    passage = _exemple_passage()
    r1 = ResultatRecherche(passage=passage, score=0.87, rang=1)
    r2 = ResultatRecherche(passage=passage, score=14.32, rang=2)  # ex. distance L2 FAISS
    assert r1.vers_dict()["score"] == 0.87
    assert r2.vers_dict()["score"] == 14.32

    with pytest.raises(ValueError):
        ResultatRecherche(passage=passage, score=float("nan"))


def test_reponse_rag_avec_et_sans_information():
    passage = _exemple_passage()
    citation = _exemple_citation()

    rep_ok = ReponseRAG(
        question="Comment prévenir le mildiou ?",
        information_disponible=True,
        reponse="Évitez d'arroser le feuillage.",
        passages=[passage],
        citations=[citation],
    )
    contrat = rep_ok.vers_contrat_agent()
    assert contrat["trouve"] is True
    assert len(contrat["passages"]) == 1

    # F8 : question hors corpus
    rep_abs = ReponseRAG(
        question="Quel est le prix du blé ?",
        information_disponible=False,
    )
    assert "introuvable" in rep_abs.reponse.lower()
    assert rep_abs.vers_contrat_agent() == {"trouve": False, "passages": []}

    # Réponse positive sans citation ni passage interdite (F7)
    with pytest.raises(ValueError):
        ReponseRAG(
            question="Comment traiter ?",
            information_disponible=True,
            passages=[passage],
            citations=[],
        )


def test_donnees_fiche_pdf_validation_et_serialisation():
    citation = _exemple_citation()
    fiche = DonneesFichePDF(
        diagnostic="Mildiou de la tomate",
        score_confiance=0.82,
        conseils=["Supprimer les feuilles atteintes", "Aérer la serre"],
        dates_controle=["2026-06-15", "2026-06-22"],
        sources=[citation],
        chemin_photo="data/tmp/tomate.jpg",
        culture="tomate",
    )
    d = fiche.vers_dict()
    assert d["diagnostic"] == "Mildiou de la tomate"
    assert d["score_confiance"] == 0.82
    assert len(d["sources"]) == 1

    with pytest.raises(ValueError):
        DonneesFichePDF(
            diagnostic="Mildiou",
            score_confiance=1.5,
            conseils=["Surveiller"],
            dates_controle=[],
            sources=[citation],
        )

    with pytest.raises(ValueError):
        DonneesFichePDF(
            diagnostic="Mildiou",
            score_confiance=0.8,
            conseils=["Surveiller"],
            dates_controle=[],
            sources=[],
        )
