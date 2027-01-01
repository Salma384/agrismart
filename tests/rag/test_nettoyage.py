"""Tests unitaires de src/rag/nettoyage.py (conservation du sens et stabilité)."""

from src.rag.nettoyage import (
    detecter_lignes_repetitives,
    nettoyer_document,
    nettoyer_page,
    recoller_mots_coupes,
)


def test_conservation_accents_nombres_unites_noms_scientifiques_negations():
    brut = (
        "Ne jamais dépasser 2,5 kg/ha de cuivre.\n"
        "Phytophthora infestans se développe à 15-20 °C avec > 90 % d'humidité.\n"
        "N'appliquez pas ce traitement en plein soleil."
    )
    propre = nettoyer_page(brut)
    assert "dépasser" in propre
    assert "2,5 kg/ha" in propre
    assert "Phytophthora infestans" in propre
    assert "15-20 °C" in propre
    assert "> 90 %" in propre
    assert "Ne jamais" in propre
    assert "N'appliquez pas" in propre


def test_nettoyage_espaces_et_mots_coupes():
    brut = "Le mildiou   provoque  une défo-\nliation rapide.\u00a0\u200b\n\n\n\nConseil : aérer."
    propre = nettoyer_page(brut)
    assert "défoliation" in propre
    assert "   " not in propre
    assert "\u00a0" not in propre
    assert "\u200b" not in propre
    assert "\n\n\n" not in propre
    assert "Conseil : aérer." in propre


def test_suppression_entetes_pieds_repetitifs():
    pages = [
        "RAP Solanacées\nContenu page 1 sur le mildiou.\nPage 1",
        "RAP Solanacées\nContenu page 2 sur l'alternariose.\nPage 2",
        "RAP Solanacées\nContenu page 3 sur la septoriose.\nPage 3",
        "RAP Solanacées\nContenu page 4 sur la prévention.\nPage 4",
    ]
    repetitives = detecter_lignes_repetitives(pages)
    assert "RAP Solanacées" in repetitives
    nettoyees = nettoyer_document(pages)
    for p in nettoyees:
        assert "RAP Solanacées" not in p
        assert "Contenu page" in p


def test_stabilite_idempotence_nettoyage():
    brut = "Titre\n\n- Point 1 : 5 ml/L\n- Point 2 : Alternaria solani"
    une_fois = nettoyer_page(brut)
    deux_fois = nettoyer_page(une_fois)
    assert une_fois == deux_fois


def test_recoller_mots_coupes_preserve_majuscules():
    assert recoller_mots_coupes("traite-\nment") == "traitement"
    assert recoller_mots_coupes("TOMATE-\nSERRE") == "TOMATE-\nSERRE"
