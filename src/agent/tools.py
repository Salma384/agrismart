"""Contrats des outils de l'agent. Versions FAUSSES, à remplacer par les vraies."""


def diagnostic_image(chemin_image: str) -> dict:
    """Membre A. Top 3, signalement de doute et carte Grad-CAM (modèle réel)."""
    from src.vision.diagnostic import diagnostiquer  # torch chargé au besoin

    return diagnostiquer(chemin_image)


def recherche_rag(question: str) -> dict:
    """Membre B. Retourne les passages trouvés avec leurs sources."""
    return {
        "trouve": True,
        "passages": [
            {
                "texte": "Passage factice.",
                "document": "Document factice",
                "date": "2026-01-01",
                "page": 1,
            }
        ],
    }


def extraction(message: str) -> dict:
    """Membre C. Extrait les informations du message (None si absente)."""
    return {"culture": "tomate", "symptomes": ["taches brunes"], "duree": None, "urgence": "moyenne"}


def meteo(ville: str) -> dict:
    """Membre C. Si l'API est en panne : disponible = False."""
    return {"disponible": True, "pluie_mm": 4.0, "humidite": 85, "temperature": 18.0}


def calendrier(maladie: str, date_diagnostic: str) -> dict:
    """Membre C. Dates au format AAAA-MM-JJ."""
    return {"dates_controle": ["2027-01-05"], "source": "Document factice"}
