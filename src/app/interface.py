import io
import os
import tempfile
import time
from pathlib import Path

import streamlit as st

from src.agent.agent import repondre
from src.app import base, partage
from src.app.actions import copier_ecouter
from src.app.connexion import ecran
from src.app.validation import valider_image
from src.app.voix import transcrire

st.set_page_config(page_title="AgriSmart", page_icon="assets/logo.svg")
st.logo("assets/marque.svg", size="large", icon_image="assets/logo.svg")
st.markdown("""<style>
.block-container {max-width: 820px; padding-top: 3.5rem;}
h1, h2, h3, [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {font-family: Georgia, serif;}
.accueil {text-align: center; margin: 16vh 0 28px;}
.stButton button, [data-testid="stPopover"] button {border-radius: 10px;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .2rem;}
[data-testid="stSidebar"] .stButton button, [data-testid="stSidebar"] [data-testid="stPopover"] button {
  border: none; background: transparent; min-height: 2.2rem; padding: 4px 10px;}
[data-testid="stSidebar"] .stButton button > div, .st-key-compte button > div {
  justify-content: flex-start; width: 100%;}
[data-testid="stSidebar"] .stButton button p {white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; font-size: .93rem;}
[data-testid="stSidebar"] button:hover, [data-testid="stSidebar"] .stButton button[kind="primary"] {
  background: rgba(63,125,90,.22); color: inherit;}
[data-testid="stSidebar"] [data-testid="stPopover"] button [data-testid="stIconMaterial"]:last-child:not(:first-child),
[data-testid="stSidebar"] [data-testid="stPopover"] button > div > div:last-child:not(:first-child) {display: none;}
[data-testid="stSidebar"] [data-testid="stTextInput"] {margin: .3rem 0 .6rem;}
.st-key-compte button {justify-content: flex-start !important;}
.st-key-compte button > * {flex: 0 0 auto !important; width: auto !important;}
.st-key-compte {position: fixed; bottom: 12px; width: 15rem; border-top: 1px solid rgba(128,128,128,.3);
  padding-top: 8px;}
[data-testid="stSidebarUserContent"] {padding-bottom: 5rem;}
[data-testid="stChatMessage"] {background: transparent;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: rgba(63,125,90,.14); border-radius: 18px; padding: 14px 18px;
  width: fit-content; max-width: 85%; margin-left: auto;}
[data-testid="stChatMessageAvatarUser"] {display: none;}
.note {text-align: center; opacity: .6; font-size: .8rem;}
</style>""", unsafe_allow_html=True)
partage.afficher_si_demande()
etat = st.session_state
etat.setdefault("medias", {})


def ouvrir(ident=None):
    etat.ident = ident
    etat.messages, etat.memoire = base.charger(etat.nom, ident) if ident else ([], {})


def connecter(email):
    etat.nom = email
    ouvrir()
    st.rerun()


if "nom" not in etat:
    ecran(connecter)
    st.stop()

conversations = base.lister(etat.nom)
titre_actuel = dict(conversations).get(etat.ident)

with st.sidebar:
    st.button("Nouvelle conversation", icon=":material/add_circle:", on_click=ouvrir,
              use_container_width=True)
    recherche = st.text_input("Rechercher", placeholder="Rechercher", icon=":material/search:",
                              label_visibility="collapsed")
    st.caption("Récents")
    for ident, titre in conversations:
        if recherche.lower() not in titre.lower():
            continue
        gauche, droite = st.columns([6, 1], gap="small", vertical_alignment="center")
        gauche.button(titre, key=f"o{ident}", on_click=ouvrir, args=(ident,),
                      use_container_width=True,
                      type="primary" if ident == etat.ident else "secondary")
        with droite.popover("", icon=":material/more_horiz:"):
            nouveau = st.text_input("Nom", titre, key=f"n{ident}")
            if st.button("✏️ Renommer", key=f"r{ident}") and nouveau.strip():
                base.renommer(etat.nom, ident, nouveau.strip())
                st.rerun()
            if st.button("🗑 Supprimer", key=f"s{ident}"):
                base.supprimer(etat.nom, ident)
                partage.arreter(etat.nom, ident)
                if ident == etat.ident:
                    ouvrir()
                st.rerun()
    with st.container(key="compte"), st.popover(base.prenom(etat.nom), use_container_width=True,
                                               icon=":material/account_circle:"):
        st.caption(etat.nom)
        st.caption("Thème clair ou sombre : menu ⋮ → Settings")
        if st.button("↪ Se déconnecter"):
            etat.clear()
            st.rerun()

if titre_actuel:
    gauche, droite = st.columns([4, 1])
    gauche.markdown(f"**{titre_actuel}**")
    with droite:
        partage.bouton(etat.nom, etat.ident, titre_actuel, etat.messages)

suggestion = None
accueil = st.empty()
if not etat.messages:
    with accueil.container():
        st.markdown(f'<div class="accueil"><h1>Comment vont vos tomates ?</h1></div>',
                    unsafe_allow_html=True)
        exemples = ["Comment prévenir le mildiou ?", "Mes feuilles ont des taches"]
        for colonne, exemple in zip(st.columns(2), exemples):
            if colonne.button(exemple, use_container_width=True):
                suggestion = exemple

for i, m in enumerate(etat.messages):
    with st.chat_message(m["role"], avatar="assets/logo.svg" if m["role"] == "assistant" else None):
        son, photo_envoyee = etat.medias.get((etat.ident, i), (None, None))
        if son:
            st.audio(son)
        if photo_envoyee:
            st.image(photo_envoyee, width=260)
        st.write(m["texte"])
        if m["role"] == "assistant":
            gauche, milieu, droite = st.columns([3, 1.3, 1.7])
            with gauche:
                copier_ecouter(m["texte"])
            avis = etat.memoire.setdefault("avis", {})
            cle = f"a{etat.ident}_{i}"
            etat.setdefault(cle, avis.get(str(i)))
            choix = milieu.feedback("thumbs", key=cle)
            if choix != avis.get(str(i)):
                avis[str(i)] = choix
                base.sauver(etat.nom, etat.ident, etat.messages, etat.memoire)
            if i == len(etat.messages) - 1 and droite.button("↻ Régénérer", key=f"g{i}"):
                etat.a_refaire = etat.messages[-2]["texte"]
                etat.messages = etat.messages[:-2]
                etat.memoire["historique"] = etat.memoire.get("historique", [])[:-2]
                avis.pop(str(i), None)
                etat.pop(cle, None)
                st.rerun()

saisie = st.chat_input("Écrivez, joignez une photo ou parlez...", accept_file=True,
                       file_type=["jpg", "jpeg", "png"], accept_audio=True)
question, image, photo, son = suggestion or etat.pop("a_refaire", None), None, None, None
if saisie:
    question = saisie.text
    if saisie.audio:
        son = saisie.audio.getvalue()
        with st.spinner("Transcription de votre audio..."):
            entendu = transcrire(io.BytesIO(son))
        question = f"{question} {entendu}".strip()
        if not question and not saisie.files:
            st.audio(son)
            st.warning("Je n'ai rien compris. Parlez en français, près du micro, "
                       "pendant au moins 2 secondes.")
            st.stop()
    if saisie.files:
        photo = saisie.files[0]
        erreur = valider_image(photo.getvalue())
        if erreur:
            st.error(erreur)
            st.stop()
        image, question = photo.name, question or "Que faire ?"
st.markdown('<div class="note">AgriSmart peut se tromper. Aide au diagnostic, '
            "pas un avis agronomique certifié.</div>", unsafe_allow_html=True)

if question:
    accueil.empty()
    with st.chat_message("user"):
        if son:
            st.audio(son)
        if photo:
            st.image(photo, width=260)
        st.write(question)
    with st.chat_message("assistant", avatar="assets/logo.svg"), st.spinner("Analyse en cours..."):
        debut = time.time()
        chemin = None
        if image:  # copie temporaire pour le modèle, supprimée aussitôt (C12)
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(image).suffix) as f:
                f.write(photo.getvalue())
            chemin = f.name
        try:
            reponse = repondre(question, chemin, etat.memoire)
            if chemin:  # carte gardée en mémoire seulement (C12)
                carte = Path(chemin).with_suffix(".gradcam.png")
                st.session_state.carte = carte.read_bytes() if carte.exists() else None
        finally:
            if chemin:
                os.remove(chemin)
                Path(chemin).with_suffix(".gradcam.png").unlink(missing_ok=True)
        reponse += f"\n\n*Réponse en {time.time() - debut:.0f} s*"
        st.write(reponse)
    etat.messages += [{"role": "user", "texte": question},
                      {"role": "assistant", "texte": reponse}]
    etat.ident = base.sauver(etat.nom, etat.ident, etat.messages, etat.memoire)
    if son or photo:
        contenu = photo.getvalue() if photo else None
        etat.medias[(etat.ident, len(etat.messages) - 2)] = (son, contenu)
    st.rerun()

diagnostic = etat.memoire.get("diagnostic")
if diagnostic:
    with st.expander("📊 Détail du diagnostic"):
        if st.session_state.get("carte"):
            st.image(st.session_state.carte, caption="Grad-CAM : zones en rouge")
        for d in diagnostic["top3"]:
            st.progress(d["score"], text=f"{d['maladie'].capitalize()} : {d['score']:.0%}")
