import io
import time

import streamlit as st

from src.agent.agent import repondre
from src.app import base
from src.app.connexion import ecran
from src.app.validation import valider_image
from src.app.voix import transcrire

st.set_page_config(page_title="AgriSmart", page_icon="🌿")
st.markdown("""<style>
.block-container {max-width: 780px;}
h1, h2 {font-family: Georgia, serif; font-weight: 500;}
.accueil {text-align: center; margin: 14vh 0 28px;}
.stButton button {border-radius: 12px;}
[data-testid="stSidebar"] .stButton button {justify-content: flex-start;}
</style>""", unsafe_allow_html=True)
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

with st.sidebar:
    st.header("🌿 AgriSmart")
    st.button("➕ Nouvelle conversation", on_click=ouvrir, type="primary", use_container_width=True)
    st.caption("Historique")
    for ident, titre in base.lister(etat.nom):
        gauche, droite = st.columns([5, 1])
        gauche.button(titre, key=f"o{ident}", on_click=ouvrir, args=(ident,),
                      use_container_width=True)
        if droite.button("🗑", key=f"s{ident}", help="Supprimer"):
            base.supprimer(etat.nom, ident)
            if ident == etat.ident:
                ouvrir()
            st.rerun()
    st.divider()
    st.write(f"👤 {base.prenom(etat.nom)}")
    if st.button("Se déconnecter", use_container_width=True):
        etat.clear()
        st.rerun()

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
    with st.chat_message(m["role"]):
        son, photo_envoyee = etat.medias.get((etat.ident, i), (None, None))
        if son:
            st.audio(son)
        if photo_envoyee:
            st.image(photo_envoyee, width=260)
        st.write(m["texte"])

saisie = st.chat_input("Écrivez, joignez une photo ou parlez...", accept_file=True,
                       file_type=["jpg", "jpeg", "png"], accept_audio=True)
question, image, photo, son = suggestion, None, None, None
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

if question:
    accueil.empty()
    with st.chat_message("user"):
        if son:
            st.audio(son)
        if photo:
            st.image(photo, width=260)
        st.write(question)
    with st.chat_message("assistant"), st.spinner("Analyse en cours..."):
        debut = time.time()
        reponse = repondre(question, image, etat.memoire)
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
        for d in diagnostic["top3"]:
            st.progress(d["score"], text=f"{d['maladie'].capitalize()} : {d['score']:.0%}")
