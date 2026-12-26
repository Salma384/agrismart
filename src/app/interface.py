import streamlit as st

from src.agent.agent import repondre
from src.app.validation import valider_image

st.title("AgriSmart 🍅")
st.warning("Aide au diagnostic, pas un avis agronomique certifié. Version d'essai : résultats factices.")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("memoire", {})
st.session_state.setdefault("photo_traitee", None)

photo = st.file_uploader("Photo d'une feuille (JPG ou PNG, 10 Mo max)", type=["jpg", "jpeg", "png"])
image = None
if photo:
    erreur = valider_image(photo.getvalue())
    if erreur:
        st.error(erreur)
    else:
        st.image(photo, width=300)
        if photo.file_id != st.session_state.photo_traitee:
            image = photo.name

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["texte"])

question = st.chat_input("Posez votre question")
if question:
    st.chat_message("user").write(question)
    reponse = repondre(question, image, st.session_state.memoire)
    if image:
        st.session_state.photo_traitee = photo.file_id
    st.chat_message("assistant").write(reponse)
    st.session_state.messages += [
        {"role": "user", "texte": question},
        {"role": "assistant", "texte": reponse},
    ]
