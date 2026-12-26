"""Écran de connexion et de création de compte."""

import base64
import re
from pathlib import Path

import streamlit as st

from src.app import base

FOND = Path("assets/fond.jpg")


def decor():
    image = ""
    if FOND.exists():
        data = base64.b64encode(FOND.read_bytes()).decode()
        image = (".stApp {background: linear-gradient(rgba(10,20,12,.55), rgba(10,20,12,.75)),"
                 f" url(data:image/jpeg;base64,{data}) center/cover fixed;}}")
    st.markdown(f"""<style>{image}
    .block-container {{max-width: 640px; padding-top: 6vh;}}
    [data-testid="stForm"] {{background: var(--background-color, #1c1e1b); padding: 40px;
      border-radius: 24px; box-shadow: 0 20px 60px rgba(0,0,0,.35);}}
    [data-testid="stForm"] input {{font-size: 1.1rem; padding: 14px;}}
    </style>""", unsafe_allow_html=True)


def ecran(connecter):
    decor()
    st.title("🌿 AgriSmart")
    action = st.radio("Compte", ["Se connecter", "Créer un compte"], horizontal=True,
                      label_visibility="collapsed")
    creation = action == "Créer un compte"
    with st.form("compte"):
        if creation:
            gauche, droite = st.columns(2)
            prenom = gauche.text_input("Prénom").strip()
            nom = droite.text_input("Nom").strip()
        email = st.text_input("Adresse email").strip().lower()
        mdp = st.text_input("Mot de passe (6 caractères au moins)", type="password")
        if creation:
            mdp2 = st.text_input("Confirmez le mot de passe", type="password")
        if not st.form_submit_button("Continuer", type="primary", use_container_width=True):
            return
    if not creation:
        if base.verifier(email, mdp):
            connecter(email)
        st.error("Email ou mot de passe incorrect.")
    elif not prenom or not nom:
        st.error("Indiquez votre prénom et votre nom.")
    elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) or len(mdp) < 6:
        st.error("Email invalide ou mot de passe trop court.")
    elif mdp != mdp2:
        st.error("Les deux mots de passe sont différents.")
    elif base.existe(email):
        st.error("Un compte existe déjà avec cet email.")
    else:
        base.creer_compte(email, mdp)
        base.sauver_profil(email, prenom, nom)
        connecter(email)
