"""Partage d'une seule conversation : lien en lecture seule ou fichier à envoyer."""

import html
import json
import secrets
import socket

import streamlit as st

from src.app import base


def table():
    base.executer("CREATE TABLE IF NOT EXISTS partages(jeton TEXT PRIMARY KEY, conv INTEGER,"
                  " nom TEXT, titre TEXT, messages TEXT)")


def creer(nom, ident, titre, messages):
    """Copie figée : les messages ajoutés ensuite ne sont pas partagés."""
    table()
    arreter(nom, ident)
    jeton = secrets.token_urlsafe(16)
    base.executer("INSERT INTO partages VALUES(?,?,?,?,?)",
                  (jeton, ident, nom, titre, json.dumps(messages)))
    return jeton


def lire(jeton):
    table()
    lignes = base.executer("SELECT titre, messages FROM partages WHERE jeton=?", (jeton,))[0]
    return (lignes[0][0], json.loads(lignes[0][1])) if lignes else None


def arreter(nom, ident):
    table()
    base.executer("DELETE FROM partages WHERE nom=? AND conv=?", (nom, ident))


def adresse():
    """Adresse de ce PC sur le réseau local."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        except OSError:
            ip = "localhost"
    return f"http://{ip}:{st.get_option('server.port')}"


def page(titre, messages):
    corps = "".join(
        f"<p><b>{'Question' if m['role'] == 'user' else 'AgriSmart'} :</b><br>"
        f"{html.escape(m['texte']).replace(chr(10), '<br>')}</p>" for m in messages)
    return (f"<!doctype html><meta charset='utf-8'><title>{html.escape(titre)}</title>"
            "<body style='font-family:Georgia;max-width:700px;margin:40px auto;padding:0 16px'>"
            f"<h2 style='color:#3f7d5a'>AgriSmart : {html.escape(titre)}</h2>{corps}"
            "<hr><small>Aide au diagnostic, pas un avis agronomique certifié.</small>")


def bouton(nom, ident, titre, messages):
    with st.popover("Partager", icon=":material/ios_share:", use_container_width=True):
        st.caption("Seule cette conversation est partagée. Les photos et audios ne le sont pas.")
        if st.button("🔗 Créer un lien"):
            st.session_state.lien = (ident, f"{adresse()}/?partage="
                                     f"{creer(nom, ident, titre, messages)}")
        lien = st.session_state.get("lien")
        if lien and lien[0] == ident:
            st.code(lien[1], language=None)
            st.caption("Valable sur le même Wi-Fi, tant que l'application tourne.")
        st.download_button("📄 Fichier à envoyer", page(titre, messages),
                           "conversation.html", "text/html")
        if st.button("Arrêter le partage"):
            arreter(nom, ident)
            st.session_state.pop("lien", None)
            st.success("Lien désactivé.")


def afficher_si_demande():
    jeton = st.query_params.get("partage")
    if not jeton:
        return
    contenu = lire(jeton)
    if not contenu:
        st.error("Ce lien n'existe pas ou a été désactivé.")
    else:
        st.title(contenu[0])
        st.caption("Conversation partagée, en lecture seule. "
                   "Pas un avis agronomique certifié.")
        for m in contenu[1]:
            st.chat_message(m["role"]).write(m["texte"])
    st.stop()
