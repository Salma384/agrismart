"""Boutons Copier et Écouter sous une réponse (exécutés par le navigateur)."""

import json

import streamlit as st


def copier_ecouter(texte: str) -> None:
    donnee = json.dumps(texte).replace("<", "\\u003c")
    st.iframe(f"""<style>body{{margin:0}} button{{background:none;border:1px solid #3f7d5a;
    color:#5a9a74;border-radius:8px;padding:3px 10px;cursor:pointer;margin-right:6px}}</style>
    <button id="c">⧉ Copier</button><button id="e">🔊 Écouter</button>
    <script>const t={donnee};
    c.onclick=()=>navigator.clipboard.writeText(t).then(()=>c.textContent="✓ Copié");
    e.onclick=()=>{{const s=speechSynthesis;if(s.speaking){{s.cancel();return}}
    const u=new SpeechSynthesisUtterance(t.replace(/[*#]/g,""));u.lang="fr-FR";s.speak(u)}};
    </script>""", height=40)
