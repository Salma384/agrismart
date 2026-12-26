"""Comptes et historique dans une base SQLite locale (jamais envoyée sur GitHub)."""

import hashlib
import json
import os
import sqlite3

CHEMIN = os.getenv("AGRISMART_DB", "data/agrismart.db")


def connexion():
    os.makedirs(os.path.dirname(CHEMIN) or ".", exist_ok=True)
    c = sqlite3.connect(CHEMIN)
    c.execute("CREATE TABLE IF NOT EXISTS comptes(nom TEXT PRIMARY KEY, sel BLOB, mdp BLOB)")
    c.execute("CREATE TABLE IF NOT EXISTS conv(id INTEGER PRIMARY KEY, nom TEXT, titre TEXT,"
              " messages TEXT, memoire TEXT)")
    return c


def executer(sql, valeurs=()):
    c = connexion()
    with c:
        curseur = c.execute(sql, valeurs)
        resultat = curseur.fetchall(), curseur.lastrowid
    c.close()
    return resultat


def hacher(mdp, sel):
    return hashlib.pbkdf2_hmac("sha256", mdp.encode(), sel, 200_000)


def creer_compte(nom, mdp):
    if not nom or len(mdp) < 6:
        return False
    sel = os.urandom(16)
    try:
        executer("INSERT INTO comptes VALUES(?,?,?)", (nom, sel, hacher(mdp, sel)))
    except sqlite3.IntegrityError:
        return False
    return True


def verifier(nom, mdp):
    lignes = executer("SELECT sel, mdp FROM comptes WHERE nom=?", (nom,))[0]
    return bool(lignes) and hacher(mdp, lignes[0][0]) == lignes[0][1]


def sauver(nom, ident, messages, memoire):
    donnees = (json.dumps(messages), json.dumps(memoire))
    if ident is None:
        titre = messages[0]["texte"][:30]
        return executer("INSERT INTO conv(nom,titre,messages,memoire) VALUES(?,?,?,?)",
                        (nom, titre, *donnees))[1]
    executer("UPDATE conv SET messages=?, memoire=? WHERE id=? AND nom=?", (*donnees, ident, nom))
    return ident


def lister(nom):
    return executer("SELECT id, titre FROM conv WHERE nom=? ORDER BY id DESC", (nom,))[0]


def charger(nom, ident):
    ligne = executer("SELECT messages, memoire FROM conv WHERE id=? AND nom=?", (ident, nom))[0][0]
    return json.loads(ligne[0]), json.loads(ligne[1])


def supprimer(nom, ident):
    executer("DELETE FROM conv WHERE id=? AND nom=?", (ident, nom))


def existe(nom):
    return bool(executer("SELECT 1 FROM comptes WHERE nom=?", (nom,))[0])


def sauver_profil(email, prenom, nom):
    executer("CREATE TABLE IF NOT EXISTS profils(email TEXT PRIMARY KEY, prenom TEXT, nom TEXT)")
    executer("INSERT OR REPLACE INTO profils VALUES(?,?,?)", (email, prenom, nom))


def prenom(email):
    executer("CREATE TABLE IF NOT EXISTS profils(email TEXT PRIMARY KEY, prenom TEXT, nom TEXT)")
    lignes = executer("SELECT prenom FROM profils WHERE email=?", (email,))[0]
    return lignes[0][0] if lignes else email


def renommer(nom, ident, titre):
    executer("UPDATE conv SET titre=? WHERE id=? AND nom=?", (titre, ident, nom))
