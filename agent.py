#!/usr/bin/env python3
"""Agent de veille autonome utilisant ddgs + flux RSS + Gemini (avec fallback) et Telegram."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from ddgs import DDGS
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
PROFIL_PATH = BASE_DIR / "profil.md"
HISTORIQUE_PATH = BASE_DIR / "historique.json"
MODELS_FALLBACK: list[str] = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]
MAX_TENTATIVES_GEMINI = 3
DELAI_REESSAI_SECONDES = 15
MAX_HISTORIQUE = 200
TELEGRAM_MAX_LEN = 4096
MESSAGE_RIEN_DE_NOUVEAU = "🤖 <b>Veille terminée</b> — Rien de nouveau pour le moment."

RECHERCHES: list[str] = [
    "Campus France Mali calendrier 2027",
    "bourse master intelligence artificielle France AUF",
    "PettingZoo Stable-Baselines3 release",
    "Anthropic Claude release",
    "OpenRouter free model API",
    "GitHub Student Developer Pack new offer",
    "MaliBots robotique",
    "Brawl Stars Championship schedule",
]

FLUX_RSS: list[dict[str, Any]] = [
    {
        "categorie": "Hugging Face Blog",
        "url": "https://huggingface.co/blog/feed.xml",
        "limite": 4,
    },
    {
        "categorie": "arXiv cs.AI",
        "url": "https://export.arxiv.org/rss/cs.AI",
        "limite": 4,
    },
    {
        "categorie": "OpenAI News",
        "url": "https://openai.com/news/rss.xml",
        "limite": 4,
    },
    {
        "categorie": "Google DeepMind Blog",
        "url": "https://deepmind.google/blog/feed/basic/",
        "limite": 4,
    },
    {
        "categorie": "TechCrunch AI",
        "url": "https://techcrunch.com/category/artificial-intelligence/feed/",
        "limite": 4,
    },
]


def charger_profil() -> str:
    if not PROFIL_PATH.exists():
        raise FileNotFoundError(f"Fichier profil introuvable : {PROFIL_PATH}")
    return PROFIL_PATH.read_text(encoding="utf-8").strip()


def charger_historique() -> list[str]:
    if not HISTORIQUE_PATH.exists():
        return []
    try:
        data = json.loads(HISTORIQUE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"historique.json invalide : {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("historique.json doit contenir une liste JSON.")
    return [str(item).strip() for item in data if str(item).strip()]


def sauvegarder_historique(historique: list[str]) -> None:
    deduplique: list[str] = list(dict.fromkeys(item.strip() for item in historique if item.strip()))
    tronque = deduplique[-MAX_HISTORIQUE:]
    HISTORIQUE_PATH.write_text(
        json.dumps(tronque, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def nettoyer_texte(texte: str, limite: int = 400) -> str:
    sans_html = re.sub(r"<[^>]+>", " ", texte)
    propre = re.sub(r"\s+", " ", sans_html).strip()
    if len(propre) > limite:
        return propre[:limite].rstrip() + "..."
    return propre


def texte_enfant(element: ET.Element, noms: tuple[str, ...]) -> str:
    if noms == ("link",):
        lien_secours = ""
        for enfant in element:
            tag = enfant.tag.split("}")[-1].lower()
            if tag != "link":
                continue
            href = enfant.attrib.get("href", "").strip()
            rel = enfant.attrib.get("rel", "").strip().lower()
            if href:
                if rel in ("", "alternate"):
                    return href
                if not lien_secours:
                    lien_secours = href
            elif enfant.text and enfant.text.strip():
                return enfant.text.strip()
        return lien_secours

    for enfant in element:
        tag = enfant.tag.split("}")[-1].lower()
        if tag in noms and enfant.text and enfant.text.strip():
            return enfant.text.strip()
    return ""


def lire_flux_rss(deja_vus: set[str]) -> list[dict[str, str]]:
    resultats: list[dict[str, str]] = []

    for flux in FLUX_RSS:
        try:
            resp = requests.get(
                flux["url"],
                timeout=20,
                headers={"User-Agent": "agent-veille/1.0"},
            )
            resp.raise_for_status()
            racine = ET.fromstring(resp.content)
        except Exception as exc:
            print(
                f"Avertissement : échec de lecture RSS ({flux['categorie']}) : {exc}",
                file=sys.stderr,
            )
            continue

        entrees = [
            el
            for el in racine.iter()
            if el.tag.split("}")[-1].lower() in ("item", "entry")
        ]

        for entree in entrees[: flux["limite"]]:
            url = texte_enfant(entree, ("link",))
            titre = nettoyer_texte(texte_enfant(entree, ("title",)), limite=200)
            extrait = nettoyer_texte(
                texte_enfant(entree, ("description", "summary", "content")),
                limite=400,
            )
            if not url or url in deja_vus:
                continue
            deja_vus.add(url)
            resultats.append(
                {
                    "categorie": f"RSS - {flux['categorie']}",
                    "titre": titre,
                    "url": url,
                    "extrait": extrait,
                }
            )

    return resultats


def rechercher_web(historique: list[str]) -> list[dict[str, str]]:
    deja_vus = set(historique)
    resultats: list[dict[str, str]] = []

    with DDGS() as ddgs:
        for i, requete in enumerate(RECHERCHES):
            if i > 0:
                time.sleep(1.5)
            try:
                bruts = ddgs.text(
                    requete,
                    max_results=6,
                )
            except Exception as exc:
                print(
                    f"Avertissement : échec de recherche DDGS ({requete}) : {exc}",
                    file=sys.stderr,
                )
                continue

            for item in bruts or []:
                url = str(item.get("href", "")).strip()
                titre = str(item.get("title", "")).strip()
                extrait = str(item.get("body", "")).strip()
                if not url or url in deja_vus:
                    continue
                deja_vus.add(url)
                resultats.append(
                    {
                        "categorie": f"DDGS - {requete}",
                        "titre": titre,
                        "url": url,
                        "extrait": extrait,
                    }
                )

    resultats.extend(lire_flux_rss(deja_vus))
    return resultats


def construire_prompt(
    profil: str,
    historique: list[str],
    resultats_web: list[dict[str, str]],
) -> str:
    date_jour = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    historique_json = json.dumps(historique, ensure_ascii=False, indent=2)
    resultats_json = json.dumps(resultats_web, ensure_ascii=False, indent=2)

    return f"""Tu es un agent de veille autonome ultra-sélectif.
Date du jour (UTC) : {date_jour}

Voici le profil et les règles strictes de veille de l'utilisateur :
<profil>
{profil}
</profil>

Voici les éléments (URLs ou identifiants) DÉJÀ envoyés précédemment (NE JAMAIS les renvoyer ni les dupliquer) :
<historique>
{historique_json}
</historique>

Voici les résultats de recherche web et flux RSS collectés aujourd'hui :
<resultats_web>
{resultats_json}
</resultats_web>

TA MISSION :
1. Analyse UNIQUEMENT les résultats fournis dans <resultats_web>. N'invente jamais d'URL ni d'information absente de ces résultats.
2. Filtre impitoyablement selon les règles du <profil> : ignore tout article généraliste, contenu ancien, page générique sans annonce concrète, offre senior (3+ ans d'expérience) ou élément déjà couvert dans <historique>.
3. S'il n'y a aucune nouveauté concrète et pertinente, mets `"envoyer": false`, `"message": ""` et `"nouveaux_items": []`.
4. S'il y a au moins une nouveauté pertinente, mets `"envoyer": true` et rédige un résumé concis, structuré (par axe si pertinent) et directement actionnable dans `"message"`.

FORMAT DE SORTIE OBLIGATOIRE :
Réponds UNIQUEMENT avec un objet JSON valide (aucun texte avant ou après) respectant exactement ce schéma :
```json
{{
  "envoyer": true,
  "message": "<b>Veille IA &amp; Opportunités</b>\\n\\n• <b>Titre court</b> — Résumé concis (date limite / intérêt). <a href=\\"[https://exemple.com](https://exemple.com)\\">Voir l'annonce</a>",
  "nouveaux_items": [
    "[https://exemple.com](https://exemple.com)"
  ]
}}
```

CONTRAINTES STRICTES POUR `message` (HTML Telegram) :
- Utilise UNIQUEMENT les balises HTML supportées par Telegram : `<b>`, `<i>`, `<u>`, `<s>`, `<a href="...">`, `<code>`, `<pre>`, `<blockquote>`.
- N'utilise JAMAIS `<p>`, `<br>`, `<ul>`, `<li>`, `<h1>` ou de syntaxe Markdown (`**`, `##`, `[texte](url)`). Utilise des sauts de ligne `\\n` et des puces `•`.
- Échappe `&` en `&amp;` dans le texte normal et évite `<` ou `>` hors balises HTML valides.
- Inclus toujours les liens cliquables `<a href="...">...</a>` exacts issus de <resultats_web>.
- Garde le message concis (moins de 3500 caractères).
- Dans `nouveaux_items`, liste l'URL exacte (issue de <resultats_web>) de chaque nouveauté incluse dans `message`.
"""


def est_erreur_recuperable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (404, 429, 503):
        return True
    texte = str(exc).lower()
    return (
        "404" in texte
        or "429" in texte
        or "503" in texte
        or "not_found" in texte
        or "resource_exhausted" in texte
        or "unavailable" in texte
        or "overloaded" in texte
    )


def appeler_gemini_avec_secours(client: genai.Client, prompt: str) -> str:
    derniere_erreur: Exception | None = None

    for tentative in range(1, MAX_TENTATIVES_GEMINI + 1):
        for modele in MODELS_FALLBACK:
            try:
                response = client.models.generate_content(
                    model=modele,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                    ),
                )
                if not response.text:
                    raise RuntimeError(f"Réponse vide reçue du modèle {modele}.")
                print(f"Analyse effectuée avec le modèle : {modele} (tentative {tentative})")
                return response.text
            except Exception as exc:
                if est_erreur_recuperable(exc):
                    print(
                        f"Avertissement : {modele} indisponible (tentative {tentative}/{MAX_TENTATIVES_GEMINI}) : {exc}",
                        file=sys.stderr,
                    )
                    derniere_erreur = exc
                    continue
                raise

        if tentative < MAX_TENTATIVES_GEMINI:
            print(
                f"Tous les modèles sont saturés, nouvelle tentative dans {DELAI_REESSAI_SECONDES}s...",
                file=sys.stderr,
            )
            time.sleep(DELAI_REESSAI_SECONDES)

    raise RuntimeError(
        f"Tous les modèles Gemini ont échoué après {MAX_TENTATIVES_GEMINI} tentatives : {derniere_erreur}"
    ) from derniere_erreur


def extraire_json(texte: str) -> dict[str, Any]:
    contenu = texte.strip()

    bloc = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", contenu, flags=re.DOTALL)
    if bloc:
        candidat = bloc.group(1)
    else:
        debut = contenu.find("{")
        fin = contenu.rfind("}")
        if debut == -1 or fin == -1 or fin <= debut:
            raise ValueError(f"Aucun objet JSON trouvé dans la réponse du modèle :\n{contenu[:500]}")
        candidat = contenu[debut : fin + 1]

    try:
        resultat = json.loads(candidat)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON mal formé renvoyé par le modèle : {exc}\nExtrait : {candidat[:500]}") from exc

    if not isinstance(resultat, dict):
        raise ValueError("La réponse JSON du modèle doit être un objet.")

    envoyer = resultat.get("envoyer")
    message = resultat.get("message", "")
    nouveaux_items = resultat.get("nouveaux_items", [])

    if not isinstance(envoyer, bool):
        raise ValueError(f"Champ 'envoyer' invalide (booléen attendu) : {envoyer!r}")
    if not isinstance(message, str):
        raise ValueError(f"Champ 'message' invalide (chaîne attendue) : {message!r}")
    if not isinstance(nouveaux_items, list):
        raise ValueError(f"Champ 'nouveaux_items' invalide (liste attendue) : {nouveaux_items!r}")

    return {
        "envoyer": envoyer,
        "message": message.strip(),
        "nouveaux_items": [str(item).strip() for item in nouveaux_items if str(item).strip()],
    }


def decouper_message(message: str, limite: int = TELEGRAM_MAX_LEN) -> list[str]:
    if len(message) <= limite:
        return [message]

    morceaux: list[str] = []
    courant = ""
    for ligne in message.splitlines(keepends=True):
        if len(courant) + len(ligne) <= limite:
            courant += ligne
        else:
            if courant:
                morceaux.append(courant.rstrip())
            if len(ligne) > limite:
                for i in range(0, len(ligne), limite):
                    morceaux.append(ligne[i : i + limite])
                courant = ""
            else:
                courant = ligne
    if courant:
        morceaux.append(courant.rstrip())
    return morceaux


def envoyer_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if not token or not chat_id:
        raise EnvironmentError(
            "Les variables d'environnement TELEGRAM_TOKEN et TELEGRAM_CHAT_ID sont requises."
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for morceau in decouper_message(message):
        payload = {
            "chat_id": chat_id,
            "text": morceau,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        resp = requests.post(url, json=payload, timeout=30)
        if resp.status_code == 400 and "can't parse entities" in resp.text.lower():
            print(
                "Avertissement : HTML Telegram invalide, nouvel envoi en texte brut.",
                file=sys.stderr,
            )
            payload.pop("parse_mode", None)
            resp = requests.post(url, json=payload, timeout=30)

        if not resp.ok:
            raise RuntimeError(
                f"Erreur API Telegram ({resp.status_code}) : {resp.text}"
            )


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise EnvironmentError("La variable d'environnement GEMINI_API_KEY est requise.")

    profil = charger_profil()
    historique = charger_historique()
    resultats_web = rechercher_web(historique)

    if not resultats_web:
        print("Rien de nouveau (aucun résultat brut non vu).")
        envoyer_telegram(MESSAGE_RIEN_DE_NOUVEAU)
        return

    prompt = construire_prompt(profil, historique, resultats_web)

    client = genai.Client()
    reponse_texte = appeler_gemini_avec_secours(client, prompt)
    resultat = extraire_json(reponse_texte)

    if not resultat["envoyer"] or not resultat["message"]:
        print("Rien de nouveau (filtré par Gemini).")
        envoyer_telegram(MESSAGE_RIEN_DE_NOUVEAU)
        return

    envoyer_telegram(resultat["message"])
    print(f"Notification Telegram envoyée ({len(resultat['nouveaux_items'])} nouvel(aux) item(s)).")

    if resultat["nouveaux_items"]:
        historique.extend(resultat["nouveaux_items"])
        sauvegarder_historique(historique)
        print("historique.json mis à jour.")


if __name__ == "__main__":
    main()
