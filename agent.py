#!/usr/bin/env python3
"""Agent de veille autonome utilisant ddgs + flux RSS + Gemini (avec fallback) et Telegram."""

from __future__ import annotations

import json
import os
import re
import sys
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
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]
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
        for requete in RECHERCHES:
            try:
                bruts = ddgs.text(
                    requete,
                    max_results=6,
                    backend="duckduckgo",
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
