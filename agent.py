#!/usr/bin/env python3
"""Agent de veille autonome hybride (RSS filtrés < 24h + Gemini Google Search Grounding) et Telegram."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from ddgs import DDGS
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
PROFIL_PATH = BASE_DIR / "profil.md"
HISTORIQUE_PATH = BASE_DIR / "historique.json"

MODELS_FALLBACK: list[str] = [
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-helium",
]
MAX_HISTORIQUE = 250
JOURS_MEMOIRE_SEMANTIQUE = 7
TELEGRAM_MAX_LEN = 4096
MESSAGE_RAS = "📡 <b>RAS</b> — Radar calme, rien de neuf à l'horizon."

USER_AGENT = "agent-veille/2.0 (+https://github.com)"
PARAMS_TRACKING = {
    "ref",
    "ref_src",
    "ref_url",
    "fbclid",
    "gclid",
    "igshid",
    "mc_cid",
    "mc_eid",
    "si",
}
PARAMS_TRACKING_X = {"s", "t"}

MOTS_CLES_ARXIV = (
    "reinforcement learning",
    "multi-agent",
    "marl",
    "llm",
    "coding agent",
    "autonomous agent",
    "world model",
    "tool use",
    "reasoning",
    "ppo",
    "grpo",
    "rlhf",
    "rlvr",
    "policy optimization",
    "gemini",
    "pettingzoo",
    "gymnasium",
)

FLUX_RSS: list[dict[str, Any]] = [
    {
        "categorie": "Google AI Blog",
        "url": "https://blog.google/technology/ai/rss/",
        "limite": 6,
        "fenetre_heures": 24,
    },
    {
        "categorie": "Google DeepMind Blog",
        "url": "https://deepmind.google/blog/feed/basic/",
        "limite": 5,
        "fenetre_heures": 24,
    },
    {
        "categorie": "OpenAI News",
        "url": "https://openai.com/news/rss.xml",
        "limite": 5,
        "fenetre_heures": 24,
    },
    {
        "categorie": "Hugging Face Blog",
        "url": "https://huggingface.co/blog/feed.xml",
        "limite": 5,
        "fenetre_heures": 24,
    },
    {
        "categorie": "TechCrunch AI",
        "url": "https://techcrunch.com/category/artificial-intelligence/feed/",
        "limite": 5,
        "fenetre_heures": 24,
    },
    {
        "categorie": "Hacker News IA (100+ pts)",
        "url": "https://hnrss.org/newest?q=AI+OR+LLM+OR+Gemini+OR+Claude+OR+OpenAI+OR+DeepSeek+OR+MCP+OR+Antigravity+OR+RL&points=100",
        "limite": 8,
        "fenetre_heures": 24,
    },
    {
        "categorie": "Google News - Gemini & Google AI",
        "url": "https://news.google.com/rss/search?q=(Gemini+OR+%22AI+Studio%22+OR+%22Google+AI%22+OR+Antigravity)+when:1d&hl=en-US&gl=US&ceid=US:en",
        "limite": 8,
        "fenetre_heures": 24,
    },
    {
        "categorie": "Google News - LLMs & Agents",
        "url": "https://news.google.com/rss/search?q=(Anthropic+Claude+OR+OpenAI+OR+DeepSeek+OR+%22coding+agent%22)+when:1d&hl=en-US&gl=US&ceid=US:en",
        "limite": 8,
        "fenetre_heures": 24,
    },
    {
        "categorie": "Google News - Bourses & Campus France",
        "url": "https://news.google.com/rss/search?q=(%22Campus+France%22+Mali+OR+%22bourse%22+%22Master%22+%22intelligence+artificielle%22+France+OR+MIAI)+when:7d&hl=fr&gl=FR&ceid=FR:fr",
        "limite": 6,
        "fenetre_heures": 168,
    },
    {
        "categorie": "Google News - Concours & Hackathons Mali",
        "url": "https://news.google.com/rss/search?q=(hackathon+OR+concours+innovation+OR+%22Orange+Digital+Center%22+OR+POESAM+OR+DoniLab+OR+%22Impact+Hub%22)+Mali+when:7d&hl=fr&gl=FR&ceid=FR:fr",
        "limite": 5,
        "fenetre_heures": 168,
    },
    {
        "categorie": "Google News - Stages & Jobs IT Bamako",
        "url": "https://news.google.com/rss/search?q=(stage+OR+recrutement)+(informatique+OR+d%C3%A9veloppeur+OR+data+OR+%22intelligence+artificielle%22)+Bamako+when:7d&hl=fr&gl=FR&ceid=FR:fr",
        "limite": 5,
        "fenetre_heures": 168,
    },
    {
        "categorie": "Google News - Challenges IA Afrique",
        "url": "https://news.google.com/rss/search?q=(%22Huawei+ICT+Competition%22+OR+%22IndabaX%22+OR+%22Zindi%22+OR+%22hackathon+IA%22+Afrique)+when:7d&hl=fr&gl=FR&ceid=FR:fr",
        "limite": 5,
        "fenetre_heures": 168,
    },
    {
        "categorie": "Stable-Baselines3 Releases",
        "url": "https://github.com/DLR-RM/stable-baselines3/releases.atom",
        "limite": 3,
        "fenetre_heures": 24,
    },
    {
        "categorie": "PettingZoo Releases",
        "url": "https://github.com/Farama-Foundation/PettingZoo/releases.atom",
        "limite": 3,
        "fenetre_heures": 24,
    },
    {
        "categorie": "Gymnasium Releases",
        "url": "https://github.com/Farama-Foundation/Gymnasium/releases.atom",
        "limite": 3,
        "fenetre_heures": 24,
    },
    {
        "categorie": "arXiv cs.AI",
        "url": "https://export.arxiv.org/rss/cs.AI",
        "limite": 6,
        "fenetre_heures": 36,
        "mots_cles": MOTS_CLES_ARXIV,
    },
    {
        "categorie": "arXiv cs.LG",
        "url": "https://export.arxiv.org/rss/cs.LG",
        "limite": 6,
        "fenetre_heures": 36,
        "mots_cles": MOTS_CLES_ARXIV,
    },
]

RECHERCHES_DDGS: list[str] = [
    '"Gemini API" OR "AI Studio" update',
    '"Antigravity" Google IDE',
    "Cline OR OpenCode OR MCP release",
    "OpenRouter free model",
    "GitHub Student Developer Pack",
    "Stable-Baselines3 OR PettingZoo release",
    "site:x.com Gemini OR Claude OR DeepSeek",
    "site:reddit.com/r/LocalLLaMA release",
    "site:reddit.com/r/GeminiAI quota OR update",
]

RECHERCHES_DDGS_OPPORTUNITES: list[str] = [
    "hackathon Mali OR Bamako",
    "concours innovation numérique Mali",
    '"Orange Digital Center" Mali concours',
    'DoniLab OR "Impact Hub Bamako" appel',
    "stage informatique OR IA Bamako",
    "stage développeur OR data Bamako",
    "site:emploimali.com informatique OR développeur OR data",
    "site:ml.linkedin.com/jobs développeur OR data OR IA",
    "Zindi AI competition prize",
]

AXE_CONCOURS = "CONCOURS & HACKATHONS"
AXE_STAGES_JOBS = "STAGES & JOBS BAMAKO"


def normaliser_url(url: str) -> str:
    """Normalise une URL (scheme/host en minuscules, suppression utm_*/ref/#fragment/slash final)."""
    brute = (url or "").strip()
    if not brute or any(ch.isspace() for ch in brute):
        return ""

    try:
        parts = urlsplit(brute)
    except ValueError:
        return ""

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.netloc:
        return ""

    hostname = (parts.hostname or "").lower()
    if not hostname:
        return ""

    port = parts.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"{hostname}:{port}" if port else hostname

    est_x = hostname in ("x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com")
    params_filtres: list[tuple[str, str]] = []
    for cle, valeur in parse_qsl(parts.query, keep_blank_values=False):
        cle_min = cle.lower()
        if cle_min.startswith("utm_") or cle_min in PARAMS_TRACKING:
            continue
        if est_x and cle_min in PARAMS_TRACKING_X:
            continue
        params_filtres.append((cle, valeur))

    params_filtres.sort(key=lambda kv: (kv[0].lower(), kv[1]))
    query = urlencode(params_filtres, doseq=True)
    path = parts.path.rstrip("/")

    return urlunsplit((scheme, netloc, path, query, ""))


def est_url_redirection_grounding(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    if host == "vertexaisearch.cloud.google.com":
        return True
    if host in ("google.com", "www.google.com") and parts.path == "/url":
        return True
    return False


def resoudre_url_grounding(uri: str) -> str:
    """Résout une URL de redirection Google Grounding vers la vraie URL canonique."""
    courante = (uri or "").strip()
    if not courante:
        return ""

    for _ in range(3):
        if not est_url_redirection_grounding(courante):
            break
        parts = urlsplit(courante)
        host = (parts.hostname or "").lower()
        if host in ("google.com", "www.google.com") and parts.path == "/url":
            qs = dict(parse_qsl(parts.query))
            cible = qs.get("q") or qs.get("url") or ""
            if cible:
                courante = cible
                continue
            return ""

        try:
            resp = requests.get(
                courante,
                allow_redirects=False,
                timeout=6,
                stream=True,
                headers={"User-Agent": USER_AGENT},
            )
            try:
                location = resp.headers.get("Location", "").strip()
            finally:
                resp.close()
            if not location:
                return ""
            courante = urljoin(courante, location)
        except Exception:
            return ""

    if est_url_redirection_grounding(courante):
        return ""
    return normaliser_url(courante)


def charger_profil() -> str:
    if not PROFIL_PATH.exists():
        raise FileNotFoundError(f"Fichier profil introuvable : {PROFIL_PATH}")
    return PROFIL_PATH.read_text(encoding="utf-8").strip()


def charger_historique() -> list[dict[str, str]]:
    """Charge historique.json (rétrocompatible avec l'ancien format liste d'URLs brutes)."""
    if not HISTORIQUE_PATH.exists():
        return []
    try:
        data = json.loads(HISTORIQUE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"historique.json invalide : {exc}") from exc

    if not isinstance(data, list):
        raise ValueError("historique.json doit contenir une liste JSON.")

    entrees: list[dict[str, str]] = []
    for item in data:
        if isinstance(item, str):
            url_norm = normaliser_url(item)
            if url_norm:
                entrees.append({"url": url_norm, "sujet": "", "date": ""})
        elif isinstance(item, dict):
            url_norm = normaliser_url(str(item.get("url", "")))
            sujet = str(item.get("sujet", "")).strip()
            date_str = str(item.get("date", "")).strip()
            if url_norm:
                entrees.append({"url": url_norm, "sujet": sujet, "date": date_str})

    return entrees


def extraire_urls_connues(historique: list[dict[str, str]]) -> set[str]:
    return {e["url"] for e in historique if e.get("url")}


def extraire_sujets_recents(
    historique: list[dict[str, str]],
    jours: int = JOURS_MEMOIRE_SEMANTIQUE,
    maintenant: datetime | None = None,
) -> list[dict[str, str]]:
    """Retourne les événements datés des N derniers jours pour bloquer les doublons thématiques."""
    ref = maintenant or datetime.now(timezone.utc)
    limite = ref.date() - timedelta(days=jours)
    recents: list[dict[str, str]] = []

    for entree in historique:
        sujet = entree.get("sujet", "").strip()
        date_str = entree.get("date", "").strip()
        if not sujet or not date_str:
            continue
        try:
            date_obj = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        if date_obj >= limite:
            recents.append(
                {
                    "date": date_obj.isoformat(),
                    "sujet": sujet,
                    "url": entree.get("url", ""),
                }
            )

    return recents


def sauvegarder_historique(historique: list[dict[str, str]]) -> None:
    """Déduplique par URL normalisée (en privilégiant les entrées enrichies) et sauvegarde."""
    par_url: dict[str, dict[str, str]] = {}
    ordre: list[str] = []

    for entree in historique:
        url_norm = normaliser_url(entree.get("url", ""))
        if not url_norm:
            continue
        propre = {
            "url": url_norm,
            "sujet": entree.get("sujet", "").strip()[:220],
            "date": entree.get("date", "").strip()[:10],
        }
        if url_norm not in par_url:
            ordre.append(url_norm)
            par_url[url_norm] = propre
        else:
            existant = par_url[url_norm]
            if (propre["sujet"] and not existant["sujet"]) or (
                propre["date"] and propre["date"] >= existant["date"]
            ):
                par_url[url_norm] = propre

    deduplique = [par_url[u] for u in ordre][-MAX_HISTORIQUE:]
    HISTORIQUE_PATH.write_text(
        json.dumps(deduplique, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def nettoyer_texte(texte: str, limite: int = 400) -> str:
    sans_html = re.sub(r"<[^>]+>", " ", texte or "")
    propre = re.sub(r"\s+", " ", html.unescape(sans_html)).strip()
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


def parser_date_rss(valeur: str) -> datetime | None:
    """Parse une date RSS/Atom (RFC 2822 ou ISO 8601) en datetime UTC."""
    texte = (valeur or "").strip()
    if not texte:
        return None

    try:
        dt = parsedate_to_datetime(texte)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError):
        pass

    try:
        iso = texte[:-1] + "+00:00" if texte.endswith("Z") else texte
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(texte[:10], fmt).replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue

    return None


def est_recent(dt: datetime | None, max_heures: int, maintenant: datetime) -> bool:
    """Filtre strictement par date : rejette les items non datés ou plus vieux que max_heures."""
    if dt is None:
        return False
    age_secondes = (maintenant - dt).total_seconds()
    return age_secondes <= max_heures * 3600


def _lire_un_flux_rss(
    flux: dict[str, Any],
    maintenant: datetime,
) -> list[dict[str, str]]:
    est_weekend = maintenant.weekday() in (5, 6)
    fenetre_heures = max(int(flux.get("fenetre_heures", 24)), 36 if est_weekend else 24)
    mots_cles: tuple[str, ...] = tuple(flux.get("mots_cles", ()))

    try:
        resp = requests.get(
            flux["url"],
            timeout=15,
            headers={"User-Agent": USER_AGENT},
        )
        resp.raise_for_status()
        racine = ET.fromstring(resp.content)
    except Exception as exc:
        print(
            f"Avertissement : échec de lecture RSS ({flux['categorie']}) : {exc}",
            file=sys.stderr,
        )
        return []

    entrees = [
        el
        for el in racine.iter()
        if el.tag.split("}")[-1].lower() in ("item", "entry")
    ]

    resultats: list[dict[str, str]] = []
    for entree in entrees:
        if len(resultats) >= int(flux["limite"]):
            break

        date_brute = texte_enfant(entree, ("pubdate", "published", "updated", "date"))
        dt_pub = parser_date_rss(date_brute)
        if not est_recent(dt_pub, fenetre_heures, maintenant):
            continue

        url_norm = normaliser_url(texte_enfant(entree, ("link",)))
        if not url_norm:
            continue

        titre = nettoyer_texte(texte_enfant(entree, ("title",)), limite=200)
        extrait = nettoyer_texte(
            texte_enfant(entree, ("description", "summary", "content")),
            limite=360,
        )

        if mots_cles:
            blob = f"{titre} {extrait}".lower()
            if not any(mc in blob for mc in mots_cles):
                continue

        resultats.append(
            {
                "categorie": f"RSS - {flux['categorie']}",
                "titre": titre,
                "url": url_norm,
                "extrait": extrait,
                "publie_le": dt_pub.isoformat() if dt_pub else "",
            }
        )

    return resultats


def lire_flux_rss(
    urls_connues: set[str],
    maintenant: datetime,
) -> list[dict[str, str]]:
    """Collecte les flux RSS en parallèle avec filtrage strict par date et déduplication d'URL."""
    deja_vus = set(urls_connues)
    resultats: list[dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=6) as pool:
        futurs = {
            pool.submit(_lire_un_flux_rss, flux, maintenant): flux["categorie"]
            for flux in FLUX_RSS
        }
        for futur in as_completed(futurs):
            for item in futur.result():
                if item["url"] in deja_vus:
                    continue
                deja_vus.add(item["url"])
                resultats.append(item)

    resultats.sort(key=lambda x: x.get("publie_le", ""), reverse=True)
    return resultats


def rechercher_ddgs(urls_connues: set[str]) -> list[dict[str, str]]:
    """Recherche web ciblée avec double fenêtre : < 24h (timelimit='d') Tech/IA et 7j (timelimit='w') Opportunités."""
    deja_vus = set(urls_connues)
    resultats: list[dict[str, str]] = []

    groupes_requetes: list[tuple[str, str, list[str]]] = [
        ("d", "DDGS (24h)", RECHERCHES_DDGS),
        ("w", "DDGS Opportunités (7j)", RECHERCHES_DDGS_OPPORTUNITES),
    ]

    try:
        with DDGS(timeout=8) as ddgs:
            for timelimit, prefixe, requetes in groupes_requetes:
                for requete in requetes:
                    try:
                        bruts = ddgs.text(
                            requete,
                            max_results=5,
                            timelimit=timelimit,
                            backend="duckduckgo",
                        )
                    except Exception as exc:
                        if "no results found" not in str(exc).lower():
                            print(
                                f"Avertissement : échec {prefixe} ({requete}) : {exc}",
                                file=sys.stderr,
                            )
                        continue

                    for item in bruts or []:
                        url_norm = normaliser_url(str(item.get("href", "")))
                        if not url_norm or url_norm in deja_vus:
                            continue
                        deja_vus.add(url_norm)
                        resultats.append(
                            {
                                "categorie": f"{prefixe} - {requete}",
                                "titre": nettoyer_texte(str(item.get("title", "")), limite=200),
                                "url": url_norm,
                                "extrait": nettoyer_texte(str(item.get("body", "")), limite=360),
                                "publie_le": "",
                            }
                        )
    except Exception as exc:
        print(f"Avertissement : échec initialisation DDGS : {exc}", file=sys.stderr)

    return resultats


def construire_prompt(
    profil: str,
    sujets_recents: list[dict[str, str]],
    sources_collectees: list[dict[str, str]],
    utiliser_google_search: bool,
    maintenant: datetime,
) -> str:
    date_jour = maintenant.strftime("%Y-%m-%d")
    heure_utc = maintenant.strftime("%H:%M UTC")
    historique_json = json.dumps(sujets_recents, ensure_ascii=False, indent=2)
    sources_json = json.dumps(sources_collectees, ensure_ascii=False, indent=2)

    if utiliser_google_search:
        consigne_collecte = (
            "1. Tu disposes de l'outil Google Search en temps réel EN PLUS des sources collectées ci-dessous (RSS + Google News RSS + DDGS).\n"
            "   Effectue des recherches ciblées UNIQUEMENT sur les dernières 24 heures (aujourd'hui ou hier) pour capter les signaux frais absents des sources locales.\n"
            "2. Combine les résultats vérifiés de tes recherches Google Search (< 24h uniquement) avec <sources_collectees>. N'invente JAMAIS d'URL ni d'événement."
        )
    else:
        consigne_collecte = (
            "1. Analyse STRICTEMENT et UNIQUEMENT les résultats fournis dans <sources_collectees> (RSS officiels, Google News RSS et recherche DDGS).\n"
            "2. Utilise EXCLUSIVEMENT les vraies URLs exactes présentes dans le champ `url` de <sources_collectees>. N'invente JAMAIS d'URL, de lien ni d'information absente de ces résultats."
        )

    return f"""Tu es un agent de veille autonome ultra-sélectif, fiable et sans bruit.
Date et heure actuelles : {date_jour} à {heure_utc}.

Voici le profil et les règles strictes de veille de l'utilisateur :
<profil>
{profil}
</profil>

Voici les événements DÉJÀ envoyés au cours des {JOURS_MEMOIRE_SEMANTIQUE} derniers jours (BLOQUE impérativement tout doublon thématique même si la source ou l'URL diffère) :
<historique_recent>
{historique_json}
</historique_recent>

Voici les résultats collectés aujourd'hui (flux RSS officiels, Google News RSS et DDGS, déjà filtrés par fraîcheur) :
<sources_collectees>
{sources_json}
</sources_collectees>

TA MISSION :
{consigne_collecte}
3. Filtre impitoyablement selon <profil> :
   - Double fenêtre de fraîcheur : actualités IA/Tech strictement < 24h (36h max pour arXiv) ; Opportunités (Concours/Hackathons, Stages/Jobs Bamako, Bourses & Campus France) jusqu'à 7 jours.
   - PRIORITÉ ABSOLUE aux deux axes `{AXE_CONCOURS}` et `{AXE_STAGES_JOBS}` : vérifie systématiquement qu'aucune date limite n'est déjà dépassée par rapport au {date_jour}.
   - Rejette impitoyablement : tout poste hors IT/Tech (comptabilité, marketing, commercial, RH, logistique, etc.), tout poste senior (3+ ans d'expérience), toute offre/concours expiré, gaming (Brawl Stars, Minecraft, etc.), anime/manga, Samsung/smartphones, rumeurs non vérifiées, tutoriels basiques et articles marketing généralistes.
   - Rejette tout sujet déjà couvert dans <historique_recent>, même reformulé ou relayé par un autre média.
   - Pour arXiv (`cs.AI` / `cs.LG`), sois extrêmement sévère : ne garde un papier que s'il s'agit d'une avancée majeure en RL, Multi-Agent RL ou agents autonomes.
4. S'il n'y a aucune nouveauté concrète et pertinente, retourne `"envoyer": false` et `"items": []`.
5. Maximum 8 items (en plaçant d'abord `{AXE_CONCOURS}` puis `{AXE_STAGES_JOBS}`, puis les actus IA/Tech les plus impactantes).

FORMAT DE SORTIE OBLIGATOIRE :
Réponds UNIQUEMENT avec un objet JSON valide (aucun texte autour) respectant exactement ce schéma :
```json
{{
  "envoyer": true,
  "items": [
    {{
      "axe": "{AXE_CONCOURS}",
      "titre": "Hackathon IA & Innovation Bamako 2027",
      "resume": "Challenge ouvert aux étudiants en informatique et IA au Mali pour prototyper des solutions locales.",
      "organisateur": "Orange Digital Center Mali",
      "type_ou_dotation": "Dotation 2 000 000 FCFA + incubation",
      "date_limite": "15 janvier 2027",
      "sujet": "Hackathon IA Orange Digital Center Mali 2027",
      "url": "https://exemple.com/hackathon-mali",
      "source": "ODC Mali"
    }},
    {{
      "axe": "Écosystème Gemini & Google AI",
      "titre": "Sortie de Gemini 4 Helium dans AI Studio",
      "resume": "Nouveau modèle rapide avec niveau de thinking minimal et quotas mis à jour pour les développeurs.",
      "organisateur": "",
      "type_ou_dotation": "",
      "date_limite": "",
      "sujet": "Sortie de Gemini 4 Helium dans Google AI Studio",
      "url": "https://exemple.com/annonce-gemini-helium",
      "source": "Google AI Blog"
    }}
  ]
}}
```

RÈGLES STRICTES SUR LES CHAMPS JSON :
- `axe` : utilise EXACTEMENT `"{AXE_CONCOURS}"` pour tout concours/hackathon/challenge, EXACTEMENT `"{AXE_STAGES_JOBS}"` pour tout stage ou emploi junior IT à Bamako (ou remote accessible depuis le Mali), et l'un des autres axes du profil pour les actus IA/Tech/Académiques.
- Pour les axes `"{AXE_CONCOURS}"` et `"{AXE_STAGES_JOBS}"`, renseigne OBLIGATOIREMENT `organisateur` (organisateur/entreprise), `type_ou_dotation` (dotation ou type de poste si mentionné, sinon `""`) et `date_limite` (date limite de candidature si mentionnée, sinon `"Non précisée"`).
- `url` : une vraie URL propre commençant par `https://` ou `http://`, sans syntaxe Markdown (`[texte](url)` interdit).
- `sujet` : résumé court et factuel (12 mots max) de l'événement, utilisé comme mémoire anti-doublon pendant 7 jours.
- `titre`, `resume`, `organisateur`, `type_ou_dotation`, `date_limite` : texte brut propre (pas de Markdown `**` ni de balises HTML).
"""


def est_erreur_modele_retentable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (404, 429, 503):
        return True
    texte = str(exc).lower()
    return any(
        motif in texte
        for motif in (
            "404",
            "not_found",
            "not found",
            "429",
            "503",
            "resource_exhausted",
            "unavailable",
            "overloaded",
        )
    )


def extraire_sources_grounding(response: Any) -> list[dict[str, str]]:
    """Extrait et résout les vraies URLs/titres depuis grounding_metadata.grounding_chunks."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return []

    gm = getattr(candidates[0], "grounding_metadata", None)
    chunks = getattr(gm, "grounding_chunks", None) or []
    sources: list[dict[str, str]] = []
    deja_vues: set[str] = set()

    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if not web:
            continue
        uri_brute = str(getattr(web, "uri", "") or "").strip()
        titre = str(getattr(web, "title", "") or "").strip()
        domaine = str(getattr(web, "domain", "") or "").strip().lower()
        if not uri_brute:
            continue

        url_resolue = resoudre_url_grounding(uri_brute)
        if not url_resolue or url_resolue in deja_vues:
            continue
        deja_vues.add(url_resolue)
        sources.append(
            {
                "url": url_resolue,
                "titre": titre,
                "domaine": domaine or (urlsplit(url_resolue).hostname or "").lower(),
            }
        )

    return sources


def appeler_gemini(
    client: genai.Client,
    prompt: str,
    utiliser_google_search: bool,
) -> tuple[str, list[dict[str, str]], str]:
    """Appelle Gemini avec fallback sur 404/429/503. Ne force jamais response_mime_type avec google_search."""
    derniere_erreur: Exception | None = None

    for modele in MODELS_FALLBACK:
        try:
            config = (
                types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                )
                if utiliser_google_search
                else types.GenerateContentConfig()
            )
            response = client.models.generate_content(
                model=modele,
                contents=prompt,
                config=config,
            )
            texte = (response.text or "").strip()
            if not texte:
                raise RuntimeError(f"Réponse vide reçue du modèle {modele}.")

            grounding_sources = (
                extraire_sources_grounding(response) if utiliser_google_search else []
            )
            mode_txt = "avec Google Search Grounding" if utiliser_google_search else "sans Grounding"
            print(f"Analyse effectuée avec le modèle : {modele} ({mode_txt})")
            return texte, grounding_sources, modele
        except Exception as exc:
            if est_erreur_modele_retentable(exc):
                print(
                    f"Avertissement : {modele} indisponible/quota/introuvable (404/429/503), "
                    f"passage au modèle suivant ({exc})",
                    file=sys.stderr,
                )
                derniere_erreur = exc
                continue
            raise

    raise RuntimeError(
        f"Tous les modèles Gemini ont échoué (404/429/503) : {derniere_erreur}"
    ) from derniere_erreur


def extraire_json(texte: str) -> dict[str, Any]:
    """Extrait robustement un objet JSON depuis une réponse LLM (avec ou sans bloc ```json)."""
    contenu = (texte or "").strip()

    bloc = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", contenu, flags=re.DOTALL)
    if bloc:
        candidat = bloc.group(1)
    else:
        debut = contenu.find("{")
        fin = contenu.rfind("}")
        if debut == -1 or fin == -1 or fin <= debut:
            raise ValueError(
                f"Aucun objet JSON trouvé dans la réponse du modèle :\n{contenu[:500]}"
            )
        candidat = contenu[debut : fin + 1]

    try:
        resultat = json.loads(candidat)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"JSON mal formé renvoyé par le modèle : {exc}\nExtrait : {candidat[:500]}"
        ) from exc

    if not isinstance(resultat, dict):
        raise ValueError("La réponse JSON du modèle doit être un objet.")

    envoyer = bool(resultat.get("envoyer", False))
    items_bruts = resultat.get("items", [])
    if not isinstance(items_bruts, list):
        raise ValueError(f"Champ 'items' invalide (liste attendue) : {items_bruts!r}")

    items_propres: list[dict[str, str]] = []
    for it in items_bruts:
        if not isinstance(it, dict):
            continue
        items_propres.append(
            {
                "axe": str(it.get("axe", "Veille IA")).strip() or "Veille IA",
                "titre": str(it.get("titre", "")).strip(),
                "resume": str(it.get("resume", "")).strip(),
                "organisateur": str(it.get("organisateur", "")).strip(),
                "type_ou_dotation": str(it.get("type_ou_dotation", "")).strip(),
                "date_limite": str(it.get("date_limite", "")).strip(),
                "sujet": str(it.get("sujet", "")).strip(),
                "url": str(it.get("url", "")).strip(),
                "source": str(it.get("source", "")).strip(),
            }
        )

    return {
        "envoyer": envoyer and bool(items_propres),
        "items": items_propres,
    }


def _nettoyer_url_markdown(brute: str) -> str:
    """Extrait une URL propre même si un modèle glisse accidentellement [texte](url)."""
    texte = (brute or "").strip()
    m = re.search(r"\((https?://[^)\s]+)\)", texte)
    if m:
        return m.group(1)
    m2 = re.search(r"https?://[^\s<>\"']+", texte)
    return m2.group(0) if m2 else ""


def _associer_source_grounding(
    item: dict[str, str],
    grounding_sources: list[dict[str, str]],
) -> str:
    """Tente d'associer un item à une vraie URL résolue issue de grounding_chunks."""
    if not grounding_sources:
        return ""

    url_item = item.get("url", "")
    domaine_item = (urlsplit(url_item).hostname or "").lower() if url_item else ""
    source_min = item.get("source", "").lower()
    mots_titre = {
        m for m in re.findall(r"[a-z0-9]{4,}", item.get("titre", "").lower())
    }

    meilleur_score = 0
    meilleure_url = ""
    for src in grounding_sources:
        score = 0
        dom = src.get("domaine", "").lower()
        titre_src = src.get("titre", "").lower()
        if domaine_item and dom and (domaine_item == dom or dom.endswith("." + domaine_item)):
            score += 4
        if source_min and (source_min in dom or source_min in titre_src):
            score += 3
        if mots_titre:
            mots_src = set(re.findall(r"[a-z0-9]{4,}", f"{titre_src} {src['url'].lower()}"))
            score += len(mots_titre & mots_src)
        if score > meilleur_score:
            meilleur_score = score
            meilleure_url = src["url"]

    return meilleure_url if meilleur_score >= 2 else ""


def valider_et_filtrer_items(
    items: list[dict[str, str]],
    sources_locales: list[dict[str, str]],
    grounding_sources: list[dict[str, str]],
    urls_connues: set[str],
) -> list[dict[str, str]]:
    """Valide les URLs, résout les redirections grounding et bloque tout doublon d'URL."""
    urls_locales = {s["url"] for s in sources_locales if s.get("url")}
    urls_grounding = {s["url"] for s in grounding_sources if s.get("url")}
    urls_verifiees = urls_locales | urls_grounding

    deja_ajoutes: set[str] = set()
    valides: list[dict[str, str]] = []

    for item in items:
        titre = item.get("titre", "").strip()
        resume = item.get("resume", "").strip()
        if not titre or not resume:
            continue

        url_brute = _nettoyer_url_markdown(item.get("url", ""))
        if url_brute and est_url_redirection_grounding(url_brute):
            url_norm = resoudre_url_grounding(url_brute)
        else:
            url_norm = normaliser_url(url_brute)

        if grounding_sources and (not url_norm or url_norm not in urls_verifiees):
            url_chunk = _associer_source_grounding(item, grounding_sources)
            if url_chunk:
                url_norm = url_chunk

        if not url_norm:
            continue
        if not grounding_sources and urls_locales and url_norm not in urls_locales:
            continue
        if url_norm in urls_connues or url_norm in deja_ajoutes:
            continue

        deja_ajoutes.add(url_norm)
        domaine = (urlsplit(url_norm).hostname or "").removeprefix("www.")
        sujet = item.get("sujet", "").strip() or titre[:120]

        valides.append(
            {
                "axe": item.get("axe", "Veille IA").strip() or "Veille IA",
                "titre": titre,
                "resume": resume,
                "organisateur": item.get("organisateur", "").strip(),
                "type_ou_dotation": item.get("type_ou_dotation", "").strip(),
                "date_limite": item.get("date_limite", "").strip(),
                "sujet": sujet[:180],
                "url": url_norm,
                "source": item.get("source", "").strip() or domaine or "Source",
            }
        )

    return valides


def _normaliser_axe_prioritaire(axe: str) -> str:
    propre = (axe or "").strip()
    min_axe = propre.lower()
    if any(k in min_axe for k in ("concours", "hackathon", "challenge")):
        return AXE_CONCOURS
    if any(k in min_axe for k in ("stage", "emploi", "job")) and "campus" not in min_axe:
        return AXE_STAGES_JOBS
    return propre or "Veille IA"


def formater_message_telegram(items: list[dict[str, str]]) -> str:
    """Construit un HTML Telegram strictement valide, avec Concours & Stages/Jobs Bamako en tête."""
    groupes: dict[str, list[dict[str, str]]] = {}
    for item in items:
        axe_canon = _normaliser_axe_prioritaire(item["axe"])
        groupes.setdefault(axe_canon, []).append(item)

    axes_ordonnes: list[str] = []
    for axe_prio in (AXE_CONCOURS, AXE_STAGES_JOBS):
        if axe_prio in groupes:
            axes_ordonnes.append(axe_prio)
    for axe in groupes:
        if axe not in axes_ordonnes:
            axes_ordonnes.append(axe)

    lignes: list[str] = ["<b>📡 Veille IA &amp; Opportunités</b>"]
    for axe in axes_ordonnes:
        if axe == AXE_CONCOURS:
            lignes.append("\n🏆 <b>CONCOURS &amp; HACKATHONS</b>")
        elif axe == AXE_STAGES_JOBS:
            lignes.append("\n💼 <b>STAGES &amp; JOBS BAMAKO</b>")
        else:
            lignes.append(f"\n<b>▸ {html.escape(axe)}</b>")

        est_opportunite = axe in (AXE_CONCOURS, AXE_STAGES_JOBS)
        for it in groupes[axe]:
            titre_esc = html.escape(it["titre"])
            resume_esc = html.escape(it["resume"])
            source_esc = html.escape(it["source"])
            url_esc = html.escape(it["url"], quote=True)

            if est_opportunite:
                details: list[str] = []
                if it.get("organisateur"):
                    details.append(f"Organisateur : {html.escape(it['organisateur'])}")
                if it.get("type_ou_dotation"):
                    libelle = "Dotation" if axe == AXE_CONCOURS else "Poste"
                    details.append(f"{libelle} : {html.escape(it['type_ou_dotation'])}")
                date_lim = it.get("date_limite") or "Non précisée"
                details.append(f"<b>Date limite : {html.escape(date_lim)}</b>")
                bloc_details = " | ".join(details)
                lignes.append(
                    f'• <b>{titre_esc}</b> — {resume_esc}\n'
                    f'  {bloc_details} (<a href="{url_esc}">{source_esc}</a>)'
                )
            else:
                lignes.append(
                    f'• <b>{titre_esc}</b> — {resume_esc} '
                    f'(<a href="{url_esc}">{source_esc}</a>)'
                )

    return "\n".join(lignes)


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


def envoyer_telegram(message: str, silencieux: bool = False) -> None:
    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if not token or not chat_id:
        raise EnvironmentError(
            "Les variables d'environnement TELEGRAM_TOKEN et TELEGRAM_CHAT_ID sont requises."
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    def _poster(charge: dict[str, Any]) -> requests.Response:
        try:
            return requests.post(url, json=charge, timeout=30)
        except requests.RequestException as exc:
            code_statut = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f"HTTP {code_statut}" if code_statut is not None else type(exc).__name__
            raise RuntimeError(
                f"Erreur réseau/HTTP lors de l'envoi Telegram ({detail})."
            ) from None

    for morceau in decouper_message(message):
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": morceau,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
            "disable_notification": silencieux,
        }
        resp = _poster(payload)
        if resp.status_code == 400 and "can't parse entities" in resp.text.lower():
            print(
                "Avertissement : HTML Telegram invalide, nouvel envoi en texte brut.",
                file=sys.stderr,
            )
            payload.pop("parse_mode", None)
            resp = _poster(payload)

        if not resp.ok:
            raise RuntimeError(
                f"Erreur API Telegram (HTTP {resp.status_code})."
            )


def parser_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agent de veille autonome Telegram (RSS + Google News RSS + DDGS + Gemini)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exécute la collecte et l'analyse Gemini sans envoyer sur Telegram ni modifier historique.json.",
    )
    parser.add_argument(
        "--grounding",
        action="store_true",
        help="Active Google Search Grounding (désactivé par défaut pour éviter les erreurs 429 sur le tier gratuit).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parser_arguments(argv)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("La variable d'environnement GEMINI_API_KEY est requise.")

    maintenant = datetime.now(timezone.utc)
    date_jour = maintenant.strftime("%Y-%m-%d")

    profil = charger_profil()
    historique = charger_historique()
    urls_connues = extraire_urls_connues(historique)
    sujets_recents = extraire_sujets_recents(historique, maintenant=maintenant)

    resultats_rss = lire_flux_rss(urls_connues, maintenant)
    resultats_ddgs = rechercher_ddgs(urls_connues | {r["url"] for r in resultats_rss})
    sources_locales = resultats_rss + resultats_ddgs
    print(
        f"Collecte hybride (frais & inédits) : {len(resultats_rss)} RSS/Google News + "
        f"{len(resultats_ddgs)} DDGS = {len(sources_locales)} source(s)."
    )

    client = genai.Client(api_key=api_key)
    grounding_sources: list[dict[str, str]] = []
    modele_utilise = ""
    grounding_actif = False
    items_valides: list[dict[str, str]] = []
    reponse_texte = ""

    if args.grounding:
        prompt_grounding = construire_prompt(
            profil=profil,
            sujets_recents=sujets_recents,
            sources_collectees=sources_locales,
            utiliser_google_search=True,
            maintenant=maintenant,
        )
        try:
            reponse_texte, grounding_sources, modele_utilise = appeler_gemini(
                client, prompt_grounding, utiliser_google_search=True
            )
            grounding_actif = True
        except RuntimeError as exc:
            print(
                f"Avertissement : Google Search Grounding indisponible ({exc}). "
                "Bascule sur analyse Gemini sans Grounding.",
                file=sys.stderr,
            )

    if not reponse_texte and sources_locales:
        prompt_standard = construire_prompt(
            profil=profil,
            sujets_recents=sujets_recents,
            sources_collectees=sources_locales,
            utiliser_google_search=False,
            maintenant=maintenant,
        )
        reponse_texte, _, modele_utilise = appeler_gemini(
            client, prompt_standard, utiliser_google_search=False
        )

    if reponse_texte:
        resultat = extraire_json(reponse_texte)
        if resultat["envoyer"]:
            items_valides = valider_et_filtrer_items(
                items=resultat["items"],
                sources_locales=sources_locales,
                grounding_sources=grounding_sources,
                urls_connues=urls_connues,
            )

    if items_valides:
        message_final = formater_message_telegram(items_valides)
        silencieux = False
        nouvelles_entrees = [
            {
                "url": it["url"],
                "sujet": it["sujet"],
                "date": date_jour,
            }
            for it in items_valides
        ]
    else:
        message_final = MESSAGE_RAS
        silencieux = True
        nouvelles_entrees = []

    if args.dry_run:
        print("\n================ [DRY-RUN] ================")
        print(f"Modèle utilisé         : {modele_utilise or 'Aucun (aucune source fraîche)'}")
        print(f"Google Search Grounding: {'Actif' if grounding_actif else 'Désactivé'}")
        print(f"Grounding chunks résolus: {len(grounding_sources)}")
        print(f"disable_notification   : {silencieux}")
        print(f"Items retenus          : {len(items_valides)}")
        print("--------------- MESSAGE HTML --------------")
        print(message_final)
        print("--------- AJOUTS HISTORIQUE (SIMULÉ) ------")
        print(json.dumps(nouvelles_entrees, ensure_ascii=False, indent=2))
        print("===========================================")
        return

    envoyer_telegram(message_final, silencieux=silencieux)
    if silencieux:
        print("Message RAS envoyé silencieusement sur Telegram.")
    else:
        print(f"Notification Telegram envoyée ({len(items_valides)} nouveauté(s)).")
        historique.extend(nouvelles_entrees)
        sauvegarder_historique(historique)
        print("historique.json mis à jour.")


if __name__ == "__main__":
    main()
