#!/usr/bin/env python3
"""Script de diagnostic & test bout-en-bout pour agent-veille (clé AQ. / AIza)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from google import genai
from google.genai import types

CANDIDATS_MODELES = [
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-3-flash",
    "gemini-2.5-flash",
]


def creer_client(api_key: str, force_vertex: bool | None = None) -> tuple[genai.Client, str]:
    use_vertex = api_key.startswith("AQ.") if force_vertex is None else force_vertex
    if use_vertex:
        return genai.Client(vertexai=True, api_key=api_key), "Vertex AI Express (vertexai=True)"
    return genai.Client(api_key=api_key), "Gemini Developer API (AI Studio)"


def lister_modeles(client: genai.Client) -> None:
    print("\n--- 1. Liste des modèles exposés par la clé ---")
    try:
        noms = [
            m.name
            for m in client.models.list()
            if getattr(m, "name", None) and "gemini" in m.name.lower()
        ]
        if noms:
            for n in noms[:20]:
                print(f"  • {n}")
        else:
            print("  (Liste vide — normal sur certains comptes Vertex Express, on passe au probe direct.)")
    except Exception as exc:
        print(f"  (models.list() non supporté sur ce mode : {exc})")


def tester_modeles(client: genai.Client) -> str | None:
    print("\n--- 2. Test direct des modèles candidats ---")
    premier_ok: str | None = None
    for modele in CANDIDATS_MODELES:
        try:
            resp = client.models.generate_content(
                model=modele,
                contents="Réponds uniquement par: OK",
                config=types.GenerateContentConfig(temperature=0.0),
            )
            texte = (resp.text or "").strip().splitlines()[0]
            print(f"  ✅ {modele} -> {texte}")
            if premier_ok is None:
                premier_ok = modele
        except Exception as exc:
            msg = str(exc).splitlines()[0][:140]
            print(f"  ❌ {modele} -> {msg}")
    return premier_ok


def tester_grounding(client: genai.Client, modele: str) -> None:
    print(f"\n--- 3. Test Google Search Grounding ({modele}) ---")
    try:
        resp = client.models.generate_content(
            model=modele,
            contents="Cite 1 actualité IA ou Google Gemini sortie dans les dernières 24 heures en 1 phrase.",
            config=types.GenerateContentConfig(
                temperature=0.2,
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )
        print(f"  ✅ Réponse : {(resp.text or '').strip()[:250]}")

        chunks = []
        if resp.candidates:
            meta = getattr(resp.candidates[0], "grounding_metadata", None)
            chunks = getattr(meta, "grounding_chunks", None) or []
        print(f"  🔗 Sources grounding récupérées : {len(chunks)}")
        for ch in chunks[:3]:
            web = getattr(ch, "web", None)
            if web:
                print(f"     - {getattr(web, 'title', '')} | {getattr(web, 'uri', '')}")
    except Exception as exc:
        print(f"  ❌ Grounding en échec : {exc}")


def lancer_dry_run(env: dict[str, str]) -> None:
    print("\n--- 4. Test --dry-run du bot principal ---")
    racine = Path(__file__).resolve().parent
    scripts = [
        p for p in sorted(racine.glob("*.py"))
        if p.name != Path(__file__).name
    ]
    if not scripts:
        print("  ⚠️ Aucun autre script .py trouvé dans ce dossier.")
        return

    cible = scripts[0]
    print(f"  ▶️ Exécution : python3 {cible.name} --dry-run\n")
    proc = subprocess.run(
        [sys.executable, str(cible), "--dry-run"],
        env=env,
        check=False,
    )
    print(f"\n  Code de sortie dry-run : {proc.returncode}")


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("❌ Exporte d'abord GEMINI_API_KEY dans ton terminal.", file=sys.stderr)
        sys.exit(1)

    client, mode = creer_client(api_key)
    print(f"🔑 Clé détectée ({api_key[:6]}...) -> Mode : {mode}")

    lister_modeles(client)
    modele_ok = tester_modeles(client)

    # Si aucun modèle ne répond en mode auto, on tente l'autre endpoint au cas où
    if not modele_ok:
        print("\n⚠️ Aucun modèle OK dans ce mode, tentative sur l'autre endpoint...")
        client, mode = creer_client(api_key, force_vertex=not api_key.startswith("AQ."))
        print(f"🔄 Bascule -> Mode : {mode}")
        modele_ok = tester_modeles(client)

    if not modele_ok:
        print("\n❌ Échec sur tous les modèles. Vérifie la clé ou la facturation/quota Vertex Express.")
        sys.exit(1)

    tester_grounding(client, modele_ok)

    env = os.environ.copy()
    env["GEMINI_API_KEY"] = api_key
    lancer_dry_run(env)


if __name__ == "__main__":
    main()
