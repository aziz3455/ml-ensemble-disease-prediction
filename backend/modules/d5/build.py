"""Module d5 : les modèles du protocole B (15 méthodes du papier + 3 réseaux de neurones), voir liver_kit.py."""
from pathlib import Path

import liver_kit


def build_models(folder: Path):
    return liver_kit.build_models(folder)
