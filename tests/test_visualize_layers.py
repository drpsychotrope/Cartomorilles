"""Tests de la carte : couche d'observations liée aux espèces de taxon
Morchella (D49), blocs repliables du panneau (D53).

Exécution : .venv/Scripts/python.exe -m unittest tests.test_visualize_layers
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import folium  # noqa: E402

import config  # noqa: E402
import visualize  # noqa: E402


class ObservationSpecies(unittest.TestCase):
    def test_both_morels_listed_in_order(self) -> None:
        self.assertEqual(
            visualize.MorilleVisualizer.observation_species(
                ["esculenta", "elata", "edulis"],
            ),
            ["esculenta", "elata"],
        )

    def test_black_morel_alone(self) -> None:
        self.assertEqual(
            visualize.MorilleVisualizer.observation_species(["elata"]), ["elata"],
        )

    def test_porcini_alone_has_no_observation_layer(self) -> None:
        self.assertEqual(
            visualize.MorilleVisualizer.observation_species(["edulis"]), [],
        )


def _sidebar_page() -> str:
    """Page d'une carte réduite au panneau latéral : une espèce, un calque
    supplémentaire, une couche de diagnostic."""
    viz = object.__new__(visualize.MorilleVisualizer)
    viz.species_list = ["esculenta"]
    viz.primary_species = "esculenta"
    viz.models = {"esculenta": SimpleNamespace(
        class_thresholds=list(config.PROBABILITY_THRESHOLDS),
    )}
    viz.hotspots_by_species = {"esculenta": []}
    viz.default_hotspots_shown = 20
    viz._inat_observations = []
    viz._study_area = None
    viz._weather_days = []
    viz._bounds = [[45.0, 5.0], [45.1, 5.1]]
    viz._south, viz._north, viz._west, viz._east = 45.0, 45.1, 5.0, 5.1
    folium_map = folium.Map()
    viz._add_sidebar_ui(
        folium_map,
        data_uris_by_species={"esculenta": "data:,"},
        terrain_uri="data:,",
        basemaps=[],
        layer_vars={},
        diag_layers=[{"key": "urban", "label": "Exclu : urbain"}],
        hotspots={"esculenta": []},
        weather_html="",
        extra_layers=[{"key": "twi", "label": "Humidité du sol (TWI)"}],
        extra_uris={"twi": "data:,"},
    )
    return folium_map.get_root().render()


class CollapsibleBlocks(unittest.TestCase):
    """« Calques supplémentaires » et « Couches de diagnostic » sont des
    <details> repliés : leur titre doit garder le triangle qui montre qu'il
    s'ouvre. La CSS de Bootstrap 3 incluse dans la carte met `summary` en
    display: block, ce qui le masque (Chrome, Edge, Firefox)."""

    def test_both_blocks_are_collapsible(self) -> None:
        page = _sidebar_page()
        self.assertIn("<summary>Calques supplémentaires</summary>", page)
        self.assertIn("<summary>Couches de diagnostic</summary>", page)

    def test_summary_keeps_its_disclosure_marker(self) -> None:
        rules = re.findall(r"\.cs-diag summary\s*\{([^}]*)\}", _sidebar_page())
        self.assertTrue(
            any(re.search(r"display:\s*list-item", r) for r in rules),
            f"aucune règle .cs-diag summary en display: list-item : {rules}",
        )


if __name__ == "__main__":
    unittest.main()
