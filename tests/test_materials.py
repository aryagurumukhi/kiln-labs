from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock

from mp_api.client.core.exceptions import MPRestError
from pymatgen.core import Element, Lattice, Structure
from requests import Response
from requests.exceptions import HTTPError

from kiln.materials import (
    MaterialSearchError,
    SearchCriteria,
    SearchValidationError,
    parse_element_symbols,
    rank_materials,
    search_materials,
)


class MaterialsServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.structure = Structure(
            Lattice.cubic(3.0),
            ["Fe", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
        )

    def test_parse_element_symbols_normalizes_and_deduplicates(self) -> None:
        self.assertEqual(parse_element_symbols(" ni, Fe,Ni "), ("Ni", "Fe"))

    def test_parse_element_symbols_rejects_unknown_symbols(self) -> None:
        with self.assertRaisesRegex(SearchValidationError, "Xx"):
            parse_element_symbols("Fe, Xx")

    def test_search_uses_supported_query_parameters_and_normalizes_properties(self) -> None:
        document = SimpleNamespace(
            material_id="mp-123",
            formula_pretty="FeO",
            elements=[Element("Fe"), Element("O")],
            band_gap=0.0,
            formation_energy_per_atom=-1.2,
            energy_above_hull=0.02,
            density=5.7,
            is_stable=True,
            is_metal=True,
            structure=self.structure,
            symmetry=SimpleNamespace(crystal_system="Cubic", symbol="Pm-3m"),
            cbm=None,
            vbm=None,
            efermi=1.2,
            volume=None,
            nsites=2,
        )
        search = Mock(return_value=[document])
        summary = SimpleNamespace(search=search)
        rester = SimpleNamespace(materials=SimpleNamespace(summary=summary))

        criteria = SearchCriteria(
            elements=("Fe", "O"),
            max_energy_above_hull=0.1,
            min_band_gap=0.0,
            max_band_gap=2.0,
            require_metal=True,
            limit=25,
        )
        fake_rester = MagicMock()
        fake_rester.__enter__.return_value = rester
        rester_factory = Mock(return_value=fake_rester)
        records = search_materials(
            criteria, "test-key", rester_factory=rester_factory
        )

        self.assertEqual(records[0].material_id, "mp-123")
        self.assertEqual(records[0].elements, ("Fe", "O"))
        self.assertIs(records[0].structure, self.structure)
        self.assertEqual(records[0].crystal_system, "Cubic")
        self.assertEqual(records[0].nsites, 2)
        search.assert_called_once()
        kwargs = search.call_args.kwargs
        self.assertEqual(kwargs["elements"], ["Fe", "O"])
        self.assertEqual(kwargs["energy_above_hull"], (0.0, 0.1))
        self.assertEqual(kwargs["band_gap"], (0.0, 2.0))
        self.assertEqual(kwargs["chunk_size"], 25)
        self.assertIn("structure", kwargs["fields"])
        rester_factory.assert_called_once_with(api_key="test-key")

    def test_search_rejects_unbounded_query(self) -> None:
        with self.assertRaises(SearchValidationError):
            search_materials(SearchCriteria(), "test-key")

    def test_rate_limit_error_is_actionable(self) -> None:
        response = Response()
        response.status_code = 429
        response.headers["Retry-After"] = "30"
        error = HTTPError("Too many requests", response=response)

        fake_rester = MagicMock()
        fake_rester.__enter__.side_effect = error

        with self.assertRaisesRegex(MaterialSearchError, "Retry after 30 seconds"):
            search_materials(
                SearchCriteria(elements=("Fe",)),
                "test-key",
                rester_factory=Mock(return_value=fake_rester),
            )

    def test_mp_client_errors_are_not_silenced(self) -> None:
        fake_rester = MagicMock()
        fake_rester.__enter__.side_effect = MPRestError("bad query")

        with self.assertRaisesRegex(MaterialSearchError, "rejected the search"):
            search_materials(
                SearchCriteria(elements=("Fe",)),
                "test-key",
                rester_factory=Mock(return_value=fake_rester),
            )

    def test_mp_wrapped_rate_limit_has_actionable_message(self) -> None:
        fake_rester = MagicMock()
        fake_rester.__enter__.side_effect = MPRestError(
            "REST query returned with error status code 429 on URL /summary"
        )

        with self.assertRaisesRegex(MaterialSearchError, "automatic client retries"):
            search_materials(
                SearchCriteria(elements=("Fe",)),
                "test-key",
                rester_factory=Mock(return_value=fake_rester),
            )

    def test_ranking_explains_database_evidence_without_performance_claims(self) -> None:
        criteria = SearchCriteria(
            elements=("Fe", "O"),
            max_energy_above_hull=0.1,
            min_band_gap=0.0,
            max_band_gap=2.0,
            application="Hydrogen production",
        )
        high_hull = self._record("mp-2", 0.3, 0.5)
        low_hull = self._record("mp-1", 0.02, 0.5)

        ranked = rank_materials([high_hull, low_hull], criteria)

        self.assertEqual([record.material_id for record in ranked], ["mp-1", "mp-2"])
        self.assertTrue(any("computed stability proxy" in line for line in ranked[0].explanations))
        self.assertFalse(any("catalytic activity" in line for line in ranked[0].explanations))

    def _record(self, material_id: str, hull: float, gap: float):
        from kiln.materials import MaterialRecord

        return MaterialRecord(
            material_id=material_id,
            formula="FeO",
            elements=("Fe", "O"),
            band_gap=gap,
            formation_energy_per_atom=-1.0,
            energy_above_hull=hull,
            density=5.0,
            is_stable=hull == 0,
            is_metal=False,
            structure=self.structure,
            crystal_system="Cubic",
            spacegroup="Pm-3m",
            cbm=None,
            vbm=None,
            efermi=None,
            volume=27.0,
            nsites=2,
        )


if __name__ == "__main__":
    unittest.main()
