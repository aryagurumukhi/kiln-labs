from __future__ import annotations

import unittest

from pymatgen.core import Lattice, Structure

from kiln.research import interpret_research_request
from kiln.visualization import build_structure_figure


class ResearchInterpretationTests(unittest.TestCase):
    def test_interprets_example_without_claiming_abundance_is_database_data(self) -> None:
        result = interpret_research_request(
            "Find stable, earth-abundant catalysts for electrochemical hydrogen production."
        )

        self.assertEqual(result.detected_application, "Hydrogen production")
        self.assertEqual(result.max_energy_above_hull, 0.05)
        self.assertTrue(any("not Materials Project summary properties" in note for note in result.notes))

    def test_conductivity_uses_a_labeled_metallicity_proxy(self) -> None:
        result = interpret_research_request("Find electrically conductive materials")

        self.assertIs(result.require_metal, True)
        self.assertTrue(any("not measured electrical conductivity" in note for note in result.notes))


class StructureVisualizationTests(unittest.TestCase):
    def test_figure_contains_actual_sites_and_cell_edges(self) -> None:
        structure = Structure(
            Lattice.cubic(4.0),
            ["Fe", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
        )

        figure = build_structure_figure(structure)

        atom_traces = [trace for trace in figure.data if trace.mode == "markers"]
        cell_traces = [trace for trace in figure.data if trace.mode == "lines"]
        self.assertEqual(len(atom_traces), 2)
        self.assertTrue(all(len(trace.x) == 1 for trace in atom_traces))
        self.assertEqual(len(cell_traces), 12)
        self.assertAlmostEqual(atom_traces[0].x[0], structure[0].coords[0])


if __name__ == "__main__":
    unittest.main()
