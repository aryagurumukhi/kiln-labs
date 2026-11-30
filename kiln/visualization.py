from __future__ import annotations

from colorsys import hsv_to_rgb
from itertools import product

import plotly.graph_objects as go
from pymatgen.core import Structure


_ELEMENT_COLORS = {
    "H": "#FFFFFF",
    "C": "#909090",
    "N": "#3050F8",
    "O": "#FF0D0D",
    "F": "#90E050",
    "P": "#FF8000",
    "S": "#FFFF30",
    "Cl": "#1FF01F",
    "Li": "#CC80FF",
    "Fe": "#E06633",
    "Co": "#F090A0",
    "Ni": "#50D050",
    "Cu": "#C88033",
    "Zn": "#7D80B0",
    "Ti": "#BFC2C7",
}


def build_structure_figure(structure: Structure) -> go.Figure:
    if not isinstance(structure, Structure):
        raise TypeError("A pymatgen Structure is required.")

    figure = go.Figure()
    symbols = sorted(
        {
            specie.symbol
            for site in structure
            for specie in site.species
        }
    )
    for symbol in symbols:
        coordinates: list[tuple[float, float, float]] = []
        hover_text: list[str] = []
        for site in structure:
            for specie, occupancy in site.species.items():
                if specie.symbol != symbol:
                    continue
                x, y, z = site.coords
                coordinates.append((float(x), float(y), float(z)))
                hover_text.append(
                    f"{symbol} · occupancy {occupancy:.2f}<br>"
                    f"x: {x:.3f} Å<br>y: {y:.3f} Å<br>z: {z:.3f} Å"
                )
        figure.add_trace(
            go.Scatter3d(
                x=[coord[0] for coord in coordinates],
                y=[coord[1] for coord in coordinates],
                z=[coord[2] for coord in coordinates],
                mode="markers",
                name=symbol,
                marker={
                    "size": 8,
                    "color": _element_color(symbol),
                    "opacity": 0.92,
                    "line": {"width": 0.5, "color": "#20242A"},
                },
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    lattice = structure.lattice.matrix
    corners = [
        tuple(float(value) for value in (i * lattice[0] + j * lattice[1] + k * lattice[2]))
        for i, j, k in product((0, 1), repeat=3)
    ]
    for start, first in enumerate(product((0, 1), repeat=3)):
        for end, second in enumerate(product((0, 1), repeat=3)):
            if end <= start or sum(a != b for a, b in zip(first, second)) != 1:
                continue
            figure.add_trace(
                go.Scatter3d(
                    x=[corners[start][0], corners[end][0]],
                    y=[corners[start][1], corners[end][1]],
                    z=[corners[start][2], corners[end][2]],
                    mode="lines",
                    line={"color": "#7F8B99", "width": 3},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    figure.update_layout(
        height=520,
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        scene={
            "aspectmode": "data",
            "xaxis_title": "x (Å)",
            "yaxis_title": "y (Å)",
            "zaxis_title": "z (Å)",
        },
        legend_title="Element",
    )
    return figure


def _element_color(symbol: str) -> str:
    if symbol in _ELEMENT_COLORS:
        return _ELEMENT_COLORS[symbol]
    from pymatgen.core import Element

    atomic_number = Element(symbol).Z
    red, green, blue = hsv_to_rgb((atomic_number * 0.61803398875) % 1, 0.62, 0.92)
    return f"#{round(red * 255):02X}{round(green * 255):02X}{round(blue * 255):02X}"
