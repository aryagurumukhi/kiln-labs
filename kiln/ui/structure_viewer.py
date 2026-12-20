"""Interactive 3Dmol.js crystal viewer.

The scene is generated *from the pymatgen Structure*: every sphere is a real
site (or a flagged periodic image of one) at its Cartesian position from the
record's lattice and fractional coordinates; the cell is drawn from the
lattice vectors; bonds come from a covalent-radius criterion.  Clicking an
atom shows its element, site index, fractional and Cartesian coordinates.
"""

from __future__ import annotations

import json

from pymatgen.core import Structure

from kiln.science.structure import covalent_radius, display_atoms, display_bonds, lattice_corners

# Jmol CPK-derived palette (commonly used in crystallography viewers).
JMOL_COLORS = {
    "H": "#FFFFFF", "He": "#D9FFFF", "Li": "#CC80FF", "Be": "#C2FF00", "B": "#FFB5B5", "C": "#909090",
    "N": "#3050F8", "O": "#FF0D0D", "F": "#90E050", "Ne": "#B3E3F5", "Na": "#AB5CF2", "Mg": "#8AFF00",
    "Al": "#BFA6A6", "Si": "#F0C8A0", "P": "#FF8000", "S": "#FFFF30", "Cl": "#1FF01F", "Ar": "#80D1E3",
    "K": "#8F40D4", "Ca": "#3DFF00", "Sc": "#E6E6E6", "Ti": "#BFC2C7", "V": "#A6A6AB", "Cr": "#8A99C7",
    "Mn": "#9C7AC7", "Fe": "#E06633", "Co": "#F090A0", "Ni": "#50D050", "Cu": "#C88033", "Zn": "#7D80B0",
    "Ga": "#C28F8F", "Ge": "#668F8F", "As": "#BD80E3", "Se": "#FFA100", "Br": "#A62929", "Kr": "#5CB8D1",
    "Rb": "#702EB0", "Sr": "#00FF00", "Y": "#94FFFF", "Zr": "#94E0E0", "Nb": "#73C2C9", "Mo": "#54B5B5",
    "Tc": "#3B9E9E", "Ru": "#248F8F", "Rh": "#0A7D8C", "Pd": "#006985", "Ag": "#C0C0C0", "Cd": "#FFD98F",
    "In": "#A67573", "Sn": "#668080", "Sb": "#9E63B5", "Te": "#D47A00", "I": "#940094", "Xe": "#429EB0",
    "Cs": "#57178F", "Ba": "#00C900", "La": "#70D4FF", "Ce": "#FFFFC7", "Pr": "#D9FFC7", "Nd": "#C7FFC7",
    "Sm": "#8FFFC7", "Eu": "#61FFC7", "Gd": "#45FFC7", "Tb": "#30FFC7", "Dy": "#1FFFC7", "Ho": "#00FF9C",
    "Er": "#00E675", "Tm": "#00D452", "Yb": "#00BF38", "Lu": "#00AB24", "Hf": "#4DC2FF", "Ta": "#4DA6FF",
    "W": "#2194D6", "Re": "#267DAB", "Os": "#266696", "Ir": "#175487", "Pt": "#D0D0E0", "Au": "#FFD123",
    "Hg": "#B8B8D0", "Tl": "#A6544D", "Pb": "#575961", "Bi": "#9E4FB5", "Th": "#00BAFF", "U": "#008FFF",
}

THREEDMOL_URL = "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js"


KILN_METALS = ["#1F5A3B", "#2F7D55", "#4E9C6F"]
KILN_ANIONS = {"O": "#A8D5B8", "S": "#C9D8CE", "Se": "#C9D8CE", "N": "#7FB896", "F": "#E4EFE7", "Cl": "#D4E6DA", "Br": "#BFD3C6", "I": "#B2C7BA", "H": "#FFFFFF"}


def element_color(symbol: str, palette: str = "kiln") -> str:
    """Kiln palette: light greens for anions, dark greens for metals (cycled
    by atomic number so neighbouring metals differ). "jmol" gives standard CPK colours."""
    if palette == "jmol":
        return JMOL_COLORS.get(symbol, "#FF1493")
    if symbol in KILN_ANIONS:
        return KILN_ANIONS[symbol]
    from pymatgen.core import Element

    return KILN_METALS[Element(symbol).Z % 3]


def build_scene(
    structure: Structure,
    supercell: tuple[int, int, int] = (1, 1, 1),
    show_bonds: bool = True,
    show_cell: bool = True,
    boundary_images: bool = True,
    bond_scale: float = 1.15,
    palette: str = "kiln",
) -> dict:
    atoms = display_atoms(structure, supercell, boundary_images=boundary_images)
    bonds = display_bonds(atoms, scale=bond_scale) if show_bonds else []
    return {
        "atoms": [
            {
                "elem": a.element,
                "x": round(a.xyz[0], 4), "y": round(a.xyz[1], 4), "z": round(a.xyz[2], 4),
                "frac": [round(v, 4) for v in a.frac],
                "site": a.site_index,
                "image": a.image,
                "color": element_color(a.element, palette),
                "r": round(covalent_radius(a.element), 3),
            }
            for a in atoms
        ],
        "bonds": [[i, j, round(d, 3)] for i, j, d in bonds],
        "cell": [[list(map(lambda v: round(float(v), 4), p)), list(map(lambda v: round(float(v), 4), q))] for p, q in lattice_corners(structure, supercell)] if show_cell else [],
    }


def viewer_html(scene: dict, style: str = "ball-stick", labels: bool = False, height: int = 520, background: str = "#ffffff", spin: bool = False) -> str:
    payload = json.dumps(scene)
    return f"""
<div id="wrap" style="position:relative;width:100%;height:{height}px;border:1px solid #dce6df;border-radius:8px;overflow:hidden;background:{background}">
  <div id="viewer" style="width:100%;height:100%;position:relative"></div>
  <div id="info" style="position:absolute;left:10px;bottom:10px;font:12px/1.45 'JetBrains Mono',ui-monospace,monospace;color:#17241c;background:rgba(255,255,255,.92);border:1px solid #dce6df;border-radius:6px;padding:6px 9px;pointer-events:none;max-width:70%">Click an atom to inspect it</div>
  <div id="err" style="display:none;position:absolute;inset:0;color:#c0392b;font:13px sans-serif;padding:20px">3D viewer could not load (3Dmol.js unavailable). The structure tables below remain accurate.</div>
</div>
<script src="{THREEDMOL_URL}"></script>
<script>
(function() {{
  const scene = {payload};
  if (typeof $3Dmol === 'undefined') {{ document.getElementById('err').style.display='block'; return; }}
  const viewer = $3Dmol.createViewer(document.getElementById('viewer'), {{backgroundColor: '{background}', antialias: true}});
  const model = viewer.addModel();
  const atoms = scene.atoms.map((a, i) => ({{elem: a.elem, x: a.x, y: a.y, z: a.z, serial: i, bonds: [], bondOrder: [], properties: {{site: a.site, frac: a.frac, image: a.image}}}}));
  scene.bonds.forEach(b => {{ atoms[b[0]].bonds.push(b[1]); atoms[b[0]].bondOrder.push(1); atoms[b[1]].bonds.push(b[0]); atoms[b[1]].bondOrder.push(1); }});
  model.addAtoms(atoms);
  const style = '{style}';
  scene.atoms.forEach((a, i) => {{
    const sel = {{serial: i}};
    const op = a.image ? 0.55 : 1.0;
    if (style === 'spacefill') viewer.setStyle(sel, {{sphere: {{radius: a.r * 1.0, color: a.color, opacity: op}}}});
    else if (style === 'stick') viewer.setStyle(sel, {{stick: {{radius: 0.12, color: a.color, opacity: op}}, sphere: {{radius: 0.18, color: a.color, opacity: op}}}});
    else viewer.setStyle(sel, {{sphere: {{radius: Math.max(0.22, a.r * 0.42), color: a.color, opacity: op}}, stick: {{radius: 0.09, color: a.color, opacity: op}}}});
  }});
  scene.cell.forEach(e => viewer.addCylinder({{start: {{x:e[0][0],y:e[0][1],z:e[0][2]}}, end: {{x:e[1][0],y:e[1][1],z:e[1][2]}}, radius: 0.025, color: '#7a867e', fromCap: 1, toCap: 1}}));
  if ({str(labels).lower()}) {{
    scene.atoms.forEach((a) => {{ if (!a.image) viewer.addLabel(a.elem + a.site, {{position: {{x:a.x,y:a.y,z:a.z}}, fontSize: 10, fontColor: '#17241c', backgroundColor: '#ffffff', backgroundOpacity: 0.7, borderThickness: 0, inFront: true}}); }});
  }}
  const info = document.getElementById('info');
  viewer.setClickable({{}}, true, function(atom) {{
    const a = scene.atoms[atom.serial];
    const nb = scene.bonds.filter(b => b[0] === atom.serial || b[1] === atom.serial)
      .map(b => {{ const j = b[0] === atom.serial ? b[1] : b[0]; return scene.atoms[j].elem + ' ' + b[2].toFixed(3) + ' Å'; }});
    info.innerHTML = '<b style="color:' + a.color + '">' + a.elem + '</b> · site ' + a.site + (a.image ? ' (periodic image)' : '') +
      '<br>frac (' + a.frac.map(v => v.toFixed(4)).join(', ') + ')' +
      '<br>cart (' + [a.x, a.y, a.z].map(v => v.toFixed(3)).join(', ') + ') Å' +
      (nb.length ? '<br>' + nb.length + ' drawn bonds: ' + nb.slice(0, 8).join(' · ') : '');
  }});
  viewer.zoomTo();
  viewer.zoom(0.92);
  if ({str(spin).lower()}) viewer.spin('y', 0.4);
  viewer.render();
}})();
</script>
"""
