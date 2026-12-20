"""Interactive three.js crystal viewer (glossy ball-and-stick, soft shadows).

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

THREE_URL = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
ORBIT_URL = "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"


KILN_METALS = ["#1F5A3B", "#2F7D55", "#4E9C6F"]
KILN_ANIONS = {"O": "#8CC7A2", "S": "#C9D8CE", "Se": "#C9D8CE", "N": "#7FB896", "F": "#E4EFE7", "Cl": "#D4E6DA", "Br": "#BFD3C6", "I": "#B2C7BA", "H": "#FFFFFF"}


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
    palette: str = "jmol",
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
    """Self-contained HTML: physically based materials, half-coloured bonds,
    a soft contact shadow and a thin unit cell on a quiet white stage."""
    payload = json.dumps(scene)
    return f"""
<div id="wrap" style="position:relative;width:100%;height:{height}px;border-radius:14px;overflow:hidden;background:radial-gradient(120% 90% at 50% 35%,#ffffff 0%,#f4f7f5 60%,#e9efeb 100%)">
  <canvas id="c" style="width:100%;height:100%;display:block;cursor:grab"></canvas>
  <div id="info" style="position:absolute;left:14px;bottom:12px;font:12.5px/1.45 Inter,system-ui,sans-serif;color:#17241c;background:rgba(255,255,255,.9);border:1px solid #e1e8e3;border-radius:8px;padding:6px 10px;pointer-events:none;opacity:0;transition:opacity .2s"></div>
  <div id="lbl" style="position:absolute;inset:0;pointer-events:none;font:11px Inter,system-ui,sans-serif;color:#17241c"></div>
  <div id="err" style="display:none;position:absolute;inset:0;color:#5b6a61;font:13px sans-serif;padding:20px">3D viewer could not load; the structure tables remain accurate.</div>
</div>
<script src="{THREE_URL}"></script>
<script src="{ORBIT_URL}"></script>
<script>
(function() {{
  const S = {payload};
  if (typeof THREE === 'undefined') {{ document.getElementById('err').style.display='block'; return; }}
  const wrap = document.getElementById('wrap'), canvas = document.getElementById('c');
  const renderer = new THREE.WebGLRenderer({{canvas, antialias:true, alpha:true}});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputEncoding = THREE.sRGBEncoding; renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const cam = new THREE.PerspectiveCamera(30, 1, .1, 500);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xcfd8d2, .85));
  const key = new THREE.DirectionalLight(0xffffff, 1.05); key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 6; scene.add(key);
  const fill = new THREE.DirectionalLight(0xf3f7ff, .35); scene.add(fill);
  const rim = new THREE.DirectionalLight(0xffffff, .3); scene.add(rim);
  const style = '{style}';
  const c = new THREE.Vector3(); S.atoms.forEach(a => c.add(new THREE.Vector3(a.x, a.y, a.z))); c.divideScalar(Math.max(S.atoms.length, 1));
  let rad = 1; S.atoms.forEach(a => rad = Math.max(rad, new THREE.Vector3(a.x, a.y, a.z).distanceTo(c)));
  const group = new THREE.Group(); scene.add(group);
  const mats = {{}};
  const mat = (col, op) => {{ const k = col + op; if (!mats[k]) mats[k] = new THREE.MeshPhysicalMaterial({{color: new THREE.Color(col).convertSRGBToLinear(), roughness: .32, metalness: 0, clearcoat: .7, clearcoatRoughness: .18, transparent: op < 1, opacity: op}}); return mats[k]; }};
  const sph = new THREE.SphereGeometry(1, 40, 28), cyl = new THREE.CylinderGeometry(1, 1, 1, 22, 1);
  const meshes = [];
  S.atoms.forEach((a, i) => {{
    const r = style === 'spacefill' ? a.r * 1.0 : style === 'stick' ? .16 : Math.max(.24, a.r * .42);
    const m = new THREE.Mesh(sph, mat(a.color, a.image ? .4 : 1)); m.scale.setScalar(r); m.position.set(a.x - c.x, a.y - c.y, a.z - c.z);
    m.castShadow = !a.image; m.userData.i = i; group.add(m); meshes.push(m);
  }});
  if (style !== 'spacefill') S.bonds.forEach(([i, j, d]) => {{
    const A = meshes[i].position, B = meshes[j].position, mid = A.clone().add(B).multiplyScalar(.5);
    [[A, mid, S.atoms[i]], [mid, B, S.atoms[j]]].forEach(([p, q, at]) => {{
      const len = p.distanceTo(q), m = new THREE.Mesh(cyl, mat(at.color, (S.atoms[i].image || S.atoms[j].image) ? .4 : 1));
      m.scale.set(.085, len, .085); m.position.copy(p).add(q).multiplyScalar(.5);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), q.clone().sub(p).normalize()); m.castShadow = true; group.add(m);
    }});
  }});
  if (S.cell.length) {{
    const pts = []; S.cell.forEach(e => {{ pts.push(new THREE.Vector3(e[0][0]-c.x, e[0][1]-c.y, e[0][2]-c.z), new THREE.Vector3(e[1][0]-c.x, e[1][1]-c.y, e[1][2]-c.z)); }});
    group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({{color: 0x7d8a82, transparent: true, opacity: .75}})));
  }}
  // soft contact shadow under the structure
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(rad * 8, rad * 8), new THREE.ShadowMaterial({{opacity: .16}}));
  ground.rotation.x = -Math.PI / 2; ground.position.y = -rad * 1.12; ground.receiveShadow = true; scene.add(ground);
  key.position.set(rad * 2.2, rad * 4.5, rad * 2.6); key.shadow.camera.left = key.shadow.camera.bottom = -rad * 2.5; key.shadow.camera.right = key.shadow.camera.top = rad * 2.5;
  fill.position.set(-rad * 3, rad, rad * 2); rim.position.set(0, rad * 2, -rad * 4);
  cam.position.set(rad * 3.5, rad * 2.2, rad * 4.8);
  const ctl = new THREE.OrbitControls(cam, canvas); ctl.enableDamping = true; ctl.enablePan = false; ctl.autoRotate = {str(spin).lower()}; ctl.autoRotateSpeed = 1.2;
  ctl.minDistance = rad * 1.6; ctl.maxDistance = rad * 8;
  function size() {{ const w = wrap.clientWidth, h = wrap.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }}
  new ResizeObserver(size).observe(wrap); size();
  const info = document.getElementById('info'), lbl = document.getElementById('lbl'), ray = new THREE.Raycaster(), mp = new THREE.Vector2(); let down = null;
  canvas.addEventListener('pointerdown', e => down = [e.clientX, e.clientY]);
  canvas.addEventListener('pointerup', e => {{
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const b = canvas.getBoundingClientRect(); mp.set((e.clientX - b.left) / b.width * 2 - 1, -(e.clientY - b.top) / b.height * 2 + 1); ray.setFromCamera(mp, cam);
    const hit = ray.intersectObjects(meshes)[0]; if (!hit) {{ info.style.opacity = 0; return; }}
    const a = S.atoms[hit.object.userData.i], nb = S.bonds.filter(x => x[0] === hit.object.userData.i || x[1] === hit.object.userData.i).map(x => S.atoms[x[0] === hit.object.userData.i ? x[1] : x[0]].elem + ' ' + x[2].toFixed(2) + ' Å');
    info.innerHTML = '<b>' + a.elem + '</b> · site ' + a.site + (a.image ? ' (periodic image)' : '') + '<br>frac (' + a.frac.map(v => v.toFixed(3)).join(', ') + ')' + (nb.length ? '<br>' + nb.slice(0, 6).join(' · ') : '');
    info.style.opacity = 1;
  }});
  const v = new THREE.Vector3();
  (function loop() {{
    ctl.update(); renderer.render(scene, cam);
    if ({str(labels).lower()}) {{ let h = ''; meshes.forEach((m, i) => {{ if (S.atoms[i].image) return; v.copy(m.position).project(cam); h += '<span style="position:absolute;left:' + ((v.x + 1) / 2 * wrap.clientWidth + 8) + 'px;top:' + ((1 - v.y) / 2 * wrap.clientHeight - 8) + 'px">' + S.atoms[i].elem + S.atoms[i].site + '</span>'; }}); lbl.innerHTML = h; }}
    requestAnimationFrame(loop);
  }})();
}})();
</script>
"""
