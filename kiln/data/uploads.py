"""Parse user-supplied candidate sets (e.g. the output of a generative model).

Supported inputs:

* CIF files (single or multi-block), POSCAR/CONTCAR, extended XYZ (via ASE)
* ZIP archives of the above
* CSV with a ``formula`` column (structure-free candidates) and optional
  ``id`` column

Uploaded candidates carry **no** database properties.  Any property they gain
later comes from Kiln's ML models or calculations and is labelled as such.
"""

from __future__ import annotations

import csv
import io
import warnings
import zipfile
from dataclasses import dataclass

from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifParser

from kiln.core.material import Material, ValidationIssue, make_material

SOURCE = "upload"
MAX_CANDIDATES = 20000


@dataclass
class ParseReport:
    materials: list[Material]
    errors: list[str]


def _from_structure(structure: Structure, ident: str) -> Material:
    return make_material(source=SOURCE, source_id=ident, composition=structure.composition, structure=structure, tags=("uploaded",))


def parse_cif_text(text: str, name: str) -> tuple[list[Material], list[str]]:
    errors: list[str] = []
    out: list[Material] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parser = CifParser.from_str(text)
            structures = parser.parse_structures(primitive=False)
        except Exception as error:  # pymatgen raises many error types for bad CIFs
            return [], [f"{name}: could not parse CIF ({type(error).__name__}: {str(error)[:120]})"]
    stem = name.rsplit(".", 1)[0]
    for i, s in enumerate(structures):
        out.append(_from_structure(s, stem if len(structures) == 1 else f"{stem}-{i + 1}"))
    return out, errors


def parse_structure_file(data: bytes, name: str) -> tuple[list[Material], list[str]]:
    lower = name.lower()
    text = data.decode("utf-8", errors="replace")
    if lower.endswith(".cif"):
        return parse_cif_text(text, name)
    if lower.endswith((".vasp", ".poscar")) or "poscar" in lower or "contcar" in lower:
        try:
            return [_from_structure(Structure.from_str(text, fmt="poscar"), name.rsplit(".", 1)[0])], []
        except Exception as error:
            return [], [f"{name}: could not parse POSCAR ({type(error).__name__})"]
    if lower.endswith((".xyz", ".extxyz")):
        try:
            from ase.io import read
            from pymatgen.io.ase import AseAtomsAdaptor

            frames = read(io.StringIO(text), index=":", format="extxyz")
            out = []
            for i, atoms in enumerate(frames):
                if not atoms.pbc.any():
                    return [], [f"{name}: frame {i} is non-periodic; Kiln screens crystalline solids."]
                out.append(_from_structure(AseAtomsAdaptor.get_structure(atoms), f"{name.rsplit('.', 1)[0]}-{i + 1}"))
            return out, []
        except Exception as error:
            return [], [f"{name}: could not parse extended XYZ ({type(error).__name__})"]
    if lower.endswith(".csv"):
        return parse_formula_csv(text, name)
    return [], [f"{name}: unsupported file type."]


def parse_formula_csv(text: str, name: str = "candidates.csv") -> tuple[list[Material], list[str]]:
    reader = csv.DictReader(io.StringIO(text))
    fields = {f.lower().strip(): f for f in (reader.fieldnames or [])}
    if "formula" not in fields:
        return [], [f"{name}: CSV needs a 'formula' column."]
    out: list[Material] = []
    errors: list[str] = []
    for i, row in enumerate(reader, start=1):
        formula = (row.get(fields["formula"]) or "").strip()
        ident = (row.get(fields.get("id", ""), "") or "").strip() or f"row-{i}"
        if not formula:
            continue
        try:
            comp = Composition(formula)
            if comp.num_atoms <= 0:
                raise ValueError("empty composition")
        except Exception:
            errors.append(f"{name} row {i}: invalid formula {formula!r}.")
            continue
        out.append(
            make_material(source=SOURCE, source_id=ident, composition=comp, tags=("uploaded", "formula-only")).with_issues(
                [ValidationIssue("info", "no_structure", "Formula-only candidate: structure-based models and stability calculations are unavailable.")]
            )
        )
    return out, errors


def parse_uploads(files: list[tuple[str, bytes]]) -> ParseReport:
    materials: list[Material] = []
    errors: list[str] = []
    for name, data in files:
        if name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    for info in archive.infolist():
                        if info.is_dir() or info.filename.startswith("__MACOSX"):
                            continue
                        if info.file_size > 20_000_000:
                            errors.append(f"{info.filename}: skipped (file larger than 20 MB).")
                            continue
                        m, e = parse_structure_file(archive.read(info), info.filename.rsplit("/", 1)[-1])
                        materials.extend(m)
                        errors.extend(e)
            except zipfile.BadZipFile:
                errors.append(f"{name}: not a valid ZIP archive.")
        else:
            m, e = parse_structure_file(data, name)
            materials.extend(m)
            errors.extend(e)
        if len(materials) > MAX_CANDIDATES:
            errors.append(f"Candidate limit reached; only the first {MAX_CANDIDATES} were kept.")
            materials = materials[:MAX_CANDIDATES]
            break
    # Ensure unique IDs.
    seen: dict[str, int] = {}
    unique: list[Material] = []
    from dataclasses import replace

    for m in materials:
        count = seen.get(m.source_id, 0)
        seen[m.source_id] = count + 1
        unique.append(m if count == 0 else replace(m, source_id=f"{m.source_id}~{count + 1}"))
    return ParseReport(unique, errors)
