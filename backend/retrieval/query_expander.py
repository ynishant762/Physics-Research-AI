"""Physics-aware query expansion — acronym unfolding and synonym injection."""

import re
from typing import List

_ACRONYMS = {
    "qm": "quantum mechanics",
    "qft": "quantum field theory",
    "qed": "quantum electrodynamics",
    "qcd": "quantum chromodynamics",
    "em": "electromagnetic",
    "bh": "black hole",
    "gr": "general relativity",
    "sr": "special relativity",
    "dm": "dark matter",
    "de": "dark energy",
    "cmb": "cosmic microwave background",
    "lhc": "large hadron collider",
    "bec": "bose einstein condensate",
    "bcs": "bardeen cooper schrieffer",
    "sm": "standard model",
    "ssb": "spontaneous symmetry breaking",
    "rg": "renormalization group",
    "ads": "anti de sitter",
    "cft": "conformal field theory",
    "susy": "supersymmetry",
    "eft": "effective field theory",
    "vev": "vacuum expectation value",
    "ope": "operator product expansion",
    "tqft": "topological quantum field theory",
    "mhd": "magnetohydrodynamics",
    "nmr": "nuclear magnetic resonance",
    "epr": "einstein podolsky rosen",
    "gw": "gravitational wave",
    "bbn": "big bang nucleosynthesis",
    "wmap": "wilkinson microwave anisotropy probe",
    "sdss": "sloan digital sky survey",
    "ligo": "laser interferometer gravitational wave observatory",
}

_SYNONYMS: dict = {
    "quantum": ["quantum", "quantized", "quanta"],
    "gravity": ["gravity", "gravitation", "gravitational"],
    "wave": ["wave", "wavefunction", "wave equation"],
    "particle": ["particle", "quasiparticle", "elementary particle"],
    "field": ["field", "gauge field", "quantum field"],
    "spin": ["spin", "spinor", "magnetic moment"],
    "photon": ["photon", "light quantum", "electromagnetic radiation"],
    "electron": ["electron", "lepton", "charge carrier"],
    "magnetic": ["magnetic", "magnetism", "magneto"],
    "electric": ["electric", "electrostatic", "electromagnetic"],
    "plasma": ["plasma", "ionized gas", "magnetoplasma"],
    "superconductor": ["superconductor", "superconducting", "superconductivity"],
    "laser": ["laser", "stimulated emission", "coherent light"],
    "condensate": ["condensate", "condensation", "bose-einstein"],
    "simulation": ["simulation", "numerical model", "computational"],
    "entropy": ["entropy", "thermodynamic entropy", "information entropy"],
    "symmetry": ["symmetry", "symmetry breaking", "invariance"],
    "topology": ["topology", "topological", "topological invariant"],
    "scattering": ["scattering", "cross section", "scattering amplitude"],
    "renormalization": ["renormalization", "regularization", "renormalization group"],
}


def expand(query: str, max_synonym_terms: int = 3) -> str:
    """
    Return an expanded query string.

    Steps:
      1. Unfold any physics acronyms found in the query.
      2. Append synonym variants for up to `max_synonym_terms` core terms.

    The original query always appears first so the BM25 scorer weights exact
    matches before synonyms.
    """
    parts: List[str] = [query]
    words = query.lower().split()

    # Unfold acronyms
    for word in words:
        clean = re.sub(r"[^a-z0-9]", "", word)
        if clean in _ACRONYMS:
            parts.append(_ACRONYMS[clean])

    # Add synonym variants
    added = 0
    for word in words:
        if added >= max_synonym_terms:
            break
        clean = re.sub(r"[^a-z]", "", word)
        if clean in _SYNONYMS:
            extras = [s for s in _SYNONYMS[clean] if s.lower() != clean][:2]
            parts.extend(extras)
            added += 1

    # Deduplicate while preserving order
    seen: set = set()
    unique: List[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    return " ".join(unique)
