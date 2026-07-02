"""OCR extraction benchmark — field extraction accuracy from paper-like text."""

from typing import Dict, List

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult


def _field_score(response: str, expected_fields: Dict[str, str]) -> float:
    """Score fraction of expected fields correctly extracted (substring match)."""
    if not expected_fields:
        return 1.0
    lower = response.lower()
    hits = 0
    for field, value in expected_fields.items():
        if value.lower() in lower:
            hits += 1
    return hits / len(expected_fields)


class OcrExtractionBenchmark(BenchmarkBase):
    name = "OCR Extraction"
    description = "Extract structured fields from paper-like text. Scored by field extraction accuracy."
    category = "ocr_extraction"

    _CASES = [
        BenchmarkCase(
            id="ocr_001",
            prompt=(
                "Extract the title, authors, year, and journal from this paper header:\n\n"
                "Quantum Entanglement in Bose-Einstein Condensates\n"
                "J. Smith, A. Kumar, L. Chen\n"
                "Physical Review Letters, Vol. 127, 2021\n\n"
                "Respond with: Title: ... | Authors: ... | Year: ... | Journal: ..."
            ),
            expected={"title": "quantum entanglement", "year": "2021", "journal": "physical review"},
            metadata={"fields": ["title", "authors", "year", "journal"]},
        ),
        BenchmarkCase(
            id="ocr_002",
            prompt=(
                "Extract the equation variables from this physics equation description:\n\n"
                "The Schrödinger equation is written as: iℏ ∂ψ/∂t = Ĥψ\n"
                "where ℏ is the reduced Planck constant, ψ is the wave function,\n"
                "t is time, and Ĥ is the Hamiltonian operator.\n\n"
                "List each variable and its meaning."
            ),
            expected={"planck": "planck", "wave function": "wave function", "hamiltonian": "hamiltonian", "time": "time"},
            metadata={"fields": ["variables", "meanings"]},
        ),
        BenchmarkCase(
            id="ocr_003",
            prompt=(
                "Extract the abstract's main claim from this text:\n\n"
                "Abstract: We present measurements of the Hubble constant using Type Ia supernovae "
                "as standard candles. Our analysis of 42 SNe Ia yields H₀ = 73.2 ± 1.3 km/s/Mpc, "
                "consistent with the local distance ladder and in tension with CMB-derived values.\n\n"
                "What is the main quantitative finding?"
            ),
            expected={"73.2": "73.2", "hubble": "hubble", "supernovae": "supernovae"},
            metadata={"fields": ["main_claim"]},
        ),
        BenchmarkCase(
            id="ocr_004",
            prompt=(
                "Extract the experimental parameters from this methods section:\n\n"
                "Samples were cooled to 4.2 K using liquid helium. "
                "A magnetic field of 12 Tesla was applied perpendicular to the sample surface. "
                "Resistance was measured using a four-probe technique at 1 kHz AC frequency.\n\n"
                "List: temperature, magnetic field, frequency."
            ),
            expected={"4.2": "4.2", "12 tesla": "12 tesla", "1 khz": "1 khz"},
            metadata={"fields": ["temperature", "magnetic_field", "frequency"]},
        ),
        BenchmarkCase(
            id="ocr_005",
            prompt=(
                "Parse this results table and extract the peak efficiency value:\n\n"
                "Table 2: Solar Cell Performance Metrics\n"
                "Sample | Voc (V) | Jsc (mA/cm²) | FF (%) | PCE (%)\n"
                "A      | 0.71    | 22.3         | 78.2   | 12.4\n"
                "B      | 0.74    | 24.1         | 81.5   | 14.6\n"
                "C      | 0.76    | 25.8         | 83.1   | 16.3\n\n"
                "What is the peak power conversion efficiency (PCE) and which sample achieves it?"
            ),
            expected={"16.3": "16.3", "sample c": "sample c"},
            metadata={"fields": ["peak_pce", "best_sample"]},
        ),
        BenchmarkCase(
            id="ocr_006",
            prompt=(
                "Extract the DOI and funding source from this paper footer:\n\n"
                "DOI: 10.1103/PhysRevB.105.144201\n"
                "This work was supported by the National Science Foundation under Grant No. DMR-2018153\n"
                "and the Department of Energy, Office of Science.\n\n"
                "What is the DOI and who funded this research?"
            ),
            expected={"10.1103": "10.1103", "national science foundation": "national science foundation"},
            metadata={"fields": ["doi", "funding"]},
        ),
        BenchmarkCase(
            id="ocr_007",
            prompt=(
                "Extract the conclusion's key finding from this text:\n\n"
                "In conclusion, our measurements demonstrate that the critical temperature Tc "
                "of the novel cuprate compound reaches 138 K at ambient pressure, "
                "surpassing the previous record of 133 K for Hg-1223 and establishing "
                "a new benchmark for ambient-pressure superconductivity.\n\n"
                "What is the key quantitative result?"
            ),
            expected={"138 k": "138 k", "superconductivity": "superconductivity", "record": "record"},
            metadata={"fields": ["key_finding"]},
        ),
        BenchmarkCase(
            id="ocr_008",
            prompt=(
                "Extract the sample size and statistical significance from this text:\n\n"
                "The study analyzed 847 pulsar timing residuals from 45 pulsars over a 15-year baseline. "
                "A common-spectrum process was detected with statistical significance of 4.6σ, "
                "consistent with a gravitational wave background.\n\n"
                "What are the sample size, baseline, and significance?"
            ),
            expected={"847": "847", "45 pulsars": "45 pulsars", "4.6": "4.6"},
            metadata={"fields": ["sample_size", "baseline", "significance"]},
        ),
    ]

    def get_cases(self) -> List[BenchmarkCase]:
        return list(self._CASES)

    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        score = _field_score(response, case.expected)
        matched = {k: v for k, v in case.expected.items() if v.lower() in response.lower()}
        return CaseResult(
            case_id=case.id,
            score=score,
            raw_output=response,
            expected=case.expected,
            details={
                "matched_fields": list(matched.keys()),
                "total_fields": len(case.expected),
                "matched_count": len(matched),
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are a data extraction assistant. Extract structured information from "
            "scientific paper text accurately. Be precise with numbers, names, and units."
        )
