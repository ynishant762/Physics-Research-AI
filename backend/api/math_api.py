"""Mathematical Intelligence API — equation extraction, analysis, and symbolic computation."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

router = APIRouter()


# ── Request models ─────────────────────────────────────────────────────────────

class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000)
    max_equations: int = Field(50, ge=1, le=200)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000)
    title: str = ""
    max_equations: int = Field(50, ge=1, le=200)


class SimplifyRequest(BaseModel):
    latex: str = Field(..., min_length=1, max_length=2000)


class SolveRequest(BaseModel):
    equation: str = Field(..., min_length=1, max_length=2000,
                          description="LaTeX equation string, e.g. 'x^2 - 4 = 0'")
    variable: str = Field(..., min_length=1, max_length=20,
                          description="Symbol to solve for, e.g. 'x'")


class EquivalenceRequest(BaseModel):
    expr1: str = Field(..., min_length=1, max_length=2000)
    expr2: str = Field(..., min_length=1, max_length=2000)


class SimilarityRequest(BaseModel):
    query: str = Field(..., description="LaTeX expression to search for")
    candidates: List[str] = Field(..., max_length=100,
                                  description="List of LaTeX expressions to compare against")
    top_n: int = Field(5, ge=1, le=20)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/extract", summary="Extract equations from text")
async def extract_equations(req: ExtractRequest) -> Dict[str, Any]:
    """
    Extract all LaTeX equations from raw text (paper abstract, full text, etc.).

    Returns a list of equation objects, each with:
      latex, eq_type (inline/display/environment), env_name,
      classification, symbols, position.

    No LLM or SymPy required — pure regex extraction, < 5ms for typical abstracts.
    """
    from phys_math.extractor import EquationExtractor
    extractor = EquationExtractor()
    equations = extractor.extract(req.text, max_equations=req.max_equations)
    constants = extractor.find_constants(req.text)
    return {
        "count":     len(equations),
        "equations": [e.to_dict() for e in equations],
        "constants": constants,
    }


@router.post("/analyze", summary="Full mathematical analysis of paper text")
async def analyze_paper(req: AnalyzeRequest) -> Dict[str, Any]:
    """
    Comprehensive mathematical profile of a paper excerpt.

    Includes: equation count and density, classification breakdown
    (differential/integral/tensor/algebraic/…), unique symbols,
    detected physics constants, and a complexity score (0–1).

    Runs in < 20ms for typical abstracts. Symbolic engine status
    is reported but not used (analysis is extraction-only).
    """
    from phys_math.analyzer import get_analyzer
    analyzer = get_analyzer()
    return await analyzer.analyze_paper(
        req.text, title=req.title, max_equations=req.max_equations
    )


@router.post("/simplify", summary="Symbolically simplify a LaTeX expression")
async def simplify_expression(req: SimplifyRequest) -> Dict[str, Any]:
    """
    Simplify a LaTeX mathematical expression using SymPy.

    Returns the simplified LaTeX form plus an equivalence confirmation.
    Requires sympy + antlr4-python3-runtime; returns an error dict otherwise.

    Timeout: 10 seconds.
    """
    from phys_math.symbolic import SymbolicEngine
    engine = SymbolicEngine()
    result = await engine.simplify(req.latex)
    if "error" in result and result["error"] == "sympy not installed":
        raise HTTPException(status_code=501, detail=result)
    return result


@router.post("/solve", summary="Solve a LaTeX equation for a variable")
async def solve_equation(req: SolveRequest) -> Dict[str, Any]:
    """
    Solve a LaTeX equation symbolically for the given variable.

    Example: `{"equation": "x^2 - 4 = 0", "variable": "x"}`
    Returns: `{"solutions": ["2", "-2"], "count": 2}`

    Timeout: 10 seconds.
    """
    from phys_math.symbolic import SymbolicEngine
    engine = SymbolicEngine()
    result = await engine.solve(req.equation, req.variable)
    if "error" in result and result["error"] == "sympy not installed":
        raise HTTPException(status_code=501, detail=result)
    return result


@router.post("/equivalent", summary="Check symbolic equivalence of two LaTeX expressions")
async def check_equivalence(req: EquivalenceRequest) -> Dict[str, Any]:
    """
    Determine whether two LaTeX expressions are symbolically equivalent.

    Returns `{equivalent: true/false, difference: "<latex>"}`.
    `difference` is the simplified form of (expr1 − expr2); "0" when equivalent.

    Timeout: 10 seconds.
    """
    from phys_math.symbolic import SymbolicEngine
    engine = SymbolicEngine()
    result = await engine.check_equivalent(req.expr1, req.expr2)
    if "error" in result and result["error"] == "sympy not installed":
        raise HTTPException(status_code=501, detail=result)
    return result


@router.post("/similar", summary="Find structurally similar equations")
async def find_similar_equations(req: SimilarityRequest) -> Dict[str, Any]:
    """
    Rank a list of candidate LaTeX expressions by structural similarity to the query.

    Uses Jaccard token overlap on LaTeX tokens (commands, operators, variable names).
    No SymPy required — runs in O(candidates) with < 1ms per candidate.
    """
    from phys_math.extractor import EquationExtractor, Equation
    from phys_math.analyzer import get_analyzer

    extractor = EquationExtractor()
    # Wrap candidates as minimal Equation objects for the similarity method
    candidate_equations = [
        Equation(
            latex=latex,
            eq_type="unknown",
            env_name=None,
            classification=extractor._classify(latex),
            symbols=extractor._extract_symbols(latex),
            position=i,
        )
        for i, latex in enumerate(req.candidates)
    ]

    analyzer = get_analyzer()
    results = await analyzer.find_similar(req.query, candidate_equations, top_n=req.top_n)
    return {"query": req.query, "results": results}


@router.post("/expand", summary="Expand a LaTeX expression")
async def expand_expression(req: SimplifyRequest) -> Dict[str, Any]:
    """Expand (distribute) a LaTeX expression using SymPy. Timeout: 10 seconds."""
    from phys_math.symbolic import SymbolicEngine
    return await SymbolicEngine().expand(req.latex)


@router.post("/factor", summary="Factor a LaTeX expression")
async def factor_expression(req: SimplifyRequest) -> Dict[str, Any]:
    """Factor a LaTeX expression into irreducible factors. Timeout: 10 seconds."""
    from phys_math.symbolic import SymbolicEngine
    return await SymbolicEngine().factor(req.latex)


@router.post("/symbols", summary="Extract free symbols from a LaTeX expression")
async def extract_symbols(req: SimplifyRequest) -> Dict[str, Any]:
    """Return all free (unbound) symbols in a LaTeX expression via SymPy."""
    from phys_math.symbolic import SymbolicEngine
    return await SymbolicEngine().free_symbols(req.latex)


@router.get("/constants", summary="Physics constants reference table")
async def get_constants() -> Dict[str, Any]:
    """
    Return the full table of physics constants that the extractor recognises.

    Each entry maps a LaTeX representation to its canonical physical name.
    """
    from phys_math.extractor import PHYSICS_CONSTANTS
    return {"constants": PHYSICS_CONSTANTS, "count": len(PHYSICS_CONSTANTS)}


@router.get("/engine/status", summary="SymPy engine availability")
async def engine_status() -> Dict[str, Any]:
    """Report which symbolic computation capabilities are available."""
    from phys_math.symbolic import SymbolicEngine
    return SymbolicEngine().status()


# Vision models that support image input in Ollama
_VISION_MODELS = ["llava", "bakllava", "llama3.2-vision", "minicpm-v", "moondream", "llava-phi3"]


@router.post("/extract-from-image", summary="Extract equations from an image")
async def extract_equations_from_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Extract mathematical equations from an uploaded image using a vision-capable
    Ollama model (llava, llama3.2-vision, etc.).

    Returns extracted equations in LaTeX format.
    If no vision model is available, returns instructions for installing one.
    """
    import base64, os
    import httpx

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=422, detail="Uploaded file must be an image (PNG, JPEG, …)")

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:  # 10 MB limit
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")

    b64 = base64.b64encode(content).decode()
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    async with httpx.AsyncClient(timeout=120.0) as client:
        # Discover available models
        try:
            r = await client.get(f"{ollama_url}/api/tags")
            available = [m["name"] for m in r.json().get("models", [])]
        except Exception:
            available = []

        vision_model = None
        for vm in _VISION_MODELS:
            match = next((a for a in available if vm in a.lower()), None)
            if match:
                vision_model = match
                break

        if not vision_model:
            return {
                "success": False,
                "equations": [],
                "count": 0,
                "error": (
                    "No vision model found in Ollama. "
                    "Install one with: ollama pull llava"
                ),
                "available_models": available,
            }

        prompt = (
            "You are a physics equation extractor. "
            "Look at this image and extract ALL mathematical equations, formulas, and expressions you see. "
            "List each one on a separate line in LaTeX notation. "
            "Output ONLY the equations — no explanations, no numbering, no extra text. "
            "Example output:\n"
            "E = mc^{2}\n"
            "F = ma\n"
            "\\nabla \\cdot \\mathbf{E} = \\frac{\\rho}{\\varepsilon_0}"
        )

        payload = {
            "model": vision_model,
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
            "stream": False,
            "options": {"temperature": 0.1},
        }

        try:
            r = await client.post(f"{ollama_url}/api/chat", json=payload)
            r.raise_for_status()
            raw_text = r.json()["message"]["content"].strip()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Vision model error: {exc}")

    # Parse lines into equation objects
    equations = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip common list prefixes
        for prefix in ("- ", "* ", "• "):
            if line.startswith(prefix):
                line = line[len(prefix):]
        if line:
            equations.append({"latex": line, "eq_type": "display", "classification": "unknown"})

    return {
        "success": True,
        "model_used": vision_model,
        "equations": equations,
        "count": len(equations),
        "raw_response": raw_text,
    }
