"""Evaluation Framework API (Phase 16)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from evaluation.benchmark import BenchmarkCategory, BenchmarkRunner

router = APIRouter()
_runner = BenchmarkRunner()


class RunBenchmarkRequest(BaseModel):
    model: str = Field(..., min_length=1)
    categories: Optional[List[str]] = None
    max_items: int = Field(5, ge=1, le=50)


class CompareRequest(BaseModel):
    models: List[str] = Field(..., min_items=1)
    categories: Optional[List[str]] = None
    max_items: int = Field(5, ge=1, le=20)


@router.get("/categories")
async def list_categories() -> Dict[str, Any]:
    return {
        "categories": [c.value for c in BenchmarkCategory],
        "count": len(BenchmarkCategory),
    }


@router.get("/datasets")
async def list_datasets() -> Dict[str, Any]:
    result = {}
    for cat in BenchmarkCategory:
        try:
            items = _runner.get_dataset(cat)
            result[cat.value] = {"item_count": len(items), "difficulties": list({i.difficulty for i in items})}
        except Exception:
            result[cat.value] = {"error": "failed to load"}
    return {"datasets": result}


@router.get("/datasets/{category}")
async def get_dataset(category: str) -> Dict[str, Any]:
    try:
        cat = BenchmarkCategory(category)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown category {category!r}")
    items = _runner.get_dataset(cat)
    return {
        "category": category,
        "items": [
            {
                "item_id": i.item_id,
                "question": i.question,
                "expected_answer": i.expected_answer,
                "difficulty": i.difficulty,
                "tags": i.tags,
            }
            for i in items
        ],
        "total": len(items),
    }


@router.post("/run")
async def run_benchmarks(body: RunBenchmarkRequest) -> Dict[str, Any]:
    cats = None
    if body.categories:
        try:
            cats = [BenchmarkCategory(c) for c in body.categories]
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    reports = await _runner.run_all(
        model=body.model,
        categories=cats,
        max_items_per_category=body.max_items,
    )
    return {
        "model": body.model,
        "reports": {k: v.to_dict() for k, v in reports.items()},
        "overall_avg": (
            sum(v.avg_score for v in reports.values()) / len(reports)
            if reports else 0.0
        ),
    }


@router.post("/compare")
async def compare_models(body: CompareRequest) -> Dict[str, Any]:
    cats = None
    if body.categories:
        try:
            cats = [BenchmarkCategory(c) for c in body.categories]
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    all_reports: Dict[str, Dict] = {}
    for model in body.models:
        reports = await _runner.run_all(model=model, categories=cats, max_items_per_category=body.max_items)
        all_reports[model] = reports

    comparison = _runner.generate_comparison_report(all_reports)
    return comparison


@router.get("/reports")
async def list_reports() -> Dict[str, Any]:
    return {"message": "Reports are generated on-demand via POST /run", "reports": []}
