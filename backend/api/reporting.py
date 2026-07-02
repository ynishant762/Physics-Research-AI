"""Analytics & Reporting API (Phase 27)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from reporting.generator import _report_history, get_report_generator
from reporting.types import ExportFormat, ReportConfig, ReportPeriod, ReportType

router = APIRouter()


class GenerateReportRequest(BaseModel):
    report_type: str
    period: str = "weekly"
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    format: str = "json"
    filters: Dict[str, Any] = Field(default_factory=dict)


class ExportReportRequest(BaseModel):
    report_type: str
    period: str = "weekly"
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    format: str = "csv"


def _parse_config(body: GenerateReportRequest) -> ReportConfig:
    try:
        rt = ReportType(body.report_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown report_type {body.report_type!r}")
    try:
        period = ReportPeriod(body.period)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown period {body.period!r}")
    try:
        fmt = ExportFormat(body.format)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown format {body.format!r}")
    return ReportConfig(
        report_type=rt,
        period=period,
        date_from=body.date_from,
        date_to=body.date_to,
        format=fmt,
        filters=body.filters,
    )


@router.get("/types")
async def list_report_types() -> Dict[str, Any]:
    return {
        "report_types": [t.value for t in ReportType],
        "periods": [p.value for p in ReportPeriod],
        "formats": [f.value for f in ExportFormat],
    }


@router.get("/schedules")
async def list_schedules() -> Dict[str, Any]:
    return {
        "schedules": [
            {"id": "daily", "description": "Last 24 hours"},
            {"id": "weekly", "description": "Last 7 days"},
            {"id": "monthly", "description": "Last 30 days"},
            {"id": "custom", "description": "Custom date range (provide date_from and date_to)"},
        ]
    }


@router.get("/history")
async def report_history() -> Dict[str, Any]:
    return {"history": _report_history[-20:], "total": len(_report_history)}


@router.post("/generate")
async def generate_report(body: GenerateReportRequest) -> Dict[str, Any]:
    config = _parse_config(body)
    return await get_report_generator().generate(config)


@router.post("/export")
async def export_report(body: ExportReportRequest) -> StreamingResponse:
    try:
        rt = ReportType(body.report_type)
        period = ReportPeriod(body.period)
        fmt = ExportFormat(body.format)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    config = ReportConfig(
        report_type=rt,
        period=period,
        date_from=body.date_from,
        date_to=body.date_to,
        format=fmt,
    )
    gen = get_report_generator()
    report_data = await gen.generate(config)

    if fmt == ExportFormat.CSV:
        content = gen.export_csv(report_data)
        media_type = "text/csv"
        filename = f"{rt.value}_{period.value}.csv"
    elif fmt == ExportFormat.MARKDOWN:
        content = gen.export_markdown(report_data)
        media_type = "text/markdown"
        filename = f"{rt.value}_{period.value}.md"
    else:
        content = gen.export_json(report_data)
        media_type = "application/json"
        filename = f"{rt.value}_{period.value}.json"

    return StreamingResponse(
        iter([content]),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
