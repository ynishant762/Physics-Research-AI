from evaluation.datasets.physics_qa import get_physics_qa_dataset, BenchmarkItem
from evaluation.datasets.differential_equations import get_diff_eq_dataset
from evaluation.datasets.literature_review import get_literature_dataset
from evaluation.datasets.retrieval import get_retrieval_dataset
from evaluation.datasets.hallucination import get_hallucination_dataset
from evaluation.datasets.citation_quality import get_citation_dataset
from evaluation.datasets.teaching import get_teaching_dataset
from evaluation.datasets.research_synthesis import get_research_synthesis_dataset
from evaluation.datasets.scientific_verification import get_scientific_verification_dataset
from evaluation.datasets.ocr import get_ocr_dataset

__all__ = [
    "BenchmarkItem",
    "get_physics_qa_dataset",
    "get_diff_eq_dataset",
    "get_literature_dataset",
    "get_retrieval_dataset",
    "get_hallucination_dataset",
    "get_citation_dataset",
    "get_teaching_dataset",
    "get_research_synthesis_dataset",
    "get_scientific_verification_dataset",
    "get_ocr_dataset",
]
