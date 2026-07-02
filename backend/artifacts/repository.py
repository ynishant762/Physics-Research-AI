"""In-memory artifact repository with version history (Phase 20)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger

from artifacts.types import ArtifactRecord, ArtifactType, ArtifactVersion


class ArtifactRepository:
    """
    Stores artifacts with full version history in memory.
    New content is always appended as a new version — old versions are immutable.
    """

    def __init__(self) -> None:
        self._store: Dict[str, ArtifactRecord] = {}

    async def create(
        self,
        artifact_type: ArtifactType,
        name: str,
        content: Any,
        description: str = "",
        metadata: Optional[Dict] = None,
        agent: str = "",
        tags: Optional[List[str]] = None,
        project_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> ArtifactRecord:
        record = ArtifactRecord(
            artifact_type=artifact_type,
            name=name,
            description=description,
            tags=tags or [],
            project_id=project_id,
            request_id=request_id,
        )
        version = ArtifactVersion(
            version=1,
            content=content,
            metadata=metadata or {},
            created_by=agent,
        )
        record.versions.append(version)
        self._store[record.artifact_id] = record
        logger.debug(f"[artifacts] Created {artifact_type} '{name}' id={record.artifact_id[:8]}")
        return record

    async def update(
        self,
        artifact_id: str,
        content: Any,
        metadata: Optional[Dict] = None,
        agent: str = "",
    ) -> ArtifactRecord:
        record = self._store.get(artifact_id)
        if record is None:
            raise KeyError(f"Artifact {artifact_id!r} not found")
        new_ver = len(record.versions) + 1
        version = ArtifactVersion(
            version=new_ver,
            content=content,
            metadata=metadata or {},
            created_by=agent,
        )
        record.versions.append(version)
        record.updated_at = datetime.now(timezone.utc).isoformat()
        logger.debug(f"[artifacts] Added version {new_ver} to {artifact_id[:8]}")
        return record

    async def get(self, artifact_id: str) -> Optional[ArtifactRecord]:
        return self._store.get(artifact_id)

    async def list(
        self,
        artifact_type: Optional[ArtifactType] = None,
        project_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        limit: int = 100,
    ) -> List[ArtifactRecord]:
        results = list(self._store.values())
        if artifact_type:
            results = [r for r in results if r.artifact_type == artifact_type]
        if project_id:
            results = [r for r in results if r.project_id == project_id]
        if tags:
            tag_set = set(tags)
            results = [r for r in results if tag_set.intersection(r.tags)]
        results.sort(key=lambda r: r.updated_at, reverse=True)
        return results[:limit]

    async def get_version(
        self, artifact_id: str, version: int
    ) -> Optional[ArtifactVersion]:
        record = self._store.get(artifact_id)
        if record is None:
            return None
        for v in record.versions:
            if v.version == version:
                return v
        return None

    async def delete(self, artifact_id: str) -> bool:
        if artifact_id in self._store:
            del self._store[artifact_id]
            return True
        return False

    def stats(self) -> Dict:
        total = len(self._store)
        by_type: Dict[str, int] = {}
        for r in self._store.values():
            key = r.artifact_type.value
            by_type[key] = by_type.get(key, 0) + 1
        return {
            "total_artifacts": total,
            "by_type": by_type,
            "total_versions": sum(len(r.versions) for r in self._store.values()),
        }


_repo: Optional[ArtifactRepository] = None


def get_artifact_repo() -> ArtifactRepository:
    global _repo
    if _repo is None:
        _repo = ArtifactRepository()
    return _repo
