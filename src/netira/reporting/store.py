import json
from hashlib import sha256
from typing import Any
from uuid import UUID

from sqlalchemy import select

from netira.domain import RunStatus, StepStatus
from netira.storage import RunStore, StateError
from netira.storage.models import SynthesisRow, TranslationRow
from netira.storage.run_store import _get_run, _running


def digest(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256(payload.encode()).hexdigest()


def reopen_for_synthesis(store: RunStore, run_id: UUID, input_hash: str) -> None:
    with store._transaction() as session:
        run = _get_run(session, run_id)
        saved = session.get(SynthesisRow, run_id)
        if run.status != RunStatus.COMPLETED or (
            saved and saved.input_hash == input_hash
        ):
            raise StateError("Expected a completed run with missing or stale synthesis")
        run.status = RunStatus.RUNNING


def save_synthesis(
    store: RunStore,
    run_id: UUID,
    input_hash: str,
    status: StepStatus,
    *,
    error_code: str | None = None,
    observations: list[dict[str, Any]] | None = None,
    bindings: dict[str, Any] | None = None,
) -> None:
    with store._transaction() as session:
        _running(session, run_id)
        session.merge(
            SynthesisRow(
                run_id=run_id,
                input_hash=input_hash,
                status=status,
                error_code=error_code,
                observations=observations,
                bindings=bindings or {},
            )
        )


def translation_key(
    store: RunStore, run_id: UUID, fields: dict[str, str], instructions: str
) -> str:
    with store._transaction() as session:
        evidence = session.scalar(
            select(SynthesisRow.input_hash).filter_by(run_id=run_id)
        )
    return digest([evidence, instructions, fields])


def load_translation(
    store: RunStore, run_id: UUID, language: str, input_hash: str
) -> dict[str, str] | None:
    with store._transaction() as session:
        row = session.get(TranslationRow, (run_id, language, input_hash))
        return row.fields if row else None


def save_translation(
    store: RunStore,
    run_id: UUID,
    language: str,
    input_hash: str,
    fields: dict[str, str],
) -> None:
    with store._transaction() as session:
        session.merge(
            TranslationRow(
                run_id=run_id,
                language=language,
                input_hash=input_hash,
                fields=fields,
            )
        )
