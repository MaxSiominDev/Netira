from dataclasses import dataclass
from typing import Literal

from .runner import Run
from .scoring import check_evidence, labels, reference

type Outcome = Literal["missing", "unlabeled", "mismatch", "evidence", "match"]


@dataclass(frozen=True)
class Row:
    key: str
    outcomes: tuple[Outcome, ...]
    labels_changed: bool
    evidence_changed: bool

    @property
    def changed(self) -> bool:
        return self.labels_changed or self.evidence_changed


def compare(first: Run, second: Run | None = None) -> list[Row]:
    runs = [first]
    if second:
        if (
            first.dataset != second.dataset
            or first.config.taxonomy != second.config.taxonomy
        ):
            raise ValueError(
                "Comparison requires identical ordered cases, profiles and taxonomy"
            )
        runs.append(second)
    rows = []
    for case in first.dataset.cases:
        outcomes: list[Outcome] = []
        answers = []
        evidence = []
        for run in runs:
            post = run.posts.get(case.id)
            answers.append(labels(post) if post else None)
            check = check_evidence(case, post)
            evidence.append(check)
            if not post:
                outcomes.append("missing")
            elif check.invalid:
                outcomes.append("evidence")
            elif case.expected is None:
                outcomes.append("unlabeled")
            elif labels(post) != reference(case):
                outcomes.append("mismatch")
            else:
                outcomes.append(
                    "match" if check.covered == check.required else "evidence"
                )
        rows.append(
            Row(
                case.id,
                tuple(outcomes),
                answers[0] != answers[-1],
                evidence[0] != evidence[-1],
            )
        )
    return rows
