from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from netira.analysis import RULES_VERSION
from netira.analysis.profile import Status
from netira.analysis.summary import topic_excerpts
from netira.domain import MessageSnapshot, PostSnapshot
from netira.taxonomy import Taxonomy

type Stance = Literal["endorsement", "reporting", "rejection", "unclear"]
type Text = Annotated[str, Field(pattern=r"\S")]


class Reference(BaseModel, extra="forbid", frozen=True):
    category: Text
    stance: Stance | None
    anchors: tuple[Text, ...] = ()


class Case(BaseModel, extra="forbid", frozen=True):
    id: Text
    language: Text = "und"
    text: Text
    forwarded: bool = False
    # null leaves a post for agreement checks. [] is a labeled negative.
    expected: tuple[Reference, ...] | None

    @model_validator(mode="after")
    def check_labels(self) -> "Case":
        labels = self.expected or ()
        if len({(ref.category, ref.stance) for ref in labels}) != len(labels):
            raise ValueError(f"Duplicate reference in {self.id}")
        for ref in labels:
            if any(anchor not in self.text for anchor in ref.anchors):
                raise ValueError(f"Unknown evidence in {self.id}")
            if self.forwarded and ref.stance not in (None, "unclear"):
                raise ValueError(f"A bare forward cannot establish stance in {self.id}")
        return self

    def snapshot(self, number: int) -> PostSnapshot:
        message = MessageSnapshot(
            number,
            datetime(2000, 1, 1, tzinfo=UTC),
            self.text,
            is_forwarded=self.forwarded,
        )
        return PostSnapshot((message,))


class Scenario(BaseModel, extra="forbid", frozen=True):
    id: Text
    posts: tuple[Text, ...] = Field(min_length=1)
    status: Status
    primary: Text | None
    diagnostic: bool = False


class Dataset(BaseModel, extra="forbid", frozen=True):
    cases: tuple[Case, ...] = Field(min_length=1)
    scenarios: tuple[Scenario, ...] = ()

    @model_validator(mode="after")
    def check_ids(self) -> "Dataset":
        cases = {case.id: case for case in self.cases}
        if len(cases) != len(self.cases):
            raise ValueError("Duplicate case ID")
        if len({s.id for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Duplicate scenario ID")
        for group in self.scenarios:
            if len(set(group.posts)) != len(group.posts):
                raise ValueError(f"Repeated post in {group.id}")
            if any(k not in cases or cases[k].expected is None for k in group.posts):
                raise ValueError(f"Missing labeled post in {group.id}")
        return self

    def validate_taxonomy(
        self, taxonomy: Taxonomy, *, rules_version: int = RULES_VERSION
    ) -> None:
        categories = {c.id for c in taxonomy.categories if c.role == "narrative"}
        topic = taxonomy.analysis_mode == "topic"
        for case in self.cases:
            for ref in case.expected or ():
                if ref.category not in categories or (ref.stance is None) != topic:
                    raise ValueError(f"Reference does not fit taxonomy in {case.id}")
        cases = {case.id: case for case in self.cases}
        for group in self.scenarios:
            support = [c for key in group.posts for c in qualifying(cases[key])]
            if group.status == "classified":
                if group.primary is None or support.count(group.primary) < 2:
                    raise ValueError(f"Insufficient support in {group.id}")
            elif group.primary is not None or (support and group.status == "unrelated"):
                raise ValueError(f"Invalid fallback in {group.id}")
            elif rules_version >= 5 and not any(cases[k].expected for k in group.posts):
                posts = tuple(
                    cases[key].snapshot(i) for i, key in enumerate(group.posts, 1)
                )
                expected = (
                    "unrelated"
                    if rules_version < 7
                    or topic_excerpts(posts, rules_version=rules_version)
                    else "insufficient_evidence"
                )
                if group.status != expected:
                    raise ValueError(
                        f"Expected {expected} for a sample without findings in {group.id}"
                    )


def qualifying(case: Case) -> set[str]:
    return {
        r.category for r in case.expected or () if r.stance in (None, "endorsement")
    }


def load_dataset(name: str) -> Dataset:
    root = Path(name)
    if name in {"holdout", "regression"}:
        root = Path(__file__).parent / "datasets" / name
    cases = (root / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    profiles = root / "profiles.jsonl"
    groups = (
        profiles.read_text(encoding="utf-8").splitlines() if profiles.exists() else []
    )
    return Dataset(
        cases=tuple(Case.model_validate_json(line, strict=True) for line in cases),
        scenarios=tuple(
            Scenario.model_validate_json(line, strict=True) for line in groups
        ),
    )
