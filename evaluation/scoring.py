from collections import Counter
from dataclasses import dataclass, field

from netira.analysis.classification import PostClassification
from netira.analysis.evidence import evidence_error, sources

from .dataset import Case, Scenario, qualifying
from .runner import Run

type Label = tuple[str, str | None]


@dataclass
class Counts:
    correct: int = 0
    extra: int = 0
    missed: int = 0

    def add[T](self, expected: set[T], actual: set[T]) -> None:
        self.correct += len(expected & actual)
        self.extra += len(actual - expected)
        self.missed += len(expected - actual)

    @property
    def precision(self) -> float | None:
        return ratio(self.correct, self.correct + self.extra)

    @property
    def recall(self) -> float | None:
        return ratio(self.correct, self.correct + self.missed)

    @property
    def f1(self) -> float | None:
        return ratio(2 * self.correct, 2 * self.correct + self.extra + self.missed)


def ratio(count: int, total: int) -> float | None:
    return count / total if total else None


def labels(post: PostClassification) -> set[Label]:
    return {(f.category_id, f.stance) for f in post.findings}


def reference(case: Case) -> set[Label]:
    return {(r.category, r.stance) for r in case.expected or ()}


def _stance(values: set[Label], category: str) -> str:
    return (
        " + ".join(sorted(s or "topic" for c, s in values if c == category)) or "absent"
    )


@dataclass
class Scores:
    total: int = 0
    answered: int = 0
    labeled: int = 0
    exact: int = 0
    categories: Counts = field(default_factory=Counts)
    findings: Counts = field(default_factory=Counts)
    endorsed_posts: Counts = field(default_factory=Counts)
    endorsements: Counts = field(default_factory=Counts)
    by_category: dict[str, Counts] = field(default_factory=dict)
    confusion: Counter[tuple[str, str]] = field(default_factory=Counter)
    valid: int = 0
    submitted: int = 0
    covered: int = 0
    anchored: int = 0
    unclear: int = 0


@dataclass(frozen=True)
class Evidence:
    invalid: tuple[Label, ...]
    covered: set[Label]
    required: set[Label]


def check_evidence(case: Case, post: PostClassification | None) -> Evidence:
    anchors = {
        (r.category, r.stance): r.anchors for r in case.expected or () if r.anchors
    }
    invalid: list[Label] = []
    covered: set[Label] = set()
    if post:
        fields = {s.source_id: s for s in sources(case.snapshot(post.post_id))}
        for finding in post.findings:
            key = (finding.category_id, finding.stance)
            if evidence_error(
                finding.evidence, fields, endorsement=finding.stance == "endorsement"
            ):
                invalid.append(key)
            elif key in anchors and all(
                any(anchor in c.quote for c in finding.evidence)
                for anchor in anchors[key]
            ):
                covered.add(key)
    return Evidence(tuple(invalid), covered, set(anchors))


def score(run: Run, language: str | None = None) -> Scores:
    scores = Scores()
    scores.by_category = {
        c.id: Counts() for c in run.config.taxonomy.categories if c.role == "narrative"
    }
    for case in run.dataset.cases:
        if language is not None and case.language != language:
            continue
        scores.total += 1
        post = run.posts.get(case.id)
        evidence = check_evidence(case, post)
        if post:
            scores.answered += 1
            scores.unclear += any(f.stance == "unclear" for f in post.findings)
            scores.submitted += len(post.findings)
            scores.valid += len(post.findings) - len(evidence.invalid)
        if case.expected is None:
            continue
        scores.labeled += 1
        expected = reference(case)
        actual = labels(post) if post else set()
        scores.exact += post is not None and expected == actual
        # A missing answer cannot earn a true negative or erase a missed finding.
        scores.findings.add(expected, actual)
        wanted = {c for c, _ in expected}
        got = {c for c, _ in actual}
        scores.categories.add(wanted, got)
        scores.endorsed_posts.add(
            {case.id for _, stance in expected if stance == "endorsement"},
            {case.id for _, stance in actual if stance == "endorsement"},
        )
        scores.endorsements.add(
            {c for c, s in expected if s == "endorsement"},
            {c for c, s in actual if s == "endorsement"},
        )
        for category in wanted | got:
            scores.by_category[category].add(wanted & {category}, got & {category})
            predicted = _stance(actual, category) if post else "missing"
            scores.confusion[_stance(expected, category), predicted] += 1
        scores.covered += len(evidence.covered)
        scores.anchored += len(evidence.required)
    return scores


@dataclass(frozen=True)
class ProfileScore:
    expected: set[str]
    eligible: set[str] | None
    status_correct: bool | None
    primary_correct: bool | None
    unsupported: tuple[str, ...]


def score_profile(run: Run, group: Scenario) -> ProfileScore:
    cases = {c.id: c for c in run.dataset.cases}
    expected = Counter(c for key in group.posts for c in qualifying(cases[key]))
    target = {c for c, n in expected.items() if n >= 2}
    if set(group.posts) - run.posts.keys():
        return ProfileScore(target, None, None, None, ())
    observed = Counter(
        c
        for key in group.posts
        for c in {
            cat
            for cat, stance in labels(run.posts[key])
            if stance in (None, "endorsement")
        }
    )
    eligible = {c for c, n in observed.items() if n >= 2}
    profile = run.profiles.get(group.id)
    if not profile:
        return ProfileScore(target, eligible, None, None, ())
    primary = (
        profile.primary_category
        if profile.classification_status == "classified"
        else None
    )
    unsupported = tuple(
        key
        for key in group.posts
        if primary is not None
        and run.posts[key].post_id in profile.supporting_post_ids
        and primary not in qualifying(cases[key])
    )
    return ProfileScore(
        target,
        eligible,
        profile.classification_status == group.status,
        primary == group.primary,
        unsupported,
    )
