from pathlib import Path

import pytest
from pydantic import ValidationError

from netira.taxonomy import Category, Taxonomy, load_taxonomy

CUSTOM = """\
name: Weather
version: "1.20"
categories:
  - id: rain
    name: Rain
    description: Reports of rain.
"""


def test_bundled_foa_taxonomy() -> None:
    taxonomy = load_taxonomy()
    assert taxonomy.version == "1.1"
    assert taxonomy.analysis_mode == "endorsement"
    assert [c.id for c in taxonomy.categories if c.flag_for_review] == [
        "violent_incitement"
    ]
    assert [c.role for c in taxonomy.categories[-2:]] == [
        "unrelated",
        "insufficient_evidence",
    ]
    assert [category.id for category in taxonomy.categories] == [
        "classic_tropes",
        "holocaust_denial_distortion",
        "conspiracy_theories",
        "violent_incitement",
        "anti_jewish_hate_speech",
        "unrelated_neutral",
        "insufficient_evidence",
    ]


def test_custom_taxonomy_preserves_version_and_is_fixed_after_loading(
    tmp_path: Path,
) -> None:
    path = tmp_path / "weather.yaml"
    path.write_text(CUSTOM, encoding="utf-8")
    taxonomy = load_taxonomy(path)
    path.unlink()
    assert taxonomy.analysis_mode == "topic"
    assert taxonomy.name == "Weather"
    assert taxonomy.version == "1.20"
    assert taxonomy.categories == (
        Category(id="rain", name="Rain", description="Reports of rain."),
    )
    with pytest.raises(ValidationError):
        taxonomy.categories[0].name = "Snow"


def test_categories_must_be_ordered() -> None:
    rain = Category(id="rain", name="Rain", description="Reports of rain.")
    with pytest.raises(ValidationError):
        Taxonomy.model_validate(
            {"name": "Weather", "version": "1.20", "categories": {rain}}
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("Weather", "'  '"),
        ("Weather", "true"),
        ("Weather", "Weather\nanalysis_mode: unknown"),
        ("id: rain", "id: rain\n    flag_for_review: 'true'"),
        ("id: rain", "id: rain\n    flag_for_review: yes"),
        ("id: rain", "id: rain\n    role: unrelated"),
        ('"1.20"', "1.20"),
        ('"1.20"', "v1"),
        ('"1.20"', "''"),
        ("id: rain", "id: ''"),
        ("id: rain", "id: 42"),
        ("name: Rain", "name: null"),
        ("name: Rain", "name: ' '"),
        ("description: Reports of rain.", "description: ''"),
        ("description: Reports of rain.", ""),
        ("Weather", "Weather\nextra: field"),
        ("id: rain", "id: rain\n    extra: field"),
    ],
)
def test_invalid_fields(tmp_path: Path, field: str, invalid: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(CUSTOM.replace(field, invalid), encoding="utf-8")
    with pytest.raises(ValueError):
        load_taxonomy(path)


@pytest.mark.parametrize(
    "document",
    [
        "",
        'name: Empty\nversion: "1"\ncategories: []',
        CUSTOM + "  - {id: rain, name: Showers, description: Light rain.}",
        CUSTOM + "  - {id: ' rain ', name: Showers, description: Light rain.}",
        "name: Older\n" + CUSTOM,
        "? [field]\n: value\n" + CUSTOM,
        CUSTOM + "    'id': snow",
        CUSTOM + "    <<: {id: snow}",
        CUSTOM.replace("id: rain", "id: &rain rain").replace(
            "name: Rain", "name: *rain"
        ),
        CUSTOM + "---\n" + CUSTOM,
        CUSTOM.replace("Rain", "!!python/tuple [rain]"),
        "categories: [",
    ],
)
def test_rejects_empty_ambiguous_or_unsafe_yaml(tmp_path: Path, document: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(ValueError):
        load_taxonomy(path)
