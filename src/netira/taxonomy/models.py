from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    frozen=True,
    strict=True,
    str_strip_whitespace=True,
    str_min_length=1,
)


class Category(BaseModel):
    model_config = _MODEL_CONFIG

    id: str
    name: str
    description: str
    role: Literal["narrative", "unrelated", "insufficient_evidence"] = "narrative"
    flag_for_review: bool = False


class Taxonomy(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    version: str
    analysis_mode: Literal["topic", "endorsement"] = "topic"
    categories: tuple[Category, ...] = Field(min_length=1)

    @field_validator("categories", mode="before")
    @classmethod
    def freeze_yaml_list(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def unique_category_ids(self) -> Self:
        seen: set[str] = set()
        for category in self.categories:
            if category.id in seen:
                raise ValueError(f"Duplicate category ID {category.id!r}")
            seen.add(category.id)
        roles = [c.role for c in self.categories if c.role != "narrative"]
        if len(set(roles)) != len(roles):
            raise ValueError("Duplicate fallback role")
        if len(roles) == len(self.categories):
            raise ValueError("At least one narrative category is required")
        return self
