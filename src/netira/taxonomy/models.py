from typing import Self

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


class Taxonomy(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    version: str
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
        return self
