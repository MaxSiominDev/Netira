from importlib.resources import files
from pathlib import Path

import yaml
from yaml.events import AliasEvent
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from .models import Taxonomy

_TAGS = {
    ScalarNode: yaml.SafeLoader.DEFAULT_SCALAR_TAG,
    MappingNode: yaml.SafeLoader.DEFAULT_MAPPING_TAG,
    SequenceNode: yaml.SafeLoader.DEFAULT_SEQUENCE_TAG,
}


class _TaxonomyLoader(yaml.SafeLoader):
    def compose_node(self, parent: Node | None, index: Node | int | None) -> Node:
        if self.check_event(AliasEvent):
            raise yaml.YAMLError("YAML aliases are not allowed in a taxonomy")
        node = super().compose_node(parent, index)
        if (
            isinstance(node, ScalarNode)
            and node.tag == "tag:yaml.org,2002:bool"
            and node.value in ("true", "false")
        ):
            return node
        if node.tag != _TAGS[type(node)]:
            raise yaml.YAMLError("Expected a string, mapping or sequence")
        if isinstance(node, MappingNode):
            _check_mapping(node)
        return node


def _check_mapping(node: MappingNode) -> None:
    seen: set[str] = set()
    for key, value in node.value:
        if not isinstance(key, ScalarNode):
            raise yaml.YAMLError("Taxonomy keys must be strings")
        if key.value in seen:
            raise yaml.YAMLError(f"Duplicate taxonomy key {key.value!r}")
        seen.add(key.value)
        if key.value == "version" and (
            not isinstance(value, ScalarNode) or value.style not in ('"', "'")
        ):
            raise yaml.YAMLError("Taxonomy version must be a quoted string")


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    source = files("netira.taxonomy") / "antisemitism.yaml" if path is None else path
    try:
        data = yaml.load(source.read_text(encoding="utf-8"), Loader=_TaxonomyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid taxonomy YAML in {source}: {exc}") from exc
    return Taxonomy.model_validate(data)
