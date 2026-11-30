"""YAML loading with inheritance (``base:``) and dotted-path command-line overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from .schema import Config


class _Loader(yaml.SafeLoader):
    """SafeLoader that keeps dates/timestamps as strings (``start: 2020-01-01`` stays "2020-01-01")."""


_Loader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:timestamp"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def _yaml(text) -> Any:
    return yaml.load(text, Loader=_Loader)  # noqa: S506 (SafeLoader subclass)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_tree(path: Path, _seen: set[Path] | None = None) -> dict[str, Any]:
    path = path.resolve()
    seen = _seen or set()
    if path in seen:
        raise ValueError(f"circular 'base' inheritance at {path}")
    seen.add(path)
    with open(path, encoding="utf-8") as fh:
        raw = _yaml(fh) or {}
    bases = raw.pop("base", None)
    if bases is None:
        return raw
    merged: dict[str, Any] = {}
    for b in [bases] if isinstance(bases, str) else bases:
        merged = deep_merge(merged, _load_yaml_tree((path.parent / b), seen))
    return deep_merge(merged, raw)


def _child(node: Any, key: str, create: bool) -> Any:
    if isinstance(node, list):
        return node[int(key)]
    if key not in node or (create and not isinstance(node[key], (dict, list))):
        if not create:
            raise KeyError(key)
        node[key] = {}
    return node[key]


def set_by_path(tree: dict[str, Any], path: str, value: Any) -> None:
    """Set ``a.b.c`` (list elements addressed by integer index, e.g. ``strategy.params.factors.0.weight``)."""
    keys = path.split(".")
    node: Any = tree
    for k in keys[:-1]:
        node = _child(node, k, create=True)
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def get_by_path(tree: Any, path: str, default: Any = None) -> Any:
    node: Any = tree
    try:
        for k in path.split("."):
            node = _child(node, k, create=False)
    except (KeyError, IndexError, ValueError, TypeError):
        return default
    return node


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """``["a.b=3", "x.y=[1,2]"]`` -> ``{"a.b": 3, "x.y": [1, 2]}`` (values parsed as YAML)."""
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override '{item}' must look like path.to.key=value")
        key, val = item.split("=", 1)
        out[key.strip()] = _yaml(val)
    return out


def apply_overrides(tree: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    tree = copy.deepcopy(tree)
    for k, v in overrides.items():
        set_by_path(tree, k, v)
    return tree


def load_config(path: str | Path | None = None, overrides: Iterable[str] | Mapping[str, Any] = (),
                tree: Mapping[str, Any] | None = None) -> Config:
    base_tree: dict[str, Any] = {}
    if path is not None:
        base_tree = _load_yaml_tree(Path(path))
    if tree is not None:
        base_tree = deep_merge(base_tree, tree)
    ov = overrides if isinstance(overrides, Mapping) else parse_overrides(overrides)
    return Config.model_validate(apply_overrides(base_tree, ov))


def config_with(cfg: Config, params: Mapping[str, Any]) -> Config:
    """Return a re-validated copy of ``cfg`` with dotted-path params applied (siblings are kept)."""
    return Config.model_validate(apply_overrides(cfg.model_dump(), params))


def dump_config(cfg: Config) -> str:
    return yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True)
