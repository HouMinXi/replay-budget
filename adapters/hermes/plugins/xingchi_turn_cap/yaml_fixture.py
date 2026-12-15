"""PyYAML-compatible surface backed by ruamel.yaml.

The host ships ruamel (through ``hermes_yaml``) and never PyYAML, so plugin
tests must not ``import yaml``: a fresh checkout would fail on a missing
package before it ever exercises the plugin. This shim offers the two calls the
suite needs, with the same names, so fixtures keep reading like PyYAML.
"""

from __future__ import annotations

import io
from typing import Any

from ruamel.yaml import YAML

_SAFE = YAML(typ="safe")
_SAFE.default_flow_style = False
# The suite was written against PyYAML, which resolves YAML 1.1 booleans. Keep
# that resolution so fixtures containing ``yes``/``no``/``on``/``off`` still mean
# what the assertions expect; dumps stay in the ``true``/``false`` form.
_SAFE.version = (1, 1)


def safe_load(text: str) -> Any:
    """Parse ``text`` into plain Python data."""

    return _SAFE.load(text)


def safe_dump(data: Any, **kwargs: Any) -> str:
    """Serialise ``data`` as block-style YAML."""

    buffer = io.StringIO()
    _SAFE.dump(data, buffer)
    return buffer.getvalue()
