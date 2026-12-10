"""Compile a documented subset of MetaQuery to the structured storage API."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from . import models as m

_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_JSON_STRING = r'"(?:[^"\\]|\\.)*"'
_SCALAR = rf"(?:{_JSON_STRING}|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false)"
_HEADER = re.compile(
    rf"\s*for\s+\$(?P<var>{_IDENTIFIER})\s+in\s+elements\s*\(\s*"
    rf"(?P<element_type>{_JSON_STRING})\s*\)\s*",
)
_CONDITION = re.compile(
    rf"\s*\$(?P<var>{_IDENTIFIER})\.(?P<field>{_IDENTIFIER})\s*"
    rf"(?P<operator>!=|>=|<=|=|>|<)\s*(?P<value>{_SCALAR})\s*",
)
_RETURN = re.compile(r"return\s*\{(?P<fields>[^{}]+)\}\s*\Z")
_FIELD = re.compile(
    rf"\s*(?P<name>{_IDENTIFIER})\s*:\s*\$(?P<var>{_IDENTIFIER})\.(?P<field>{_IDENTIFIER})\s*",
)
_OPERATORS = {"=": "eq", "!=": "neq", ">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}
_BUILTINS = {"id", "kind", "type", "revision"}


@dataclass(frozen=True)
class CompiledQuery:
    request: m.StructuredQueryRequest
    fields: dict[str, str]

    def project(self, result: m.StructuredQueryResponse) -> m.StructuredQueryResponse:
        if result.rows is None:
            raise ValueError("The structured endpoint did not return projection rows")
        column_types = {
            alias: result.column_types[field]
            for alias, field in self.fields.items()
            if result.column_types and field in result.column_types
        }
        return result.model_copy(
            update={
                "rows": [
                    {alias: row.get(field) for alias, field in self.fields.items()}
                    for row in result.rows
                ],
                "column_types": column_types or None,
            }
        )


def storage_field(name: str) -> str:
    return name.lower() if name.lower() in _BUILTINS else f"attributes.{name}"


def literal(token: str) -> m.TypedLiteralDto:
    value = json.loads(token)
    if isinstance(value, bool):
        return m.TypedLiteralDto(data_type="bool", value=value)
    if isinstance(value, int):
        if not -(2**63) <= value < 2**63:
            raise ValueError("Integer literal must fit int64")
        return m.TypedLiteralDto(data_type="int64", value=value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Floating-point literal must be finite")
        return m.TypedLiteralDto(data_type="float64", value=value)
    return m.TypedLiteralDto(data_type="string", value=value)


def compile_query(source: str, *, revision: int | None = None) -> CompiledQuery:
    header = _HEADER.match(source)
    if header is None:
        raise ValueError('Expected: for $x in elements("Type")')
    var = header["var"]
    pos = header.end()
    filters = []
    where = re.compile(r"where\s+").match(source, pos)
    if where:
        pos = where.end()
        while True:
            condition = _CONDITION.match(source, pos)
            if condition is None or condition["var"] != var:
                raise ValueError(f"Expected comparison on ${var}.field at character {pos + 1}")
            filters.append(
                m.FilterClauseDto(
                    field=storage_field(condition["field"]),
                    operator=_OPERATORS[condition["operator"]],
                    value=literal(condition["value"]),
                )
            )
            pos = condition.end()
            conjunction = re.compile(r"and\s+").match(source, pos)
            if conjunction is None:
                break
            pos = conjunction.end()
    projection = _RETURN.match(source, pos)
    if projection is None:
        raise ValueError(f"Expected return {{name: ${var}.Field}} at character {pos + 1}")
    fields = {}
    for entry in projection["fields"].split(","):
        field = _FIELD.fullmatch(entry)
        if field is None or field["var"] != var or field["name"] in fields:
            raise ValueError(f"Invalid or duplicate projection field: {entry.strip()}")
        fields[field["name"]] = storage_field(field["field"])
    return CompiledQuery(
        m.StructuredQueryRequest(
            element_type=json.loads(header["element_type"]),
            filters=filters or None,
            select_fields=list(dict.fromkeys(fields.values())),
            revision=revision,
        ),
        fields,
    )
