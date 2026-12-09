"""The base JSON Schema, shipped with the package, and validators built from it."""

import json
from importlib import resources

from .schema_gen import BASE, SchemaGenerator
from .types import TypeDef, TypeRegistry, parse_type


def load_schema() -> dict:
    """The base schema, robotraconteur.schema.json"""
    return json.loads(resources.files(__package__).joinpath("schemas/robotraconteur.schema.json").read_text("utf-8"))


def _registry(schema):
    from referencing import Registry, Resource

    return Registry().with_resource(BASE, Resource.from_contents(schema))


def base_validator(schema: dict = None):
    """A validator for any document, from the base schema. Needs the jsonschema extra."""
    from jsonschema import Draft202012Validator

    schema = schema or load_schema()
    return Draft202012Validator(schema, registry=_registry(schema))


def type_validator(reg: TypeRegistry, t, schema: dict = None):
    """A validator for a document whose root holds a value of type t. Needs the jsonschema extra."""
    from jsonschema import Draft202012Validator

    if not isinstance(t, TypeDef):
        t = parse_type(t)
    schema = schema or load_schema()
    return Draft202012Validator(SchemaGenerator(reg).document(t), registry=_registry(schema))
