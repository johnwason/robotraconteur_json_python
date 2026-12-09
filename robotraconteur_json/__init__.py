"""Reference codec for the draft Robot Raconteur JSON encoding."""

from .document import decode, dumps, encode, loads, schema_version
from .element import Element, from_swig, to_bytes, to_swig
from .message_codec import (element_from_json, element_to_json, entry_from_json, entry_to_json, message_from_json,
                            message_to_json)
from .schema import base_validator, load_schema, type_validator
from .schema_gen import BASE, VERSION, SchemaGenerator
from .types import TypeDef, TypeRegistry, parse_type
from .value_codec import Codec, CodecError

__version__ = "0.1.0"

__all__ = [
    "BASE", "base_validator", "Codec", "CodecError", "decode", "dumps", "Element", "element_from_json",
    "element_to_json", "encode", "entry_from_json", "entry_to_json", "from_swig", "load_schema", "loads",
    "message_from_json", "message_to_json", "parse_type", "schema_version", "SchemaGenerator", "to_bytes", "to_swig",
    "type_validator", "TypeDef", "TypeRegistry", "VERSION",
]
