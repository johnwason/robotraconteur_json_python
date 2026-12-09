"""Generate a JSON Schema for one Robot Raconteur type, built from the $defs of the base schema."""

from .types import NUMERIC, TypeDef, TypeRegistry

# The version of the encoding, and the $id of the base schema, which documents give in $schema
VERSION = "1.0"
SCHEMA_PREFIX = "https://robotraconteur.com/schemas/json/"
BASE = f"{SCHEMA_PREFIX}{VERSION}/robotraconteur.schema.json"


def ref(name):
    return {"$ref": f"{BASE}#/$defs/{name}"}


class SchemaGenerator:
    def __init__(self, registry: TypeRegistry):
        self.reg = registry
        self.defs = {}

    def document(self, t: TypeDef):
        """A schema for a document whose root holds a value of type t"""
        self.defs = {}
        value = self.value(t)
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "allOf": [{"$ref": BASE}],
            "properties": {"$type": {"const": str(t)}, "$value": value["anyOf"][0]},
            "$defs": self.defs,
        }

    def value(self, t: TypeDef, field_of=None):
        """The plain form of t, or an envelope holding it. field_of is "pod" or "namedarray" for their fields"""
        plain = self.plain(t, field_of)
        if field_of == "namedarray":
            # Fields of namedarrays may be in envelopes, for metadata, but not $b64value
            b64 = False
        else:
            b64 = self._b64(t) or (field_of == "pod" and self._flat_multidim(t) and self._b64(TypeDef(t.base)))
        env = {"allOf": [ref("envelope")], "properties": {"$type": {"const": str(t)}, "$value": plain}}
        if not b64:
            env["not"] = {"required": ["$b64value"]}
        return {"anyOf": [plain, env]}

    @staticmethod
    def _flat_multidim(t):
        return t.array == "multidim" and not t.varlen and not t.container

    def _b64(self, t):
        return not t.container and (t.base in NUMERIC or (
            t.base not in ("string", "varvalue") and self.reg.get(t.base).kind == "namedarray"
            and t.array != "multidim"))

    def _array(self, items, t):
        s = {"type": "array", "items": items}
        if t.array == "array":
            n = t.length[0] if t.length else 0
            if not t.varlen:
                s["minItems"] = s["maxItems"] = n
            elif n:
                s["maxItems"] = n
        return s

    def _multidim(self, items, t, b64):
        inner = {"type": "array", "items": items}
        if b64:
            inner = {"anyOf": [inner, {"type": "object", "required": ["$b64value"], "additionalProperties": False,
                                       "properties": {"$b64value": ref("b64value")}}]}
        s = {"allOf": [ref("multidimarray")], "properties": {"array": inner}}
        if not t.varlen:
            s["properties"]["dims"] = {"const": list(t.length)}
        return s

    def plain(self, t: TypeDef, field_of=None):
        if field_of and self._flat_multidim(t):
            # Fixed multidim fields of pods and namedarrays may also be the flattened array
            flat = TypeDef(t.base, "array", (t.count,), False)
            return {"anyOf": [self.plain(t), self.plain(flat)]}
        if t.container:
            item = self.value(t.item())
            if t.container == "list":
                return {"type": ["array", "null"], "items": item}
            return {"allOf": [ref(t.container)], "additionalProperties": item}
        if t.base == "varvalue":
            return ref("varvalue")
        if t.base == "string":
            return ref("string")
        if t.base in NUMERIC:
            if t.array == "multidim":
                return self._multidim(ref(t.base), t, True)
            if t.array:
                return self._array(ref(t.base), t)
            return ref(t.base)
        nt = self.reg.get(t.base)
        if nt.kind == "enum":
            return {"anyOf": [{"enum": list(nt.values)}, ref("int32"), {
                "type": "object", "required": ["value"], "additionalProperties": False,
                "properties": {"value": ref("int32"), "name": {"enum": list(nt.values)}}}]}
        if nt.name not in self.defs:
            self.defs[nt.name] = {}
            inner = nt.kind if nt.kind in ("pod", "namedarray") else None
            # Properties that are not fields are allowed, as readers ignore them, but must be valid names
            self.defs[nt.name] = {
                "$ref": f"{BASE}#/$defs/structure", "required": [f for f, _ in nt.fields],
                "properties": {f: self.value(ft, inner) for f, ft in nt.fields},
            }
        obj = {"$ref": f"#/$defs/{nt.name}"}
        if nt.kind == "struct":
            return {"anyOf": [{"type": "null"}, obj]}
        if t.array == "multidim":
            return self._multidim(obj, t, nt.kind == "namedarray")
        if t.array:
            return self._array(obj, t)
        return obj
