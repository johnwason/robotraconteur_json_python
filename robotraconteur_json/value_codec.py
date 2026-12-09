"""Convert between JSON values and message elements, following the types in service definitions.

This implements the plain form and the envelope of the Robot Raconteur JSON value encoding.
"""

import base64
import math
import re
from decimal import Decimal
from fractions import Fraction

import numpy as np

from .element import DTYPES, Element
from .types import NUMERIC, PRIMITIVES, TypeDef, TypeRegistry, parse_type

FLOAT_NAMES = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
INT_RANGES = {
    "int8": (-2**7, 2**7 - 1), "uint8": (0, 2**8 - 1), "int16": (-2**15, 2**15 - 1), "uint16": (0, 2**16 - 1),
    "int32": (-2**31, 2**31 - 1), "uint32": (0, 2**32 - 1), "int64": (-2**63, 2**63 - 1), "uint64": (0, 2**64 - 1),
}
STD_KEYS = {"$type", "$value", "$b64value"}


class CodecError(ValueError):
    def __init__(self, path, message):
        super().__init__(f"{path or '<root>'}: {message}")


def escape_key(k: str) -> str:
    """Percent-encode a leading "$" or "%" of a string map key"""
    if k[:1] in ("$", "%"):
        return "%{:02x}".format(ord(k[0])) + k[1:]
    return k


def unescape_key(k: str, path="") -> str:
    if k[:1] == "%":
        code = k[1:3].lower()
        if code not in ("24", "25"):
            raise CodecError(path, f"map key {k!r}: only %24 and %25 may start a key")
        return chr(int(code, 16)) + k[3:]
    if k[:1] == "$":
        raise CodecError(path, f"map key {k!r} must be written {escape_key(k)!r}")
    return k


def is_envelope(v) -> bool:
    return isinstance(v, dict) and any(k.startswith("$") for k in v)


# ---- numbers ----

def _float_to_json(x, single):
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if single:
        # The shortest decimal that reads back to the same single value
        return float(np.format_float_positional(np.float32(x), unique=True, trim="-"))
    return x


def scalar_to_json(x, prim):
    if prim in ("double", "single"):
        return _float_to_json(x, prim == "single")
    if prim in ("cdouble", "csingle"):
        s = prim == "csingle"
        return {"real": _float_to_json(x.real, s), "imag": _float_to_json(x.imag, s)}
    if prim == "bool":
        return bool(x)
    if prim in ("int64", "uint64"):
        return str(int(x))
    return int(x)


SINGLE_MAX = float(np.finfo(np.float32).max)
# Decimals at or above this round to infinity: the largest single plus half its ulp, with ties to even
SINGLE_OVERFLOW = Fraction(SINGLE_MAX) + Fraction(2) ** 103


def decimal_to_single(d) -> float:
    """The single nearest to the exact value of d, rounding ties to even, without rounding to double first"""
    x = Fraction(d)
    if abs(x) >= SINGLE_OVERFLOW:
        return math.copysign(math.inf, x)
    # Rounding through double is off by at most one single ulp, so the answer is f or a neighbour
    f = np.float32(float(d))
    if not np.isfinite(f):
        f = np.float32(math.copysign(SINGLE_MAX, x))
    best = None
    with np.errstate(over="ignore"):
        cands = (np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf)))
    for c in cands:
        if not np.isfinite(c):
            continue
        key = (abs(Fraction(float(c)) - x), int(c.view(np.uint32)) & 1)
        if best is None or key < best[0]:
            best = (key, c)
    r = float(best[1])
    negative = d.is_signed() if isinstance(d, Decimal) else x < 0
    return -0.0 if r == 0 and negative else r


def _float_from_json(v, path, single=False):
    if isinstance(v, str):
        if v in FLOAT_NAMES:
            return FLOAT_NAMES[v]
        raise CodecError(path, f"{v!r} is not a number")
    if isinstance(v, bool) or not isinstance(v, (int, float, Decimal)):
        raise CodecError(path, f"expected a number, got {v!r}")
    if isinstance(v, Decimal) and not v.is_finite():
        raise CodecError(path, f"{v} is not a number")
    if single and not isinstance(v, float):
        # Exact decimals, from loads, go straight to single. A float was already rounded to double by the parser.
        return decimal_to_single(v)
    return float(v)


MAX_DEPTH = 512
FIELD_NAME = re.compile(r"[a-zA-Z](?:\w*[a-zA-Z0-9])?", re.ASCII)
SAFE_INT = 2**53 - 1


def check_json(v, path=""):
    """Check the rules that apply to all JSON: objects and arrays nested at most MAX_DEPTH deep, counting the
    outermost as 1, and strings and property names that are valid Unicode, without unpaired surrogates. Iterative,
    so that deep input cannot exhaust the stack."""
    stack = [(v, 1)]
    while stack:
        x, depth = stack.pop()
        if isinstance(x, str):
            _check_str(x, path)
        elif isinstance(x, (dict, list)):
            if depth > MAX_DEPTH:
                raise CodecError(path, f"JSON nested more than {MAX_DEPTH} deep")
            if isinstance(x, dict):
                for k, y in x.items():
                    _check_str(k, path)
                    stack.append((y, depth + 1))
            else:
                stack.extend((y, depth + 1) for y in x)


def _check_str(s, path):
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        raise CodecError(path, f"string {s[:40]!r} is not valid Unicode: it has an unpaired surrogate") from None


def scalar_from_json(v, prim, path):
    if prim in ("double", "single"):
        return _float_from_json(v, path, prim == "single")
    if prim in ("cdouble", "csingle"):
        if not isinstance(v, dict) or set(v) != {"real", "imag"}:
            raise CodecError(path, 'expected {"real": ..., "imag": ...}')
        s = prim == "csingle"
        return complex(_float_from_json(v["real"], path + ".real", s), _float_from_json(v["imag"], path + ".imag", s))
    if prim == "bool":
        if not isinstance(v, bool):
            raise CodecError(path, f"expected true or false, got {v!r}")
        return v
    lo, hi = INT_RANGES[prim]
    if prim in ("int64", "uint64") and isinstance(v, int) and not isinstance(v, bool):
        # Readers accept plain JSON integers in the range every JSON parser keeps exactly
        if not -SAFE_INT <= v <= SAFE_INT:
            raise CodecError(path, f"{v} is outside the JSON integer range for {prim}; write it as a decimal string")
        n = v
    elif prim in ("int64", "uint64"):
        if not isinstance(v, str) or not (v == "0" or (v.lstrip("-")[:1] in "123456789" and v.lstrip("-").isdigit())):
            raise CodecError(path, f"expected a {prim} as a decimal string, got {v!r}")
        if prim == "uint64" and v.startswith("-"):
            raise CodecError(path, f"{v} is out of range for uint64")
        n = int(v)
    else:
        if isinstance(v, bool) or not isinstance(v, int):
            raise CodecError(path, f"expected an integer, got {v!r}")
        n = v
    if not lo <= n <= hi:
        raise CodecError(path, f"{n} is out of range for {prim}")
    return n


def b64_to_array(s, prim, path):
    try:
        raw = base64.b64decode(s, validate=True)
    except Exception:
        raise CodecError(path, "invalid base64") from None
    dt = DTYPES[PRIMITIVES[prim]]
    if len(raw) % dt.itemsize:
        raise CodecError(path, f"{len(raw)} bytes is not a whole number of {prim}")
    return np.frombuffer(raw, dtype=dt).copy()


def array_to_b64(a, prim):
    return base64.b64encode(np.ascontiguousarray(a, dtype=DTYPES[PRIMITIVES[prim]]).tobytes()).decode()


class Codec:
    def __init__(self, registry: TypeRegistry):
        self.reg = registry

    # ================= JSON to element =================

    def from_json(self, v, t: TypeDef, path="", in_pod=False) -> Element:
        """Convert JSON to an element of type t. The element is named "value", as the bindings name it"""
        check_json(v, path)
        e = self._decode(v, t, path, in_pod)
        e.name = "value"
        return e

    def _unwrap(self, v, t, path, allow_b64):
        """Remove an envelope. Returns (value, b64) where one is None"""
        if not is_envelope(v):
            return v, None
        for k in v:
            if not k.startswith("$"):
                raise CodecError(path, f"envelope has non-$ key {k!r}")
        if ("$value" in v) == ("$b64value" in v):
            raise CodecError(path, "an envelope needs exactly one of $value and $b64value")
        if "$type" in v and t.base != "varvalue":
            try:
                given = parse_type(v["$type"])
            except (ValueError, TypeError):
                raise CodecError(path, f"invalid $type {v['$type']!r}") from None
            if given != t:
                raise CodecError(path, f"$type {v['$type']!r} does not match the declared type {str(t)!r}")
        if "$b64value" in v:
            if not allow_b64:
                raise CodecError(path, f"$b64value is not allowed for {t}")
            return None, v["$b64value"]
        if is_envelope(v["$value"]) and t.base != "varvalue":
            raise CodecError(path, "an envelope cannot directly hold another envelope")
        return v["$value"], None

    @staticmethod
    def _is_flat(v):
        """Whether a fixed multidim field is written as the flattened array, alone or in an envelope"""
        if is_envelope(v):
            return "$b64value" in v or isinstance(v.get("$value"), list)
        return isinstance(v, list)

    def _decode_flat_field(self, v, t, path):
        """A fixed multidim field of a pod given as its elements in column-major order. Fields of pods are
        stored without dims, so this gives the same element as the multidim form."""
        if is_envelope(v) and "$type" in v:
            try:
                given = parse_type(v["$type"])
            except (ValueError, TypeError):
                raise CodecError(path, f"invalid $type {v['$type']!r}") from None
            if given != t:
                raise CodecError(path, f"$type {v['$type']!r} does not match the declared type {str(t)!r}")
            v = {k: x for k, x in v.items() if k != "$type"}
        flat = TypeDef(t.base, "array", (t.count,), False)
        return self._decode(v, flat, path, True)

    def _b64_allowed(self, t):
        if t.container:
            return False
        k = self.reg.kind(t)
        return k == "primitive" or (k == "namedarray" and t.array != "multidim")

    def _decode(self, v, t: TypeDef, path, in_pod) -> Element:
        if t.base == "varvalue" and not t.container and not t.array:
            return self._decode_varvalue(v, path)
        if in_pod and t.array == "multidim" and not t.varlen and not t.container and self._is_flat(v):
            return self._decode_flat_field(v, t, path)
        v, b64 = self._unwrap(v, t, path, self._b64_allowed(t))

        if t.container:
            if v is None:
                return Element(0)
            item = t.item()
            if t.container == "list":
                if not isinstance(v, list):
                    raise CodecError(path, "expected a list")
                return Element(108, [self._numbered(self._decode(x, item, f"{path}[{i}]", False), i)
                                     for i, x in enumerate(v)])
            if not isinstance(v, dict):
                raise CodecError(path, "expected an object for a map")
            items = []
            for k, x in v.items():
                if t.container == "map_int32":
                    if not (k == "0" or (k.lstrip("-")[:1] in "123456789" and k.lstrip("-").isdigit())):
                        raise CodecError(path, f"map key {k!r} is not an int32")
                    n = int(k)
                    if not -2**31 <= n < 2**31:
                        raise CodecError(path, f"map key {k} is out of range")
                    items.append(self._numbered(self._decode(x, item, f"{path}.{k}", False), n))
                else:
                    key = unescape_key(k, path)
                    e = self._decode(x, item, f"{path}.{k}", False)
                    e.name = key
                    items.append(e)
            return Element(102 if t.container == "map_int32" else 103, items)

        kind = self.reg.kind(t)
        if kind == "string":
            if not isinstance(v, str):
                raise CodecError(path, "expected a string")
            return Element(11, v)
        if kind == "primitive":
            return self._decode_numeric(v, b64, t, path, in_pod)
        if kind == "enum":
            return Element(7, np.array([self._decode_enum(v, t.base, path)], dtype="<i4"))
        if kind == "struct":
            if v is None:
                return Element(0)
            return Element(101, self._decode_fields(v, t.base, path, False), type_name=t.base)
        if kind == "pod":
            return self._decode_pod(v, t, path, in_pod)
        if kind == "namedarray":
            return self._decode_namedarray(v, b64, t, path, in_pod)
        raise CodecError(path, f"cannot decode {t}")

    @staticmethod
    def _numbered(e, n):
        e.name, e.number = None, n
        return e

    def _decode_varvalue(self, v, path):
        if v is None:
            return Element(0)
        if not is_envelope(v) or "$type" not in v:
            raise CodecError(path, 'a varvalue must be an envelope with "$type"')
        if v["$type"].startswith("$") or v["$type"] == "varvalue":
            raise CodecError(path, f"{v['$type']!r} is not allowed in a varvalue")
        try:
            t = parse_type(v["$type"])
        except ValueError as ex:
            raise CodecError(path, str(ex)) from None
        # The envelope is checked against its own type
        return self._decode(v, t, path, False)

    def _check_length(self, n, t, path):
        if t.array == "array":
            limit = t.length[0] if t.length else 0
            if t.varlen and limit and n > limit:
                raise CodecError(path, f"{n} elements is more than the {limit} allowed")
            if not t.varlen and n != limit:
                raise CodecError(path, f"expected {limit} elements, got {n}")
        elif t.array is None and n != 1:
            raise CodecError(path, f"expected one value, got {n}")

    def _decode_dims(self, v, t, path):
        if not isinstance(v, dict) or set(v) != {"dims", "array"}:
            raise CodecError(path, 'expected {"dims": [...], "array": ...}')
        dims = v["dims"]
        if not isinstance(dims, list) or not dims or not all(
                isinstance(d, int) and not isinstance(d, bool) and 0 <= d < 2**32 for d in dims):
            raise CodecError(path + ".dims", "dims must be a non-empty list of uint32")
        n = 1
        for d in dims:
            n *= d
        if n >= 2**32:
            raise CodecError(path + ".dims", "the product of dims is too large")
        if not t.varlen and tuple(dims) != tuple(t.length):
            raise CodecError(path + ".dims", f"expected dims {list(t.length)}")
        return dims, n

    def _decode_numeric(self, v, b64, t, path, in_pod):
        prim = t.base
        code = PRIMITIVES[prim]
        if t.array == "multidim":
            if b64 is not None:
                raise CodecError(path, "use $b64value in the inner array of a multidimensional array")
            dims, n = self._decode_dims(v, t, path)
            inner, inner_b64 = self._unwrap(v["array"], TypeDef(prim, "array", (0,), True), path + ".array", True)
            a = self._numeric_array(inner, inner_b64, prim, path + ".array")
            if len(a) != n:
                raise CodecError(path, f"array has {len(a)} elements but dims need {n}")
            if in_pod:
                # Fixed multidim fields of pods are stored as plain arrays
                return Element(code, a)
            return Element(117, [Element(8, np.array(dims, dtype="<u4"), name="dims"),
                                 Element(code, a, name="array")])
        if t.array is None and b64 is None:
            if isinstance(v, list):
                raise CodecError(path, f"expected a single {prim}")
            return Element(code, np.array([scalar_from_json(v, prim, path)], dtype=DTYPES[code]))
        a = self._numeric_array(v, b64, prim, path)
        self._check_length(len(a), t, path)
        return Element(code, a)

    def _numeric_array(self, v, b64, prim, path):
        if b64 is not None:
            return b64_to_array(b64, prim, path)
        if not isinstance(v, list):
            raise CodecError(path, f"expected an array of {prim}")
        vals = [scalar_from_json(x, prim, f"{path}[{i}]") for i, x in enumerate(v)]
        return np.array(vals, dtype=DTYPES[PRIMITIVES[prim]])

    def _decode_enum(self, v, name, path):
        values = self.reg.get(name).values
        if isinstance(v, dict):
            if "value" not in v or not set(v) <= {"value", "name"}:
                raise CodecError(path, 'expected {"value": ..., "name": ...}')
            return scalar_from_json(v["value"], "int32", path)
        if isinstance(v, str):
            if v not in values:
                raise CodecError(path, f"{v!r} is not a value of {name}")
            return values[v]
        return scalar_from_json(v, "int32", path)

    @staticmethod
    def _check_unknown(v, nt, path):
        """Properties that are not fields are ignored, so that documents written with a newer service definition can be
        read, but must have valid names"""
        names = {f for f, _ in nt.fields}
        for k in v:
            if k not in names and not FIELD_NAME.fullmatch(k):
                raise CodecError(path, f"{k!r} is not a valid field name")

    def _decode_fields(self, v, name, path, in_pod):
        nt = self.reg.get(name)
        if not isinstance(v, dict):
            raise CodecError(path, f"expected an object for {name}")
        self._check_unknown(v, nt, path)
        out = []
        for f, ft in nt.fields:
            if f not in v:
                raise CodecError(path, f"missing field {f!r}")
            e = self._decode(v[f], ft, f"{path}.{f}" if path else f, in_pod)
            e.name = f
            out.append(e)
        return out

    def _pod_items(self, items, name, path):
        return [Element(109, self._decode_fields(x, name, f"{path}[{i}]", True), number=i)
                for i, x in enumerate(items)]

    def _decode_pod(self, v, t, path, in_pod):
        if t.array == "multidim":
            dims, n = self._decode_dims(v, t, path)
            items = v["array"]
            if not isinstance(items, list) or len(items) != n:
                raise CodecError(path + ".array", f"expected {n} pods")
            arr = Element(110, self._pod_items(items, t.base, path + ".array"), type_name=t.base)
            if in_pod:
                return arr
            arr.name = "array"
            return Element(111, [Element(8, np.array(dims, dtype="<u4"), name="dims"), arr], type_name=t.base)
        if t.array is None:
            if v is None:
                raise CodecError(path, "a pod cannot be null")
            items = [v]
        else:
            if not isinstance(v, list):
                raise CodecError(path, f"expected an array of {t.base}")
            self._check_length(len(v), t, path)
            items = v
        return Element(110, self._pod_items(items, t.base, path), type_name=t.base)

    def _namedarray_flat(self, v, name, path):
        """The numeric elements of one namedarray, in field order"""
        nt = self.reg.get(name)
        if not isinstance(v, dict):
            raise CodecError(path, f"expected an object for {name}")
        self._check_unknown(v, nt, path)
        out = []
        for f, ft in nt.fields:
            if f not in v:
                raise CodecError(path, f"missing field {f!r}")
            fp = f"{path}.{f}"
            # $b64value is not allowed for the fields of a namedarray, which is written in base64 only as a whole
            fv, _ = self._unwrap(v[f], ft, fp, False)
            if ft.base in NUMERIC:
                if ft.array == "multidim" and isinstance(fv, dict):
                    fv = self._namedarray_dims(fv, ft, fp)
                if ft.array:
                    if not isinstance(fv, list) or len(fv) != ft.count:
                        raise CodecError(fp, f"expected {ft.count} values")
                    out.extend(scalar_from_json(x, ft.base, f"{fp}[{i}]") for i, x in enumerate(fv))
                else:
                    out.append(scalar_from_json(fv, ft.base, fp))
            else:
                if ft.array == "multidim" and isinstance(fv, dict):
                    fv = self._namedarray_dims(fv, ft, fp)
                if ft.array:
                    if not isinstance(fv, list) or len(fv) != ft.count:
                        raise CodecError(fp, f"expected {ft.count} values")
                    for i, x in enumerate(fv):
                        out.extend(self._namedarray_flat(x, ft.base, f"{fp}[{i}]"))
                else:
                    out.extend(self._namedarray_flat(fv, ft.base, fp))
        return out

    def _namedarray_dims(self, v, ft, path):
        """The array of a fixed multidim field of a namedarray written with dims. $b64value is not allowed
        inside a namedarray, which is written in base64 only as a whole."""
        self._decode_dims(v, ft, path)
        if is_envelope(v["array"]):
            raise CodecError(path + ".array", "envelopes are not allowed for the fields of a namedarray")
        return v["array"]

    def _namedarray_array(self, v, b64, name, path):
        prim, k = self.reg.namedarray_layout(name)
        if b64 is not None:
            a = b64_to_array(b64, prim, path)
            if len(a) % k:
                raise CodecError(path, f"{len(a)} elements is not a whole number of {name}")
            return a, len(a) // k
        if not isinstance(v, list):
            raise CodecError(path, f"expected an array of {name}")
        flat = []
        for i, x in enumerate(v):
            flat.extend(self._namedarray_flat(x, name, f"{path}[{i}]"))
        return np.array(flat, dtype=DTYPES[PRIMITIVES[prim]]), len(v)

    def _decode_namedarray(self, v, b64, t, path, in_pod):
        prim, k = self.reg.namedarray_layout(t.base)
        code = PRIMITIVES[prim]
        if t.array == "multidim":
            dims, n = self._decode_dims(v, t, path)
            inner, inner_b64 = self._unwrap(v["array"], TypeDef(t.base, "array", (0,), True), path + ".array", True)
            a, count = self._namedarray_array(inner, inner_b64, t.base, path + ".array")
            if count != n:
                raise CodecError(path, f"array has {count} elements but dims need {n}")
            arr = Element(115, [Element(code, a, name="array")], type_name=t.base)
            if in_pod:
                return arr
            arr.name = "array"
            return Element(116, [Element(8, np.array(dims, dtype="<u4"), name="dims"), arr], type_name=t.base)
        if t.array is None and b64 is None:
            if v is None:
                raise CodecError(path, "a namedarray cannot be null")
            a = np.array(self._namedarray_flat(v, t.base, path), dtype=DTYPES[code])
            count = 1
        else:
            a, count = self._namedarray_array(v, b64, t.base, path)
        self._check_length(count, t, path)
        return Element(115, [Element(code, a, name="array")], type_name=t.base)

    # ================= element to JSON =================

    def to_json(self, e: Element, t: TypeDef, b64=False, in_pod=False):
        """Convert an element of type t to JSON. With b64, numeric data is written as $b64value"""
        return self._encode(e, t, b64, in_pod, "")

    def _encode(self, e, t, b64, in_pod, path):
        if t.base == "varvalue" and not t.container and not t.array:
            if e.type == 0:
                return None
            vt = self.varvalue_type(e)
            inner = self._encode(e, vt, b64, False, path)
            if is_envelope(inner):
                return {"$type": str(vt), **inner}
            return {"$type": str(vt), "$value": inner}

        if t.container:
            if e.type == 0:
                return None
            item = t.item()
            if t.container == "list":
                return [self._encode(c, item, b64, False, f"{path}[{i}]") for i, c in enumerate(e.data)]
            if t.container == "map_int32":
                return {str(self._index(c)): self._encode(c, item, b64, False, path) for c in e.data}
            return {escape_key(c.name): self._encode(c, item, b64, False, path) for c in e.data}

        kind = self.reg.kind(t)
        if kind == "string":
            return e.data
        if kind == "primitive":
            return self._encode_numeric(e, t, b64, in_pod)
        if kind == "enum":
            n = int(e.data[0])
            names = [k for k, x in self.reg.get(t.base).values.items() if x == n]
            return names[0] if names else n
        if kind == "struct":
            if e.type == 0:
                return None
            return self._encode_fields(e.data, t.base, b64, False)
        if kind == "pod":
            return self._encode_pod(e, t, b64, in_pod)
        if kind == "namedarray":
            return self._encode_namedarray(e, t, b64, in_pod)
        raise CodecError(path, f"cannot encode {t}")

    @staticmethod
    def _index(c):
        return c.number if c.number is not None else int(c.name)

    def _encode_fields(self, children, name, b64, in_pod):
        by_name = {c.name: c for c in children}
        return {f: self._encode(by_name[f], ft, b64, in_pod, f) for f, ft in self.reg.get(name).fields}

    def _encode_numeric(self, e, t, b64, in_pod):
        prim = t.base
        if t.array == "multidim":
            if in_pod:
                dims, a = list(t.length), e.data
            else:
                dims, a = [int(x) for x in e.child("dims").data], e.child("array").data
            arr = {"$b64value": array_to_b64(a, prim)} if b64 else [scalar_to_json(x, prim) for x in a]
            return {"dims": dims, "array": arr}
        if b64:
            return {"$b64value": array_to_b64(e.data, prim)}
        if t.array is None:
            return scalar_to_json(e.data[0], prim)
        return [scalar_to_json(x, prim) for x in e.data]

    def _encode_pod(self, e, t, b64, in_pod):
        if t.array == "multidim":
            if in_pod:
                dims, arr = list(t.length), e
            else:
                dims, arr = [int(x) for x in e.child("dims").data], e.child("array")
            return {"dims": dims, "array": [self._encode_fields(c.data, t.base, b64, True) for c in arr.data]}
        items = [self._encode_fields(c.data, t.base, b64, True) for c in sorted(e.data, key=self._index)]
        return items[0] if t.array is None else items

    def _namedarray_objects(self, flat, name):
        """Split flat numeric elements into namedarray objects"""
        _, k = self.reg.namedarray_layout(name)
        return [self._namedarray_object(flat[i * k:(i + 1) * k], name) for i in range(len(flat) // k)]

    def _namedarray_object(self, flat, name):
        out, pos = {}, 0
        for f, ft in self.reg.get(name).fields:
            if ft.base in NUMERIC:
                if ft.array:
                    out[f] = [scalar_to_json(x, ft.base) for x in flat[pos:pos + ft.count]]
                    pos += ft.count
                else:
                    out[f] = scalar_to_json(flat[pos], ft.base)
                    pos += 1
            else:
                _, k = self.reg.namedarray_layout(ft.base)
                if ft.array:
                    out[f] = [self._namedarray_object(flat[pos + i * k:pos + (i + 1) * k], ft.base)
                              for i in range(ft.count)]
                    pos += k * ft.count
                else:
                    out[f] = self._namedarray_object(flat[pos:pos + k], ft.base)
                    pos += k
            if ft.array == "multidim":
                out[f] = {"dims": list(ft.length), "array": out[f]}
        return out

    def _encode_namedarray(self, e, t, b64, in_pod):
        prim, _ = self.reg.namedarray_layout(t.base)
        if t.array == "multidim":
            if in_pod:
                dims, arr = list(t.length), e
            else:
                dims, arr = [int(x) for x in e.child("dims").data], e.child("array")
            flat = arr.child("array").data
            inner = {"$b64value": array_to_b64(flat, prim)} if b64 else self._namedarray_objects(flat, t.base)
            return {"dims": dims, "array": inner}
        flat = e.child("array").data
        if b64:
            return {"$b64value": array_to_b64(flat, prim)}
        objs = self._namedarray_objects(flat, t.base)
        return objs[0] if t.array is None else objs

    def varvalue_type(self, e: Element) -> TypeDef:
        """The type a varvalue element is written with. Numbers are always arrays, as the bindings report them"""
        t = e.type
        if t == 11:
            return TypeDef("string")
        if t in DTYPES:
            return TypeDef(CODE_TO_NAME_NUMERIC[t], "array", (0,), True)
        if t == 101:
            return TypeDef(e.type_name)
        if t in (102, 103, 108):
            return TypeDef("varvalue", container={102: "map_int32", 103: "map_string", 108: "list"}[t])
        if t in (110, 115):
            return TypeDef(e.type_name, "array", (0,), True)
        if t in (111, 116):
            return TypeDef(e.type_name, "multidim", (), True)
        if t == 117:
            return TypeDef(CODE_TO_NAME_NUMERIC[e.child("array").type], "multidim", (), True)
        raise CodecError("", f"cannot store element type {t} in a varvalue")


CODE_TO_NAME_NUMERIC = {v: k for k, v in NUMERIC.items()}
