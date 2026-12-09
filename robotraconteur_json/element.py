"""A plain Python message element tree, and conversion to and from the Python bindings.

The value codec works on Element only. The bridge functions are the only code that touches SWIG objects.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import RobotRaconteur.RobotRaconteurPython as RRP
from RobotRaconteur import RobotRaconteurPythonUtil as U

from .types import CODE_TO_NAME

# Element types whose data is a list of nested elements
NESTED = {101, 102, 103, 108, 109, 110, 111, 115, 116, 117}

DTYPES = {
    1: np.dtype("<f8"), 2: np.dtype("<f4"), 3: np.dtype("i1"), 4: np.dtype("u1"), 5: np.dtype("<i2"),
    6: np.dtype("<u2"), 7: np.dtype("<i4"), 8: np.dtype("<u4"), 9: np.dtype("<i8"), 10: np.dtype("<u8"),
    12: np.dtype("<c16"), 13: np.dtype("<c8"), 14: np.dtype("?"),
}

# Element flags
NAME_STR, NAME_CODE, NUMBER, TYPE_NAME_STR, TYPE_NAME_CODE, META_INFO, EXTENDED = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x80
# The flags the Python bindings give elements: the version 2 compatible flags
V2_NAMED = NAME_STR | TYPE_NAME_STR | META_INFO
V2_NUMBERED = NUMBER | TYPE_NAME_STR | META_INFO


@dataclass
class Element:
    type: int
    data: object = None                 # None, numpy array, str, or list of Element
    name: Optional[str] = None
    number: Optional[int] = None
    type_name: str = ""
    flags: Optional[int] = None         # None: V2_NAMED or V2_NUMBERED, as the bindings do
    name_code: Optional[int] = None
    type_name_code: Optional[int] = None
    meta_data: str = ""
    extended: bytes = b""

    def child(self, name):
        for c in self.data:
            if c.name == name:
                return c
        raise KeyError(f"element has no {name!r}")


def to_swig(e: Element):
    m = RRP.MessageElement()
    if e.name is not None:
        m.ElementName = e.name
    if e.number is not None:
        m.ElementNumber = e.number
    if e.name_code is not None:
        m.ElementNameCode = e.name_code
    if e.type_name_code is not None:
        m.ElementTypeNameCode = e.type_name_code
    m.ElementType = e.type
    m.ElementTypeName = e.type_name
    m.MetaData = e.meta_data
    if e.extended:
        ext = RRP.vector_uint8_t()
        for b in e.extended:
            ext.append(b)
        m.Extended = ext
    if e.type in NESTED:
        v = RRP.vectorptr_messageelement()
        for c in e.data:
            v.append(to_swig(c))
        m.SetData(RRP.MessageElementNestedElementList(e.type, e.type_name, v))
    elif e.type == 11:
        m.SetData(U.PackMessageElement(e.data, "string").GetData())
    elif e.type != 0:
        a = np.ascontiguousarray(e.data, dtype=DTYPES[e.type])
        m.SetData(U.PackMessageElement(a, CODE_TO_NAME[e.type] + "[]").GetData())
    # UpdateData would compute sizes for message version 2, which fails for elements with version 4 flags.
    # Serialization computes the sizes, so only the count is set here
    if e.type in NESTED:
        m.DataCount = len(e.data)
    elif e.type == 11:
        m.DataCount = len(e.data.encode("utf-8"))
    elif e.type != 0:
        m.DataCount = len(e.data)
    if e.flags is not None:
        m.ElementFlags = e.flags
    else:
        m.ElementFlags = V2_NUMBERED if e.number is not None and e.name is None else V2_NAMED
    return m


def from_swig(m) -> Element:
    flags = m.ElementFlags
    t = m.ElementType
    d = m.GetData()
    type_name = m.ElementTypeName
    if t in NESTED:
        nl = RRP.MessageElementDataUtil.ToMessageElementNestedElementList(d)
        type_name = type_name or nl.TypeName
        els = nl.Elements
        data = [from_swig(els[i]) for i in range(len(els))]
    elif t == 0:
        data = None
    elif t == 11:
        data = U.UnpackMessageElement(m, "string")
    else:
        arr = RRP.MessageElementDataUtil.ToRRBaseArray(d)
        data = U.UnpackFromRRArray(arr)
        if t != 11:
            data = np.ascontiguousarray(data, dtype=DTYPES[t]).reshape(-1)
    ext = m.Extended
    return Element(
        type=t, data=data,
        name=m.ElementName if flags & NAME_STR else None,
        number=m.ElementNumber if flags & NUMBER else None,
        type_name=type_name,
        flags=flags,
        name_code=m.ElementNameCode if flags & NAME_CODE else None,
        type_name_code=m.ElementTypeNameCode if flags & TYPE_NAME_CODE else None,
        meta_data=m.MetaData,
        extended=bytes(ext[i] for i in range(len(ext))),
    )


def to_bytes(e: Element) -> bytes:
    """The element serialized by the core, in message version 2 format"""
    return bytes(RRP.MessageElementToBytes(to_swig(e)))


def normalize(m):
    """Serialize and read back a SWIG element, so that derived fields such as type names are filled in"""
    return RRP.MessageElementFromBytes(RRP.MessageElementToBytes(m))
