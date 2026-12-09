"""The $message, $messageentry and $messageelement forms.

A field is written when its flag is set, so the flags can usually be derived from the fields present, and are only
written when they cannot. With compact=True, empty strings are left out for readability; the message then reads
back the same, but version 4 serialization may differ, since it depends on the flags.
"""

import base64

import RobotRaconteur.RobotRaconteurPython as RRP

from .element import (DTYPES, EXTENDED, META_INFO, NAME_CODE, NAME_STR, NESTED, NUMBER, TYPE_NAME_CODE,
                      TYPE_NAME_STR, Element, from_swig, to_swig)
from .types import CODE_TO_NAME
from .value_codec import CodecError, array_to_b64, b64_to_array, check_json, scalar_from_json, scalar_to_json

SENDABLE = set(range(0, 15)) | NESTED


# ---------------- elements ----------------

def element_flags(j):
    f = 0
    for key, bit in (("ElementName", NAME_STR), ("ElementNameCode", NAME_CODE), ("ElementNumber", NUMBER),
                     ("ElementTypeName", TYPE_NAME_STR), ("ElementTypeNameCode", TYPE_NAME_CODE),
                     ("MetaData", META_INFO), ("Extended", EXTENDED)):
        if key in j:
            f |= bit
    return f


def element_to_json(e: Element, b64=False, compact=False):
    flags = e.flags if e.flags is not None else element_flags_of(e)
    j = {}
    if flags & NAME_STR and not (compact and e.name in (None, "") and e.number is not None):
        j["ElementName"] = e.name or ""
    if flags & NAME_CODE:
        j["ElementNameCode"] = e.name_code
    if flags & NUMBER:
        j["ElementNumber"] = e.number
    j["ElementType"] = e.type
    if flags & TYPE_NAME_STR and not (compact and not e.type_name):
        j["ElementTypeName"] = e.type_name
    if flags & TYPE_NAME_CODE:
        j["ElementTypeNameCode"] = e.type_name_code
    if flags & META_INFO and not (compact and not e.meta_data):
        j["MetaData"] = e.meta_data
    if flags & EXTENDED:
        j["Extended"] = base64.b64encode(e.extended).decode()
    if not compact and element_flags(j) != flags:
        j = {"ElementFlags": flags, **j}
    if e.type in NESTED:
        j["Data"] = [element_to_json(c, b64, compact) for c in e.data]
    elif e.type == 0:
        j["Data"] = None
    elif e.type == 11:
        j["Data"] = e.data
    else:
        prim = CODE_TO_NAME[e.type]
        j["Data"] = {"$b64value": array_to_b64(e.data, prim)} if b64 else [scalar_to_json(x, prim) for x in e.data]
    return j


def element_flags_of(e: Element):
    f = 0
    if e.name is not None:
        f |= NAME_STR
    if e.number is not None:
        f |= NUMBER
    if e.type_name:
        f |= TYPE_NAME_STR
    if e.meta_data:
        f |= META_INFO
    if e.extended:
        f |= EXTENDED
    return f


def element_from_json(j, path="", v2=False) -> Element:
    """With v2, elements without ElementFlags get the version 2 flags, which version 2 serialization needs"""
    check_json(j, path)
    return _element_from_json(j, path, v2)


def _element_from_json(j, path, v2) -> Element:
    if not isinstance(j, dict):
        raise CodecError(path, "expected a message element object")
    t = j.get("ElementType")
    if t not in SENDABLE:
        raise CodecError(path, f"invalid ElementType {t!r}")
    if "ElementName" in j and "ElementNumber" in j:
        raise CodecError(path, "an element has a name or a number, not both")
    if "Data" not in j:
        raise CodecError(path, "missing Data")
    d = j["Data"]
    if t in NESTED:
        if not isinstance(d, list):
            raise CodecError(path, "expected a list of elements")
        data = [_element_from_json(c, f"{path}.Data[{i}]", v2) for i, c in enumerate(d)]
    elif t == 0:
        if d is not None:
            raise CodecError(path, "void Data must be null")
        data = None
    elif t == 11:
        if not isinstance(d, str):
            raise CodecError(path, "string Data must be a string")
        data = d
    else:
        prim = CODE_TO_NAME[t]
        if isinstance(d, dict) and "$b64value" in d:
            # Metadata keys are allowed, as in any envelope, but not $value or $type: ElementType gives the type
            bad = [k for k in d if not k.startswith("$") or k in ("$value", "$type")]
            if bad:
                raise CodecError(path, f"Data envelope cannot hold {bad[0]!r}")
            data = b64_to_array(d["$b64value"], prim, path)
        elif isinstance(d, list):
            import numpy as np
            data = np.array([scalar_from_json(x, prim, f"{path}.Data[{i}]") for i, x in enumerate(d)],
                            dtype=DTYPES[t])
        else:
            raise CodecError(path, "numeric Data must be an array or $b64value")
    return Element(
        type=t, data=data, name=j.get("ElementName"), number=j.get("ElementNumber"),
        type_name=j.get("ElementTypeName", ""), flags=j.get("ElementFlags", None if v2 else element_flags(j)),
        name_code=j.get("ElementNameCode"), type_name_code=j.get("ElementTypeNameCode"),
        meta_data=j.get("MetaData", ""), extended=base64.b64decode(j.get("Extended", "")),
    )


# ---------------- entries ----------------

ENTRY_FIELDS = (("ServicePath", 0x01), ("MemberName", 0x04), ("MemberNameCode", 0x08), ("RequestID", 0x10),
                ("Error", 0x20), ("MetaData", 0x40), ("Extended", 0x80))


def entry_to_json(m, b64=False, compact=False):
    flags = m.EntryFlags
    j = {"EntryType": m.EntryType}
    if flags & 0x01:
        j["ServicePath"] = m.ServicePath
    if flags & 0x04:
        j["MemberName"] = m.MemberName
    if flags & 0x08:
        j["MemberNameCode"] = m.MemberNameCode
    if flags & 0x10:
        j["RequestID"] = m.RequestID
    if flags & 0x20 and not (compact and m.Error == 0):
        j["Error"] = m.Error
    if flags & 0x40 and not (compact and not m.MetaData):
        j["MetaData"] = m.MetaData
    if flags & 0x80:
        j["Extended"] = base64.b64encode(bytes(m.Extended[i] for i in range(len(m.Extended)))).decode()
    derived = sum(bit for key, bit in ENTRY_FIELDS if key in j)
    if not compact and derived != flags:
        j = {"EntryFlags": flags, **j}
    els = m.elements
    j["Elements"] = [element_to_json(from_swig(els[i]), b64, compact) for i in range(len(els))]
    return j


def entry_from_json(j):
    check_json(j)
    return _entry_from_json(j)


def _entry_from_json(j):
    m = RRP.MessageEntry()
    m.EntryType = j["EntryType"]
    for key in ("ServicePath", "MemberName", "MetaData"):
        if key in j:
            setattr(m, key, j[key])
    for key in ("MemberNameCode", "RequestID", "Error"):
        if key in j:
            setattr(m, key, j[key])
    if "Extended" in j:
        m.Extended = _vec(base64.b64decode(j["Extended"]))
    for i, e in enumerate(j["Elements"]):
        m.elements.append(to_swig(_element_from_json(e, f"Elements[{i}]", False)))
    m.EntryFlags = j.get("EntryFlags", sum(bit for key, bit in ENTRY_FIELDS if key in j))
    return m


# ---------------- messages ----------------

HEADER_FIELDS = ((0x01, ("SenderNodeID", "ReceiverNodeID", "SenderNodeName", "ReceiverNodeName")),
                 (0x02, ("SenderEndpoint", "ReceiverEndpoint")), (0x04, ("Priority",)),
                 (0x10, ("MetaData", "MessageID", "MessageResID")), (0x80, ("Extended",)))
MULTIPLE_ENTRIES = 0x40


def _header_flags(h, entry_count):
    f = 0
    for bit, keys in HEADER_FIELDS:
        if any(k in h for k in keys):
            f |= bit
    if entry_count != 1:
        f |= MULTIPLE_ENTRIES
    return f


def message_to_json(m, b64=False, compact=False):
    h = m.header
    flags = h.MessageFlags
    j = {}
    if flags & 0x01:
        j["SenderNodeID"] = h.SenderNodeID.ToString()
        j["ReceiverNodeID"] = h.ReceiverNodeID.ToString()
        j["SenderNodeName"] = h.SenderNodeName
        j["ReceiverNodeName"] = h.ReceiverNodeName
    if flags & 0x02:
        j["SenderEndpoint"] = h.SenderEndpoint
        j["ReceiverEndpoint"] = h.ReceiverEndpoint
    if flags & 0x04:
        j["Priority"] = h.Priority
    if flags & 0x10:
        j["MetaData"] = h.MetaData
        j["MessageID"] = h.MessageID
        j["MessageResID"] = h.MessageResID
    if flags & 0x80:
        j["Extended"] = base64.b64encode(bytes(h.Extended[i] for i in range(len(h.Extended)))).decode()
    entries = m.entries
    if _header_flags(j, len(entries)) != flags:
        j = {"MessageFlags": flags, **j}
    return {"Header": j, "Entries": [entry_to_json(entries[i], b64, compact) for i in range(len(entries))]}


def message_from_json(j):
    check_json(j)
    return _message_from_json(j)


def _message_from_json(j):
    m = RRP.Message()
    m.header = RRP.MessageHeader()
    h = m.header
    hj = j["Header"]
    for key in ("SenderNodeID", "ReceiverNodeID"):
        if key in hj:
            setattr(h, key, RRP.NodeID(hj[key]))
    for key in ("SenderNodeName", "ReceiverNodeName", "MetaData"):
        if key in hj:
            setattr(h, key, hj[key])
    for key in ("SenderEndpoint", "ReceiverEndpoint", "Priority", "MessageID", "MessageResID"):
        if key in hj:
            setattr(h, key, hj[key])
    if "Extended" in hj:
        h.Extended = _vec(base64.b64decode(hj["Extended"]))
    for e in j["Entries"]:
        m.entries.append(_entry_from_json(e))
    h.MessageFlags = hj.get("MessageFlags", _header_flags(hj, len(j["Entries"])))
    return m


def _vec(b):
    v = RRP.vector_uint8_t()
    for x in b:
        v.append(x)
    return v
