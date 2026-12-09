"""robotraconteur_json.dumps and loads: Python values from the bindings to JSON documents and back."""

import json
import random
import re
import zlib

import numpy as np
import pytest
import RobotRaconteur as RR
import RobotRaconteur.RobotRaconteurPython as RRP
from RobotRaconteur import RobotRaconteurPythonUtil as U

import robotraconteur_json as rrjson
from gen import Gen
from robotraconteur_json.element import to_swig
from robotraconteur_json.message_codec import entry_to_json
from test_messages import random_message
from test_roundtrip import PRIMITIVE_TYPES, dumps, named_types

SEEDS = 3
TS3 = "com.robotraconteur.testing.TestService3"
S = {"$schema": rrjson.BASE}


def core_bytes(env, value, t):
    return bytes(RRP.MessageElementToBytes(U.PackMessageElement(value, t, None, env.node)))


def check_type(env, type_str):
    t = rrjson.parse_type(type_str)
    gen = Gen(env.reg, seed=zlib.crc32(type_str.encode()))
    for _ in range(SEEDS):
        j = gen.value(t)
        value = U.UnpackMessageElement(to_swig(env.codec.from_json(j, t)), str(t), None, env.node)
        ref = core_bytes(env, value, str(t))
        for b64 in (False, True):
            text = rrjson.dumps(value, type_str, reg=env.reg, b64=b64)
            doc = json.loads(text)
            env.base.validate(doc)
            assert doc["$type"] == str(t)
            if not b64:
                assert dumps(doc["$value"]) == dumps(j)
            back = rrjson.loads(text, type_str, reg=env.reg)
            assert core_bytes(env, back, str(t)) == ref


@pytest.mark.parametrize("type_str", PRIMITIVE_TYPES + named_types())
def test_value_roundtrip(env, type_str):
    check_type(env, type_str)


def test_registry_from_node(env):
    # Without reg, the types come from the node
    s = env.node.NewStructure(f"{TS3}.teststruct3")
    text = rrjson.dumps(s, f"{TS3}.teststruct3")
    env.base.validate(json.loads(text))
    back = rrjson.loads(text)
    assert core_bytes(env, back, f"{TS3}.teststruct3") == core_bytes(env, s, f"{TS3}.teststruct3")


def test_scalars_and_containers(env):
    assert json.loads(rrjson.dumps(0.1, "double")) == {**S, "$type": "double", "$value": 0.1}
    assert json.loads(rrjson.dumps(float("nan"), "double")) == {**S, "$type": "double", "$value": "NaN"}
    assert json.loads(rrjson.dumps(2**63 - 1, "int64")) == {**S, "$type": "int64", "$value": "9223372036854775807"}
    d = {"$x": "a", "y": "b"}
    assert json.loads(rrjson.dumps(d, "string{string}")) == {**S, "$type": "string{string}",
                                                             "$value": {"%24x": "a", "y": "b"}}
    assert rrjson.loads(rrjson.dumps(d, "string{string}")) == d
    a = rrjson.loads('{"$type": "double", "$b64value": "mpmZmZmZuT8="}')
    assert a == 0.1


def test_varvalue_root(env):
    v = U.VarValue(np.array([1, 2, 3], dtype=np.int32), "int32[]")
    doc = json.loads(rrjson.dumps(v, "varvalue"))
    assert doc == {**S, "$type": "int32[]", "$value": [1, 2, 3]}
    back = rrjson.loads(json.dumps(doc), "varvalue")
    assert back.datatype == "int32[]"
    assert back.data.tolist() == [1, 2, 3]
    assert rrjson.loads(json.dumps(doc)).tolist() == [1, 2, 3]


def test_type_mismatch(env):
    with pytest.raises(rrjson.CodecError):
        rrjson.loads('{"$type": "double", "$value": 1}', "int32")
    with pytest.raises(rrjson.CodecError):
        rrjson.loads('{"$value": 1}')
    with pytest.raises(rrjson.CodecError):
        rrjson.loads('{"$type": "varvalue", "$value": 1}')
    with pytest.raises(TypeError):
        rrjson.dumps(1.0)


def test_robdefs_embedded(env):
    s = env.node.NewStructure(f"{TS3}.teststruct3")
    text = rrjson.dumps(s, f"{TS3}.teststruct3", reg=env.reg, robdefs=True)
    doc = json.loads(text)
    env.base.validate(doc)
    names = [re.search(r"^\s*service\s+(\S+)", x, re.M).group(1) for x in doc["$robotraconteur-robdef"]]
    assert names == ["com.robotraconteur.testing.TestService1", "com.robotraconteur.testing.TestService2", TS3]

    # A new node with none of these types registered can read the document
    node = RR.RobotRaconteurNode()
    node.Init()
    try:
        assert not node.IsServiceTypeRegistered(TS3)
        back = rrjson.loads(text, node=node)
        assert node.IsServiceTypeRegistered(TS3)
        assert core_bytes(env, back, f"{TS3}.teststruct3") == core_bytes(env, s, f"{TS3}.teststruct3")
        # Registered types are not registered again
        rrjson.loads(text, node=node)
    finally:
        node.Shutdown()


def test_robdefs_from_varvalue(env):
    # Types inside varvalues are found too
    pose = rrjson.parse_type("com.robotraconteur.geometry.Pose")
    e = env.codec.from_json(Gen(env.reg, seed=1).value(pose), pose)
    v = U.VarValue(U.UnpackMessageElement(to_swig(e), str(pose), None, env.node), str(pose))
    doc = json.loads(rrjson.dumps({"p": v}, "varvalue{string}", reg=env.reg, robdefs=True))
    assert any(re.search(r"^\s*service\s+com\.robotraconteur\.geometry\s*$", x, re.M)
               for x in doc["$robotraconteur-robdef"])


@pytest.mark.parametrize("ver", [2, 4])
@pytest.mark.parametrize("seed", range(5))
def test_messages(env, ver, seed):
    original = bytes(RRP.MessageToBytes(random_message(env, random.Random(seed), ver), ver))
    m = RRP.MessageFromBytes(original)
    text = rrjson.dumps(m, reg=env.reg)
    env.base.validate(json.loads(text))
    assert json.loads(text)["$type"] == "$message"
    m2 = rrjson.loads(text, "$message", reg=env.reg)
    assert bytes(RRP.MessageToBytes(m2, ver)) == original

    entry = m.entries[0]
    e2 = rrjson.loads(rrjson.dumps(entry, reg=env.reg), reg=env.reg)
    assert isinstance(e2, RRP.MessageEntry)
    assert entry_to_json(e2) == entry_to_json(entry)
    if len(entry.elements):
        el = entry.elements[0]
        el2 = rrjson.loads(rrjson.dumps(el, reg=env.reg), reg=env.reg)
        assert isinstance(el2, RRP.MessageElement)
        # Elements from version 4 messages have flags that MessageElementToBytes cannot write on their own, so compare
        # the JSON, which holds ElementFlags whenever the fields do not imply them
        assert el2.ElementFlags == el.ElementFlags
        assert rrjson.encode(el2, reg=env.reg) == rrjson.encode(el, reg=env.reg)
    with pytest.raises(rrjson.CodecError):
        rrjson.loads(text, "$messageentry", reg=env.reg)



def test_schema_version(env):
    text = rrjson.dumps(1.0, "double", robdefs=True)
    assert text.startswith('{"$schema": "https://robotraconteur.com/schemas/json/1.0/robotraconteur.schema.json", ')
    assert rrjson.load_schema()["$id"] == rrjson.BASE

    def doc(uri):
        return json.dumps({"$schema": uri, "$type": "double", "$value": 2})
    assert rrjson.loads(doc("https://robotraconteur.com/schemas/json/1.7/robotraconteur.schema.json")) == 2.0
    assert rrjson.loads(doc("https://example.com/my-type.schema.json")) == 2.0
    assert rrjson.loads('{"$type": "double", "$value": 2}') == 2.0
    for bad in ["https://robotraconteur.com/schemas/json/2.0/robotraconteur.schema.json",
                "https://robotraconteur.com/schemas/json/1.01/robotraconteur.schema.json",
                "https://robotraconteur.com/schemas/json/robotraconteur.schema.json"]:
        with pytest.raises(rrjson.CodecError):
            rrjson.loads(doc(bad))
    with pytest.raises(rrjson.CodecError):
        rrjson.loads('{"$schema": 1, "$type": "double", "$value": 2}')


POSE = "com.robotraconteur.geometry.Pose"
POSE_OK = {"orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}, "position": {"x": 0.5, "y": 0.0, "z": 1.0}}


def test_unknown_fields_ignored(env):
    # A document from a newer service definition, with fields this one does not have
    newer = {**POSE_OK, "frame": "world", "covariance": [1, 2, {"$x": 1}]}
    t = rrjson.parse_type(POSE)
    assert env.codec.to_json(env.codec.from_json(newer, t), t) == POSE_OK
    rrjson.type_validator(env.reg, t).validate({"$type": POSE, "$value": newer})
    # Namedarrays too
    nt = rrjson.parse_type(f"{TS3}.vector3")
    v = {"x": 1.0, "y": 2.0, "z": 3.0, "w": 4.0}
    assert env.codec.to_json(env.codec.from_json(v, nt), nt) == {"x": 1.0, "y": 2.0, "z": 3.0}
    with pytest.raises(rrjson.CodecError, match="missing field"):
        env.codec.from_json({"orientation": POSE_OK["orientation"], "frame": "world"}, t)


def test_int64_plain_integers(env):
    for prim, v in [("int64", 5), ("int64", -(2**53 - 1)), ("uint64", 2**53 - 1), ("int64[]", [1, "2", -3])]:
        doc = {"$type": prim, "$value": v}
        rrjson.base_validator().validate(doc)
        rrjson.type_validator(env.reg, prim).validate(doc)
        back = rrjson.decode(doc)
        expect = [int(x) for x in v] if isinstance(v, list) else v
        assert (back.tolist() if hasattr(back, "tolist") else back) == expect
        # Writers still write strings
        assert json.loads(rrjson.dumps(back, prim))["$value"] == ([str(x) for x in expect] if isinstance(v, list)
                                                                  else str(expect))


def nested_lists(depth):
    """A varvalue{list} document whose JSON is nested depth deep"""
    v = []
    for _ in range((depth - 2) // 2):
        v = [{"$type": "varvalue{list}", "$value": v}]
    return {"$type": "varvalue{list}", "$value": v}


def json_depth(x):
    deepest, stack = 0, [(x, 1)]
    while stack:
        y, d = stack.pop()
        if isinstance(y, (dict, list)):
            deepest = max(deepest, d)
            stack.extend((z, d + 1) for z in (y.values() if isinstance(y, dict) else y))
    return deepest


def test_depth_limit(env):
    ok = nested_lists(512)
    assert json_depth(ok) == 512
    rrjson.decode(ok)
    rrjson.loads(json.dumps(ok))
    deep = nested_lists(514)
    assert json_depth(deep) == 514
    with pytest.raises(rrjson.CodecError, match="nested"):
        rrjson.decode(deep)
    with pytest.raises(rrjson.CodecError, match="nested"):
        rrjson.loads(json.dumps(deep))
    # Far too deep for a recursive parser: still a CodecError, not a crash
    with pytest.raises(rrjson.CodecError):
        rrjson.loads('{"$type": "varvalue{list}", "$value": ' + "[" * 100000 + "]" * 100000 + "}")
    # Message elements too
    el = {"ElementName": "a", "ElementType": 0, "Data": None}
    for _ in range(300):
        el = {"ElementName": "a", "ElementType": 108, "Data": [el]}
    with pytest.raises(rrjson.CodecError, match="nested"):
        rrjson.decode({"$type": "$messageelement", "$value": el})


def test_duplicate_keys(env):
    with pytest.raises(rrjson.CodecError, match="duplicate"):
        rrjson.loads('{"$type": "double", "$value": 1, "$value": 2}')
    with pytest.raises(rrjson.CodecError, match="duplicate"):
        rrjson.loads('{"$type": "double{string}", "$value": {"a": 1, "a": 2}}')


def test_unpaired_surrogates(env):
    for text in ['{"$type": "string", "$value": "a\\ud800b"}', '{"$type": "string{string}", "$value": {"\\udc00": "x"}}',
                 '{"$type": "$messageelement", "$value": {"ElementName": "\\ud800", "ElementType": 0, "Data": null}}']:
        with pytest.raises(rrjson.CodecError, match="surrogate"):
            rrjson.loads(text)
    # A surrogate pair is a valid character
    assert rrjson.loads('{"$type": "string", "$value": "\\ud83e\\udd16"}') == "\U0001F916"


# Rules from the reference codec refinements: enum names, single rounding, flat multidim pod fields,
# no $b64value in namedarray fields, and metadata in message Data envelopes

ENUM = f"{TS3}.testenum1"


def test_enum_written_as_name(env):
    t = rrjson.parse_type(ENUM)
    for n, expect in [(0, "value1"), (-1, "anothervalue"), (0x11, "hexval2"), (12345, 12345)]:
        e = env.codec.from_json(n, t)
        assert env.codec.to_json(e, t) == expect
    # Readers accept the name, the number and the object form, and use the number if both are given
    for v in ["value2", 1, {"value": 1}, {"value": 1, "name": "value2"}, {"value": 1, "name": "value3"}]:
        assert env.codec.to_json(env.codec.from_json(v, t), t) == "value2"
        rrjson.type_validator(env.reg, t).validate({"$type": ENUM, "$value": v})
    assert json.loads(rrjson.dumps(16, ENUM, reg=env.reg))["$value"] == "hexval1"


def test_single_rounded_once(env):
    # Rounding to double first gives exactly 1 + 2**-24, which then rounds to even, 1.0
    text = json.dumps({**S, "$type": "single", "$value": 0}).replace("0}", "1.000000059604644775390626}")
    assert float(rrjson.loads(text)) == 1 + 2**-23
    assert float(rrjson.loads(text.replace("626}", "624}"))) == 1.0
    # Double is unaffected
    assert rrjson.loads(text.replace('"single"', '"double"')) == 1.000000059604644775390626
    # Signed zero, overflow and the largest single
    assert str(float(rrjson.loads(text.replace("1.000000059604644775390626", "-0.0")))) == "-0.0"
    assert float(rrjson.loads(text.replace("1.000000059604644775390626", "-1e39"))) == float("-inf")
    biggest = float(np.finfo(np.float32).max)
    assert float(rrjson.loads(text.replace("1.000000059604644775390626", "3.4028235e38"))) == biggest
    # Every single round trips through its shortest decimal
    r = random.Random(1)
    for _ in range(2000):
        x = np.uint32(r.getrandbits(32)).view(np.float32)
        if not np.isfinite(x):
            continue
        s = np.format_float_positional(x, unique=True) if abs(x) < 1e16 else np.format_float_scientific(x, unique=True)
        assert rrjson.value_codec.decimal_to_single(rrjson.value_codec.Decimal(s)) == float(x)


def flatten(md):
    return md["array"]


def b64_of(env, v, type_str):
    t = rrjson.parse_type(type_str)
    return env.codec.to_json(env.codec.from_json(v, t), t, b64=True)["$b64value"]


def test_pod_flat_multidim_fields(env):
    t = rrjson.parse_type(f"{TS3}.testpod1")
    j = Gen(env.reg, seed=5).value(t)
    ref = env.codec.to_json(env.codec.from_json(j, t), t)
    v = rrjson.type_validator(env.reg, t)
    for d4, s4, t4 in [
        (flatten(j["d4"]), flatten(j["s4"]), flatten(j["t4"])),
        ({"$value": flatten(j["d4"]), "$units": "m"}, {"$value": flatten(j["s4"])}, {"$value": flatten(j["t4"])}),
        ({"$b64value": b64_of(env, flatten(j["d4"]), "double[]")},
         flatten(j["s4"]),
         {"$b64value": b64_of(env, flatten(j["t4"]), f"{TS3}.transform[]")}),
    ]:
        flat = {**j, "d4": d4, "s4": s4, "t4": t4}
        # Writers still write dims, and the value is the same
        assert env.codec.to_json(env.codec.from_json(flat, t), t) == ref
        v.validate({"$type": str(t), "$value": flat})
    with pytest.raises(rrjson.CodecError, match="9"):
        env.codec.from_json({**j, "d4": flatten(j["d4"])[:-1]}, t)
    with pytest.raises(rrjson.CodecError, match="does not match"):
        env.codec.from_json({**j, "d4": {"$type": "double[9]", "$value": flatten(j["d4"])}}, t)


def test_namedarray_field_b64_rejected(env):
    t = rrjson.parse_type(f"{TS3}.transform")
    j = Gen(env.reg, seed=2).value(t)
    b64 = json.loads(rrjson.dumps(np.zeros(4), "double[]", b64=True))["$b64value"]
    bad = {**j, "rotation": {"$b64value": b64}}
    with pytest.raises(rrjson.CodecError, match="b64value is not allowed"):
        env.codec.from_json(bad, t)
    assert not rrjson.type_validator(env.reg, t).is_valid({"$type": str(t), "$value": bad})
    # Envelopes with $value, for metadata, are still allowed
    ok = {**j, "rotation": {"$value": j["rotation"], "$note": "unit"}}
    assert env.codec.to_json(env.codec.from_json(ok, t), t) == env.codec.to_json(env.codec.from_json(j, t), t)


def test_message_data_metadata(env):
    e = env.codec.from_json([1.5, 2.5], rrjson.parse_type("double[]"))
    j = rrjson.element_to_json(e, b64=True)
    assert set(j["Data"]) == {"$b64value"}
    j["Data"]["$units"] = "m"
    doc = {**S, "$type": "$messageelement", "$value": j}
    rrjson.base_validator().validate(doc)
    assert rrjson.element_from_json(j).data.tolist() == [1.5, 2.5]
    for bad in ("$type", "$value"):
        j2 = {**j, "Data": {**j["Data"], bad: "double[]"}}
        with pytest.raises(rrjson.CodecError, match="Data envelope"):
            rrjson.element_from_json(j2)
        assert not rrjson.base_validator().is_valid({**doc, "$value": j2})
