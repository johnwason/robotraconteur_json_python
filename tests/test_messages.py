"""Messages: core bytes -> core message -> $message JSON -> message -> core bytes, for message versions 2 and 4."""

import json
import random

import pytest
import RobotRaconteur.RobotRaconteurPython as RRP

from gen import Gen
from robotraconteur_json.element import to_swig
from robotraconteur_json.message_codec import message_from_json, message_to_json
from robotraconteur_json.types import parse_type

TYPES = ["double[]", "string", "varvalue{string}", "com.robotraconteur.testing.TestService3.teststruct3",
         "com.robotraconteur.testing.TestService3.testpod1[2]", "com.robotraconteur.testing.TestService3.transform[*]",
         "com.robotraconteur.geometry.Pose", "uint8[]"]

V2_HEADER = 0x01 | 0x02 | 0x10 | 0x40
V2_ENTRY = 0x01 | 0x04 | 0x10 | 0x20 | 0x40


def random_message(env, r: random.Random, ver):
    gen = Gen(env.reg, seed=r.randint(0, 2**31))
    m = RRP.Message()
    m.header = RRP.MessageHeader()
    h = m.header
    h.SenderNodeID = RRP.NodeID.NewUniqueID()
    h.ReceiverNodeID = RRP.NodeID.NewUniqueID()
    h.SenderNodeName = r.choice(["", "reynard", "node.name_1"])
    h.ReceiverNodeName = r.choice(["", "client"])
    h.SenderEndpoint = r.randint(0, 2**32 - 1)
    h.ReceiverEndpoint = r.randint(0, 2**32 - 1)
    h.MetaData = r.choice(["", "key: value\n"])
    h.MessageID = r.randint(0, 2**16 - 1)
    h.MessageResID = r.randint(0, 2**16 - 1)
    if ver == 4:
        h.Priority = r.randint(0, 2**16 - 1)
        if r.random() < 0.5:
            ext = RRP.vector_uint8_t()
            for b in r.randbytes(r.randint(1, 8)):
                ext.append(b)
            h.Extended = ext
    for i in range(r.randint(1, 3)):
        e = RRP.MessageEntry()
        e.EntryType = r.choice([1111, 1112, 1121, 1122, 1131, 1161])
        e.ServicePath = r.choice(["reynard", "robot.tool[a%2eb]"])
        e.MemberName = r.choice(["state", "drive", ""])
        e.RequestID = r.randint(0, 2**32 - 1)
        e.Error = r.choice([0, 0, 13, 100])
        e.MetaData = r.choice(["", "meta"])
        if ver == 4:
            e.MemberNameCode = r.randint(0, 1000)
        for k in range(r.randint(0, 3)):
            t = parse_type(r.choice(TYPES))
            el = env.codec.from_json(gen.value(t), t)
            el.name = f"p{k}"
            e.elements.append(to_swig(el))
        e.EntryFlags = V2_ENTRY if ver == 2 else (r.randint(0, 255) & ~0x02) | 0x01
        m.entries.append(e)
    if ver == 2:
        h.MessageFlags = V2_HEADER
    else:
        # Random header flags, without the string table, which the bindings do not expose
        h.MessageFlags = r.randint(0, 255) & ~0x20 | (0x40 if len(m.entries) > 1 else 0)
    return m


@pytest.mark.parametrize("ver", [2, 4])
@pytest.mark.parametrize("seed", range(40))
def test_message_roundtrip(env, ver, seed):
    r = random.Random(seed * 10 + ver)
    original = bytes(RRP.MessageToBytes(random_message(env, r, ver), ver))
    m = RRP.MessageFromBytes(original)
    for b64 in (False, True):
        j = message_to_json(m, b64=b64)
        text = json.dumps({"$type": "$message", "$value": j}, allow_nan=False)
        env.base.validate(json.loads(text))
        m2 = message_from_json(json.loads(text)["$value"])
        assert bytes(RRP.MessageToBytes(m2, ver)) == original
