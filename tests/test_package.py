import json
import os

import pytest

import robotraconteur_json as rrjson
from conftest import DRAFT_SCHEMA


def test_bundled_schema_matches_draft():
    if not os.path.exists(DRAFT_SCHEMA):
        pytest.skip(f"draft schema not found at {DRAFT_SCHEMA}")
    assert rrjson.load_schema() == json.load(open(DRAFT_SCHEMA, encoding="utf-8"))


def test_installed_package_is_used():
    # The tests must exercise the installed wheel, not the source tree
    assert "site-packages" in rrjson.__file__


def test_public_api(env):
    doc = {"$type": "int32[]", "$value": [1, 2, 3]}
    rrjson.base_validator().validate(doc)
    rrjson.type_validator(env.reg, "int32[]").validate(doc)
    e = env.codec.from_json(doc["$value"], rrjson.parse_type("int32[]"))
    assert env.codec.to_json(e, rrjson.parse_type("int32[]")) == [1, 2, 3]
