"""Tests for Bonus S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


def test_valid_json_net_quantity():
    assert parse_json_net_quantity('{"net_quantity": 135}') == 135
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('{"reasoning": "120+45-30", "net_quantity": -24}', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


def test_rejects_duplicate_keys():
    assert parse_json_net_quantity('{"net_quantity": 10, "net_quantity": 12}') is None
    assert verify_json_net_quantity('{"net_quantity": 10, "net_quantity": 12}', "12") == 0.0
    assert verify_json_net_quantity('{"meta": {"a": 1, "a": 2}, "net_quantity": 12}', "12") == 0.0


@pytest.mark.parametrize(
    "payload,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": 12.0}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": 13}', "12"),
        ('{"answer": 12}', "12"),
        ('[12]', "12"),
        ('{"net_quantity": 12', "12"),
    ],
)
def test_rejects_bool_wrong_type_and_wrong_value(payload, answer):
    assert verify_json_net_quantity(payload, answer) == 0.0


def test_rejects_truncated():
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=True) == 0.0
