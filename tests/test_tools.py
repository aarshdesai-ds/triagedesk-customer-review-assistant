"""Offline tests for the follow-up agent's tools. No model calls."""

import pytest

from triagedesk.agents.tools import calculate, lookup_product

INVALID = "Invalid expression. Use numbers and + - * / ( ) only."


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("24 - 20", "4"),
        ("(3 + 2) * 4", "20"),
        ("'7 * 6'", "42"),  # surrounding quotes are stripped
    ],
)
def test_calculate_valid(expression, expected):
    assert calculate.invoke({"expression": expression}) == expected


@pytest.mark.parametrize("expression", ["2 ** 8", "ten - 2"])
def test_calculate_rejects_power_and_words(expression):
    assert calculate.invoke({"expression": expression}) == INVALID


@pytest.mark.parametrize("expression", ["5 / 0", "1 +"])
def test_calculate_reports_errors_without_crashing(expression):
    assert calculate.invoke({"expression": expression}) == (
        f"Could not calculate '{expression}'. Check the expression and try again."
    )


@pytest.mark.parametrize("name", ["AeroBlend 500", "aeroblend", '"aeroblend 500"'])
def test_lookup_product_matches_partial_and_quoted_names(name):
    assert lookup_product.invoke({"product_name": name}) == (
        "AeroBlend 500 Blender | category: kitchen | price: Rs. 3999 | warranty: 24 months | in stock: yes"
    )


def test_lookup_product_unknown_lists_available_products():
    result = lookup_product.invoke({"product_name": "Toaster X"})
    assert result.startswith("No product found matching Toaster X.")
    assert "AeroBlend 500 Blender" in result


@pytest.mark.parametrize("name", ["", "   "])
def test_lookup_product_empty_name(name):
    assert lookup_product.invoke({"product_name": name}) == "please give a product name"
