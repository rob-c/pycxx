"""A fused multiply-add of what is no number, or makes too large a one, goes on as C's does."""

from __future__ import annotations

import math

import pytest

from pycxx.std import contraction


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_fused_sum_without_a_number_is_answered_as_c_answers_it(sign: float) -> None:
    """Python's own ``fma``, from 3.13, raises for these where a compiled one goes on."""

    def raises(error: type[Exception]):
        def fused(a: float, b: float, c: float) -> float:
            raise error("in fma")

        return fused

    for fused in (contraction.fma, contraction._quiet(raises(ValueError))):
        assert math.isnan(fused(math.inf, 0.0, 1.0))
    for fused in (contraction.fma, contraction._quiet(raises(OverflowError))):
        assert fused(1e200, sign * 1e200, 1.0) == sign * math.inf
    assert contraction._quiet(lambda a, b, c: a * b + c)(2.0, 3.0, 1.0) == 7.0
