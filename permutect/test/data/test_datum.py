import pytest

from permutect.data.datum import FLOAT_DTYPE
from permutect.data.datum import INTEGER_DTYPE
from permutect.data.datum import LARGE_INTEGER_DTYPE
from permutect.data.datum import count_scalar_slots

INT_DTYPES = (INTEGER_DTYPE, LARGE_INTEGER_DTYPE)


def test_a_uint32_takes_two_int16_slots_and_floats_have_their_own():
    layout = [(INTEGER_DTYPE, 0), (LARGE_INTEGER_DTYPE, 1), (FLOAT_DTYPE, 0)]
    assert count_scalar_slots(layout, INT_DTYPES) == 3
    assert count_scalar_slots(layout, (FLOAT_DTYPE,)) == 1


@pytest.mark.parametrize(
    "layout",
    [
        [(INTEGER_DTYPE, 0), (LARGE_INTEGER_DTYPE, 1), (INTEGER_DTYPE, 2)],  # the uint32 overlaps the next field
        [(INTEGER_DTYPE, 0), (INTEGER_DTYPE, 2)],  # a gap
        [(INTEGER_DTYPE, 1)],  # not starting at 0
    ],
)
def test_overlaps_and_gaps_are_errors(layout):
    with pytest.raises(ValueError, match="overlap or leave gaps"):
        count_scalar_slots(layout, INT_DTYPES)
