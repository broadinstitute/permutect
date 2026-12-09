import numpy as np
import pytest

from permutect.data.datum import FLOAT_DTYPE
from permutect.data.datum import INTEGER_DTYPE
from permutect.data.datum import LARGE_INTEGER_DTYPE
from permutect.data.datum import count_scalar_slots
from permutect.data.datum import gatk_variant_features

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


def test_gatk_variant_features_of_lowercase_bases_are_those_of_uppercase():
    # as in a soft-masked reference: lowercase bases were encoded as T
    lowercase, uppercase = gatk_variant_features("ctaagAaac", "g", "t"), gatk_variant_features("CTAAGAAAC", "G", "T")
    assert all(np.array_equal(lower, upper) for lower, upper in zip(lowercase, uppercase))


def test_gatk_variant_features_of_a_symbolic_allele_are_an_error():
    with pytest.raises(ValueError):
        gatk_variant_features("CTAAGAAAC", "G", "*")
    # N, as at a gap in the reference, is not
    gatk_variant_features("CTAANAAAC", "N", "T")
