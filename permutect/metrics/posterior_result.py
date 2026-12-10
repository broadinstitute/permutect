import numpy as np

from permutect.data.position_table import PositionTable
from permutect.utils.enums import Call

# the posterior model's dtype on every device (misc_utils.float_dtype), which the table's values hold exactly
VALUE_DTYPE = np.float32


class PosteriorResultTable(PositionTable):
    """
    The posterior results of the data, one row per datum, on disk: the results of the posterior model and other things
    that go into the VCF and the TensorBoard analysis.  The rows are sorted like a VCF sorted by position, and each
    record's row is found in one pass alongside it, the last appended of several with the same keys, as when the results
    were kept in a dict.

    The values that go into the VCF are VALUE_DTYPE, which holds the posterior model's values exactly, so that the VCF
    is the same as when they were kept in memory as Python floats.
    """

    def __init__(self, embedding_dimension: int):
        num_calls = len(Call)
        super().__init__(
            [
                ("posterior_probabilities", VALUE_DTYPE, (num_calls,)),
                ("log_priors", VALUE_DTYPE, (num_calls,)),
                ("spectra_lls", VALUE_DTYPE, (num_calls,)),
                ("normal_lls", VALUE_DTYPE, (num_calls,)),
                ("error_probability", VALUE_DTYPE),
                ("artifact_logit", VALUE_DTYPE),
                # the call of greatest posterior probability other than the passing call, the variant's filter if it's
                # called as an error
                ("error_call", np.int64),
                # given a read orientation model, the error probability and error call as if SEQ_ERROR had Mutect2's
                # likelihood alone, without damage; otherwise unused
                ("error_probability_without_damage", VALUE_DTYPE),
                ("error_call_without_damage", np.int64),
                ("embedding", np.float32, (embedding_dimension,)),
                # the embedding of a twin simulated from the feature clustering model, and the component it came from
                ("simulated_embedding", np.float32, (embedding_dimension,)),
                ("simulated_component", np.int64),
                ("label", np.int64),
                ("alt_count", np.int64),
                ("depth", np.int64),
                ("variant_type", np.int64),
            ]
        )
