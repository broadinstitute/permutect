import numpy as np
import torch

from permutect.data.datum import DEFAULT_CPU_FLOAT
from permutect.data.datum import DEFAULT_GPU_FLOAT
from permutect.metrics.posterior_result import PosteriorResultTable


def test_the_table_holds_the_posterior_models_values_exactly():
    # every float column is at least as wide as the posterior model's dtype on any device, so storing doesn't round
    table = PosteriorResultTable(embedding_dimension=3)
    try:
        model_dtypes = [torch.empty(0, dtype=dtype).numpy().dtype for dtype in (DEFAULT_CPU_FLOAT, DEFAULT_GPU_FLOAT)]
        float_columns = [name for name in table.dtype.names if np.issubdtype(table.dtype[name].base, np.floating)]
        assert "posterior_probabilities" in float_columns
        for name in float_columns:
            for model_dtype in model_dtypes:
                assert np.can_cast(model_dtype, table.dtype[name].base, casting="safe"), name
    finally:
        table.close()
