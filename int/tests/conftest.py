"""Default the test suite to the CPU JAX backend.

The suite is numeric-parity heavy and must not depend on (or fight over) the
TPU — concurrent TPU users make XLA compiles segfault and bf16/TPU numerics
trip fp32 tolerances. Tests that genuinely need a TPU (splash attention) carry
their own ``requires_tpu`` skip marker; run those with ``JAX_PLATFORMS=tpu``
(or unset) explicitly.

Must run before JAX picks a backend, hence a conftest at collection time.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
