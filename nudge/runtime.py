"""Enable the double precision used by fitted derivatives."""

import jax


def configure() -> None:
    """Enable float64 before importing a fit or preparing numerical arrays."""
    jax.config.update("jax_enable_x64", True)
