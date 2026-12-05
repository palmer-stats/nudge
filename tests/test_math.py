"""Sparse covariance actions and the working residual mask."""

from dataclasses import replace

from jax import config as jax_config
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nudge.sparse.csc import CSCMatrix
from nudge.sparse.random_effects import RandomEffectDesign

jax_config.update("jax_enable_x64", True)


def build_csc_from_dense(mat: np.ndarray) -> CSCMatrix:
    n_rows, n_cols = mat.shape
    indptr = [0]
    indices = []
    data = []
    for col in range(n_cols):
        rows = np.nonzero(mat[:, col])[0]
        indices.extend(rows.tolist())
        data.extend(mat[rows, col].tolist())
        indptr.append(len(indices))
    return CSCMatrix(
        n_rows=n_rows,
        n_cols=n_cols,
        indptr=jnp.asarray(indptr, dtype=jnp.int32),
        indices=jnp.asarray(indices, dtype=jnp.int32),
        data=jnp.asarray(data, dtype=jnp.float64),
    )


def densify_csc(csc: CSCMatrix, values: np.ndarray | None = None) -> np.ndarray:
    indices = np.asarray(jax.device_get(csc.indices), dtype=np.int32)
    col_ids = np.asarray(jax.device_get(csc.col_ids), dtype=np.int32)
    if values is None:
        data = np.asarray(jax.device_get(csc.data), dtype=np.float64)
    else:
        data = np.asarray(values, dtype=np.float64)
    dense = np.zeros((csc.n_rows, csc.n_cols), dtype=np.float64)
    np.add.at(dense, (indices, col_ids), data)
    return dense


def test_random_effect_ops_match_dense_design():
    Lambda_base = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.25, 1.2, 0.0],
            [0.5, -0.3, 0.9],
        ],
        dtype=np.float64,
    )
    Z_dense = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, -0.3, 1.0],
            [0.2, 0.0, 0.5],
        ],
        dtype=np.float64,
    )

    Lambdat_csc = build_csc_from_dense(Lambda_base)
    Zt_csc = build_csc_from_dense(Z_dense.T)

    # Imported stored zeros are replaced too; several entries share theta.
    Lambdat_csc = replace(Lambdat_csc, data=np.array([0., 2., 0., 3., 0., 4.]))
    lind = jnp.array([0, 1, 2, 0, 1, 2], dtype=jnp.int32)
    ops = RandomEffectDesign(
        Lind=lind,
        Zt_csc=Zt_csc,
        Lambdat_csc=Lambdat_csc,
    )

    theta = jnp.linspace(0.5, 1.5, num=3, dtype=jnp.float64)
    Lambda_dense = densify_csc(Lambdat_csc, np.asarray(theta)[np.asarray(lind)]).T

    vec = jnp.array([0.3, -0.7, 1.2], dtype=jnp.float64)
    expected_vec = Lambda_dense @ np.asarray(vec)
    applied_vec = np.asarray(jax.device_get(ops.apply_lambda(theta, vec)))
    np.testing.assert_allclose(applied_vec, expected_vec, rtol=1e-12)

    mat = jnp.eye(Z_dense.shape[1], dtype=jnp.float64)
    expected_mat = Lambda_dense @ np.asarray(mat)
    applied_mat = np.asarray(jax.device_get(ops.apply_lambda(theta, mat)))
    np.testing.assert_allclose(applied_mat, expected_mat, rtol=1e-12)

    expected_trans = Lambda_dense.T @ np.asarray(vec)
    applied_trans = np.asarray(jax.device_get(ops.apply_lambda_t(theta, vec)))
    np.testing.assert_allclose(applied_trans, expected_trans, rtol=1e-12)

    np.testing.assert_allclose(ops.apply_z(mat), Z_dense, rtol=1e-12)
    np.testing.assert_allclose(ops.apply_z_transpose(jnp.eye(Z_dense.shape[0])), Z_dense.T, rtol=1e-12)
    np.testing.assert_allclose(ops.export_Z_to_scipy_csc().toarray(), Z_dense, rtol=1e-12)
    np.testing.assert_allclose(ops.export_Lambdat_to_scipy_csc(theta).toarray(), Lambda_dense.T, rtol=1e-12)
    np.testing.assert_allclose(ops.export_design(theta, [3, 0, 3]).toarray(),
                               (Z_dense @ Lambda_dense)[[3, 0, 3]], rtol=1e-12)
    for invalid in (theta[:2], theta.astype(complex)):
        with pytest.raises(ValueError):
            ops.apply_lambda(invalid, vec)
        with pytest.raises(ValueError):
            ops.export_design(invalid)
    # Export must reject nonfinite coordinates even when Lind omits that slot.
    sparse_mapping = replace(ops, Lind=np.where(np.asarray(lind) == 1, 2, lind))
    for nonfinite in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            sparse_mapping.export_design([.5, nonfinite, 1.5])
    gather = jax.jit(Zt_csc.gather_columns)
    selected = jnp.array([3, 0, 3, 2], dtype=jnp.int32)
    np.testing.assert_allclose(gather(selected), Z_dense[np.asarray(selected)].T, rtol=1e-12)
    for index in range(Lambda_dense.shape[0]):
        np.testing.assert_allclose(jax.jit(ops.lambda_row)(theta, index), Lambda_dense[index], rtol=1e-12)
    # The row depends on the imported theta slots, including shared indices.
    derivatives = np.array([densify_csc(Lambdat_csc, np.asarray(lind == k, dtype=float)).T[1]
                            for k in range(theta.size)])
    action = derivatives @ np.asarray(vec)
    loss = lambda th: (ops.lambda_row(th, 1) @ vec)**2
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(theta),
                               2 * (Lambda_dense[1] @ vec) * action, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.hessian(loss))(theta),
                               2 * np.outer(action, action), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("columns,transpose", [(None, False), (2, True)])
def test_covariance_vjp_matches_raw_mapping(columns, transpose):
    # Duplicate entries and stored zeros must retain their separate Lind indices.
    indptr = [0, 2, 4, 6]
    rows = [0, 0, 0, 1, 1, 2]
    lind = np.array([0, 1, 1, 2, 0, 2], dtype=np.int32)
    lambdat = CSCMatrix(3, 3, indptr, rows, np.zeros(6))
    ops = RandomEffectDesign(lind, build_csc_from_dense(np.eye(3)), lambdat)
    shape = (3,) if columns is None else (3, columns)
    rhs = np.random.default_rng(17).normal(size=shape)

    # Build the independent derivative matrices directly from the imported slots.
    derivative_matrices = np.zeros((3, 3, 3))
    for column in range(3):
        for entry in range(indptr[column], indptr[column + 1]):
            derivative_matrices[lind[entry], rows[entry], column] += 1.
    if not transpose:
        derivative_matrices = derivative_matrices.swapaxes(1, 2)
    cotangent = np.random.default_rng(18).normal(size=shape)
    expected = np.array([np.sum((matrix @ rhs) * cotangent) for matrix in derivative_matrices])
    theta = jnp.array([.7, 0., 1.2])
    action = ops.apply_lambda_t if transpose else ops.apply_lambda

    @jax.jit
    def contraction(theta, rhs, cotangent):
        _, pullback = jax.vjp(lambda th: action(th, rhs), theta)
        return pullback(cotangent)[0]

    actual = contraction(theta, jnp.asarray(rhs), jnp.asarray(cotangent))
    assert actual.shape == (3,)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    # Both operands stay live through subsequent differentiation. A frozen
    # cotangent would lose half of this joint derivative.
    function = lambda t: contraction(theta + t, jnp.exp(t) * rhs, jnp.exp(t) * cotangent)
    for order in range(1, 8):
        previous = function
        function = lambda t, previous=previous: jax.jvp(previous, (t,), (jnp.ones_like(t),))[1]
        np.testing.assert_allclose(function(jnp.array(0.)), 2**order * expected, rtol=1e-12, atol=1e-12)
