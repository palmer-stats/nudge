"""Sparse LL solves, ownership, and R Matrix storage normalization."""

import gc

import numpy as np
import pytest
import scipy.sparse as sp

from nudge.sparse.cholesky import SparseFactor


def _example():
    H = np.array([[5., 1., .5], [1., 4., -.3], [.5, -.3, 2.]])
    perm = np.array([2, 0, 1], dtype=np.int64)
    lower = sp.csc_matrix(np.linalg.cholesky(H[np.ix_(perm, perm)]))
    return H, lower, perm


def test_permuted_column_solve_matches_independent_dense_oracle():
    H, lower, perm = _example()
    factor = SparseFactor(lower, perm)
    rhs = np.random.default_rng(4).normal(size=(3, 4))
    before = rhs.copy()
    result = factor.solve(rhs)
    assert result.shape == rhs.shape and result.dtype == np.float64
    assert result.flags.writeable and not np.shares_memory(result, rhs)
    np.testing.assert_allclose(result, np.linalg.solve(H, rhs), rtol=1e-12, atol=1e-12)
    result[...] = 100.
    np.testing.assert_array_equal(rhs, before)
    np.testing.assert_allclose(factor.solve(rhs), np.linalg.solve(H, before), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(factor.logdet, np.linalg.slogdet(H)[1], rtol=1e-12)
    np.testing.assert_allclose(factor.diagonal(), np.diag(H), rtol=1e-12, atol=1e-12)


def test_diagonal_solve_handles_permutation_and_owned_outputs_without_triangular_solves(monkeypatch):
    import nudge.sparse.cholesky as cholesky

    diagonal = np.array([4., 9., 25.])
    perm = np.array([2, 0, 1], dtype=np.int64)
    lower = sp.csc_matrix((np.r_[np.sqrt(diagonal[perm]), 0.],
                           (np.array([0, 1, 2, 0]), np.array([0, 1, 2, 2]))), shape=(3, 3))
    factor = SparseFactor(lower, perm)
    monkeypatch.setattr(cholesky, "spsolve_triangular", lambda *args, **kwargs:
                        pytest.fail("diagonal factor used a triangular solve"))
    rhs = np.random.default_rng(18).normal(size=(3, 4))
    rhs.flags.writeable = False
    for value in (rhs[:, 0], rhs, rhs[:, :0]):
        before = value.copy()
        result = factor.solve(value)
        np.testing.assert_allclose(result, np.linalg.solve(np.diag(diagonal), value), rtol=1e-12, atol=1e-12)
        assert result.dtype == np.float64 and result.flags.writeable
        assert not np.shares_memory(result, value)
        result[...] = 100.
        np.testing.assert_array_equal(value, before)
    np.testing.assert_allclose(factor.diagonal(), diagonal, rtol=1e-12)
    np.testing.assert_allclose(factor.logdet, np.log(diagonal).sum(), rtol=1e-12)
    np.testing.assert_array_equal(lower.toarray(), np.diag(np.sqrt(diagonal[perm])))
    assert not factor._diagonal_scale.flags.writeable
    for invalid in (np.ones(2), np.array([1., np.nan, 2.]), np.ones(3, dtype=complex)):
        with pytest.raises(ValueError):
            factor.solve(invalid)


@pytest.mark.parametrize("ldl,supernodal", [(False, False), (True, False), (False, True)])
def test_r_export_normalizes_ll_ldl_and_supernodal_with_nonidentity_permutation(ldl, supernodal):
    import rpy2.robjects as ro
    from nudge.lme4.factors import _export_matrix_factor

    r_make = ro.r('''function(ldl, supernodal) {
        # A crossed sparse design gives a nontrivial fill-reducing permutation.
        U <- Matrix::sparseMatrix(i=rep(seq_len(18), each=2L),
              j=c(rbind(rep(seq_len(6), each=3L), rep(7:12, 3L))), x=1)
        H <- Matrix::crossprod(U) + Matrix::Diagonal(ncol(U))
        list(H=as.matrix(H), factor=Matrix::Cholesky(H, LDL=ldl, super=supernodal))
    }''')
    result = r_make(ldl, supernodal)
    H = np.array(result.rx2("H"), copy=True)
    factor = _export_matrix_factor(result.rx2("factor"))
    assert np.any(factor.perm != np.arange(len(factor.perm)))
    del result
    gc.collect()
    rhs = np.random.default_rng(8).normal(size=(H.shape[0], 4))
    np.testing.assert_allclose(factor.solve(rhs), np.linalg.solve(H, rhs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(factor.diagonal(), np.diag(H), rtol=1e-12, atol=1e-12)
