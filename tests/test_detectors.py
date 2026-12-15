import numpy as np
import pytest

from sentstream import detectors as D


def bern(rng, n, T, p):
    return (rng.random((n, T)) < p).astype(float)


@pytest.mark.parametrize("name", D.ALL)
def test_detects_big_shift_fast(name):
    rng = np.random.default_rng(0)
    n, p0 = 60, 0.4
    null = bern(rng, n, D.BURN_IN + 6000, p0)
    h = D.calibrate(D.build(name, p0, n).path(null), arl0=1500)
    X = bern(rng, n, 4000, p0)
    X[:, 2000:] = bern(rng, n, 2000, p0 + 0.3)
    T = D.first_passage(D.build(name, p0, n).path(X), h)
    ok = T >= 2000
    assert ok.mean() > 0.4
    assert np.median(T[ok] - 2000) < 400


def test_calibration_hits_target_arl0():
    # calibrate on one set of null streams, check on a fresh one
    rng = np.random.default_rng(1)
    p0, n, arl0 = 0.3, 300, 800
    h = D.calibrate(D.CUSUM(p0, n=n).path(bern(rng, n, 6000, p0)), arl0, burn_in=0)
    T = D.first_passage(D.CUSUM(p0, n=n).path(bern(rng, n, 6000, p0)), h, burn_in=0)
    assert 0.8 * arl0 < T.mean() < 1.25 * arl0


def test_calibrate_long_matches_calibrate():
    rng = np.random.default_rng(2)
    p0, n = 0.25, 200
    X = bern(rng, n, 8000, p0)
    h1 = D.calibrate(D.CUSUM(p0, n=n).path(X), 2000, burn_in=0)
    h2 = D.calibrate_long(lambda k: D.CUSUM(p0, n=k),
                          lambda r, k, L: bern(r, k, L, p0), n=n, total=8000, arl0=2000)
    assert abs(h1 - h2) / h1 < 0.1


def test_first_passage_respects_burn_in():
    S = np.array([[5.0, 0, 0, 0, 3.0, 0]])
    assert D.first_passage(S, 1.0, burn_in=0)[0] == 0
    assert D.first_passage(S, 1.0, burn_in=2)[0] == 4
    assert D.first_passage(S, 10.0, burn_in=0)[0] == 6  # never -> length


def test_bocpd_posterior_is_a_distribution():
    rng = np.random.default_rng(3)
    det = D.BOCPD(0.4, n=5)
    for _ in range(700):
        det.update(bern(rng, 5, 1, 0.4)[:, 0])
    assert np.allclose(det.post.sum(1), 1.0)
    assert (det.post >= 0).all()


def test_cusum_ratio_design():
    d = D.CUSUM(np.array([0.1, 0.2]), ratio=2.0, n=2)
    assert np.allclose(np.exp(d.up), [2.0, 2.0])


def test_one_sided():
    # a *drop* in negativity should not trip CUSUM
    rng = np.random.default_rng(4)
    p0, n = 0.4, 50
    h = D.calibrate(D.CUSUM(p0, n=n).path(bern(rng, n, 8000, p0)), 2000, burn_in=0)
    X = bern(rng, n, 3000, 0.1)
    T = D.first_passage(D.CUSUM(p0, n=n).path(X), h, burn_in=0)
    assert (T == 3000).all()
