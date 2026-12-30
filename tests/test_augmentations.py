import pytest
import numpy as np
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import tsgm

@pytest.mark.parametrize("mock_aug", [
    [tsgm.models.augmentations.GaussianNoise()] * 10,
    tsgm.models.augmentations.GaussianNoise()
])
def test_base_compose(mock_aug):
    compose = tsgm.models.augmentations.BaseCompose(mock_aug)

    if not isinstance(mock_aug, list):
        mock_aug = [mock_aug]
    assert len(compose) == len(mock_aug)

    for i in range(len(compose)):
        assert compose[i] == mock_aug[i]
    with pytest.raises(NotImplementedError) as e:
        compose()

@pytest.mark.parametrize("aug_model", [
    tsgm.models.augmentations.GaussianNoise(),
    tsgm.models.augmentations.Shuffle(),
    tsgm.models.augmentations.SliceAndShuffle(),
    tsgm.models.augmentations.MagnitudeWarping(),
    tsgm.models.augmentations.WindowWarping(),
    tsgm.models.augmentations.DTWBarycentricAveraging(),
])
def test_dimensions(aug_model):
    xs = np.array([[[1, 2, 3, 4], [1, 2, 3, 4]]])
    xs_gen = aug_model.generate(X=xs, n_samples=2)
    assert xs_gen.shape == (2, 2, 4)

    xs_gen = aug_model.generate(X=xs, n_samples=17)
    assert xs_gen.shape == (17, 2, 4)

    ys = np.ones((xs.shape[0], 1))
    xs_gen, ys_gen = aug_model.generate(X=xs, y=ys, n_samples=17)
    assert xs_gen.shape == (17, 2, 4)
    assert ys_gen.shape == (17, 1)


def test_gaussian_augmentation_dims():
    t = np.arange(0, 10, 0.01)
    xs = np.cos(t)[None, :, None]
    n_gen = 123
    gn_aug = tsgm.models.augmentations.GaussianNoise()
    xs_gen = gn_aug.generate(X=xs, n_samples=n_gen)
    assert xs_gen.shape == (n_gen, xs.shape[1], xs.shape[2])

    xs_gen1 = gn_aug.generate(X=xs, n_samples=n_gen)
    assert not np.array_equal(xs_gen, xs_gen1)
    assert xs_gen1.shape == xs_gen.shape

    gn_aug = tsgm.models.augmentations.GaussianNoise(per_feature=False)
    xs_gen = gn_aug.generate(X=xs, n_samples=n_gen)
    assert xs_gen.shape == (n_gen, xs.shape[1], xs.shape[2])


def test_shuffle():
    xs = np.array([[[1, 2, 3, 4], [1, 2, 3, 4]]])
    shfl_aug = tsgm.models.augmentations.Shuffle()
    xs_gen = shfl_aug.generate(X=xs, n_samples=17)
    assert xs_gen.shape == (17, 2, 4)
    assert all([np.allclose(x[0], x[1]) for x in xs_gen])


def test_magnitude_warping():
    xs = np.array([[[1, 2, 3, 4], [1, 2, 3, 4]]])
    magn_warp_aug = tsgm.models.augmentations.MagnitudeWarping()

    ys = np.ones((xs.shape[0], 1))
    xs_gen, ys_gen = magn_warp_aug.generate(X=xs, y=ys, n_samples=17)
    assert xs_gen.shape == (17, 2, 4)
    assert ys_gen.shape == (17, 1)
    assert np.allclose(ys_gen, np.ones((17, 1)))


def test_window_warping():
    xs = np.array([[[1, 2, 3, 4], [1, 2, 3, 4]]])
    ys = np.ones((xs.shape[0], 1))
    window_warp_aug = tsgm.models.augmentations.WindowWarping()
    xs_gen, ys_gen = window_warp_aug.generate(X=xs, y=ys, n_samples=17)
    assert xs_gen.shape == (17, 2, 4)
    assert ys_gen.shape == (17, 1)
    assert np.allclose(ys_gen, np.ones((17, 1)))


@pytest.mark.parametrize("aug_model", [
    tsgm.models.augmentations.MagnitudeWarping(),
    tsgm.models.augmentations.WindowWarping(),
])
@pytest.mark.parametrize("ys", [
    np.eye(3),
    np.array(["a", "b", "c"]),
    np.array([0, 1, 2]),
    np.array([[0], [1], [2]]),
    [0, 1, 2],
])
def test_warping_labels(aug_model, ys):
    # Constant series with well separated levels, so that each generated
    # sample can be traced back to the series it was made from
    levels = np.array([1.0, 100.0, 10000.0])
    xs = np.ones((3, 20, 2)) * levels[:, None, None]
    kwargs = {"sigma": 0.01} if isinstance(aug_model, tsgm.models.augmentations.MagnitudeWarping) else {}
    xs_gen, ys_gen = aug_model.generate(X=xs, y=ys, n_samples=17, **kwargs)
    source_ids = np.abs(xs_gen.mean(axis=(1, 2))[:, None] / levels - 1).argmin(axis=1)

    expected = np.asarray(ys)[source_ids]
    if expected.ndim == 1:
        expected = expected[:, None]
    assert ys_gen.dtype == expected.dtype
    np.testing.assert_array_equal(ys_gen, expected)


def test_window_warping_can_select_last_valid_window(monkeypatch):
    xs = np.array([[[0], [10], [20], [30], [40]]])
    calls = []

    def select_last_window(low, high, size):
        calls.append((low, high, size))
        return np.full(size, high - 1)

    monkeypatch.setattr(np.random, "randint", select_last_window)
    xs_gen = tsgm.models.augmentations.WindowWarping().generate(
        X=xs, window_ratio=0.4, scales=(0.5,), n_samples=1
    )

    assert calls == [(0, 4, 1)]
    np.testing.assert_allclose(xs_gen[0, :, 0], [0, 7.5, 15, 22.5, 30])


@pytest.mark.parametrize("initial_labels", [[0] * 17, None])
def test_dtw_ba(initial_labels):
    xs = np.array([[[1, 2, 3, 4], [1, 2, 3, 4]], [[1, 2, 3, 4], [1, 2, 3, 4]]])
    ys = [0, 1]
    dtw_ba_aug = tsgm.models.augmentations.DTWBarycentricAveraging()
    xs_gen, ys_gen = dtw_ba_aug.generate(X=xs, y=ys, n_samples=17, initial_labels=initial_labels)
    assert xs_gen.shape == (17, 2, 4)
    assert ys_gen.shape == (17, 1)

    # check with lists
    xs_gen, ys_gen = dtw_ba_aug.generate(X=list(xs), y=ys, n_samples=17, initial_labels=initial_labels)
    assert xs_gen.shape == (17, 2, 4)
    assert ys_gen.shape == (17, 1)
