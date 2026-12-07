import numpy as np

from conftest import SUBJECTS
from rimmes.data import truncate_samples, window_grid
from rimmes.features import BASE_FEATURE_NAMES, build_features


def test_feature_shapes_and_types(loaded, config):
    _, subject = loaded[SUBJECTS[0]]
    features = subject.features
    rows = len(subject.windows.end_ns)
    base = len(BASE_FEATURE_NAMES)
    tails = len(config["features"]["multiscale_seconds"])
    assert features["base"].shape == (rows, base)
    assert features["multiscale"].shape == (rows, tails * (base + 1))
    assert all(values.dtype == np.float32 for values in features.values())
    flags = features["multiscale"][:, -tails:]
    assert set(np.unique(flags)) <= {0.0, 1.0}
    chain_start = np.r_[True, subject.windows.chains[1:] != subject.windows.chains[:-1]]
    # At a chain start only the tails inside the current 2 s window are available.
    assert np.all(flags[chain_start] == [1.0, 1.0, 0.0, 0.0])
    assert np.any(np.all(flags == 1.0, axis=1))


def test_features_do_not_depend_on_later_samples(loaded, config):
    samples, subject = loaded[SUBJECTS[4]]
    full = subject.windows
    for row in (0, 5, len(full.end_ns) - 1):
        physical = int(full.physical_segments[row])
        cut = truncate_samples(samples, full.end_ns[row], physical)
        partial = window_grid(cut, config)
        rows = np.flatnonzero(
            (full.physical_segments == physical) & (full.end_ns <= full.end_ns[row])
        )
        recomputed = build_features(cut, partial, config)
        for view, values in recomputed.items():
            assert subject.features[view][rows].tobytes() == values.tobytes()
