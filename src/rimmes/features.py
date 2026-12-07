"""Causal window features: base, multi-scale, gait-periodicity and inclination-angle features.

Feature views, one row per output window:

* ``base``: 80 base features (8 channels x 10 statistics);
* ``multiscale``: 324 multi-scale features, i.e. the base features of the 1, 2, 4
  and
  8 s windows that all end at the output time (4 x 80) followed by 4
  availability indicators;
* ``gait_periodicity``: base features + 6 gait-periodicity (autocorrelation) features;
* ``inclination``: base features + 12 inclination-angle features.

Zero look-ahead: the features of the output at time t use only sampling points
with time < t. Nothing is interpolated or resampled; the inclination-angle
features use a one-way (causal) IIR filter. Statistics are computed in float64
and stored as float32.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import butter, sosfilt, sosfilt_zi

from .config import Config
from .data import SECOND, SIGNALS, Samples, Windows

CHANNELS = (*SIGNALS, "back_magnitude", "thigh_magnitude")
STATISTICS = (
    "mean",
    "sd",
    "min",
    "max",
    "rms",
    "mean_abs_diff",
    "dominant_frequency",
    "power_0.5_3",
    "power_3_10",
    "power_10_25",
)
BASE_FEATURE_NAMES = tuple(f"{channel}_{stat}" for channel in CHANNELS for stat in STATISTICS)
SENSORS = ("back", "thigh")
PERIODICITY_NAMES = tuple(
    f"{sensor}_{stat}"
    for sensor in SENSORS
    for stat in ("ac_peak", "ac_lag_seconds", "ac_no_periodicity")
)
INCLINATION_NAMES = tuple(
    f"{channel}_inclination_{stat}_degrees" for channel in SIGNALS for stat in ("mean", "range")
)
VIEWS = ("base", "multiscale", "gait_periodicity", "inclination")


def _batches(
    values: np.ndarray, first: np.ndarray, last: np.ndarray, batch_size: int
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Group windows with equal numbers of sampling points into stacked batches.

    Parameters
    ----------
    values : numpy.ndarray, shape (n, c)
        Values per sampling point.
    first, last : numpy.ndarray of int64, shape (w,)
        Index range ``[first, last)`` of the sampling points of each window.
    batch_size : int
        Maximum number of windows per batch.

    Yields
    ------
    count : int
        Number of sampling points of every window in the batch.
    batch : numpy.ndarray of int64
        Positions of the batch's windows in ``first``.
    stacked : numpy.ndarray, shape (len(batch), count, c)
        The windows' sampling points.

    Notes
    -----
    Batching only groups identical computations; the values do not depend on
    the batch size.
    """
    lengths = last - first
    for count in np.unique(lengths):
        rows = np.flatnonzero(lengths == count)
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            yield count, batch, values[first[batch, None] + np.arange(count)]


def _magnitudes(samples: np.ndarray) -> np.ndarray:
    """Return the Euclidean norm of the back and thigh signals, shape (b, n, 2), in g."""
    return np.stack(
        (np.linalg.norm(samples[:, :, :3], axis=2), np.linalg.norm(samples[:, :, 3:], axis=2)),
        axis=2,
    )


def base_features(
    values: np.ndarray, first: np.ndarray, last: np.ndarray, config: Config
) -> np.ndarray:
    """Compute the 80 base features of the given ranges of sampling points.

    Parameters
    ----------
    values : numpy.ndarray of float64, shape (n, 6)
        Accelerations in g.
    first, last : numpy.ndarray of int64, shape (w,)
        Index range ``[first, last)`` of the sampling points of each window.
    config : dict
        Method configuration.

    Returns
    -------
    numpy.ndarray of float32, shape (w, 80)
        Channel-major features named ``BASE_FEATURE_NAMES``.

    Notes
    -----
    Channels: the six axes and the back and thigh magnitudes. For a channel
    ``x[0..n-1]`` with mean ``mu``:

    * ``mean``; ``sd = sqrt(sum((x - mu)^2) / n)``; ``min``; ``max``;
      ``rms = sqrt(sum(x^2) / n)``; ``mean_abs_diff = sum(|x[j] - x[j-1]|) / (n - 1)``;
    * the centred signal is multiplied by a symmetric Hann window and
      transformed with a real FFT; ``P[k] = |X[k]|^2`` at ``f[k] = rate * k / n``
      and ``T = sum(P[k], k >= 1)``;
    * ``dominant_frequency`` is the frequency of the largest ``P[k]`` with
      ``k >= 1`` (the lowest one on ties) if ``T > epsilon``, otherwise 0;
    * the three band features are ``sum(P[k] for f[k] in [lo, hi)) / (T + epsilon)``
      for the configured bands.

    Non-finite results are stored as NaN (treated as missing by XGBoost).
    """
    rate = config["data"]["sample_rate"]
    rules = config["features"]
    epsilon = rules["fft_epsilon"]
    result = np.empty((len(first), len(BASE_FEATURE_NAMES)), dtype=np.float32)
    for count, batch, samples in _batches(values, first, last, rules["batch_size"]):
        channels = np.concatenate((samples, _magnitudes(samples)), axis=2)
        mean = channels.mean(axis=1)
        tapered = (channels - mean[:, None, :]) * np.hanning(count)[None, :, None]
        power = np.abs(np.fft.rfft(tapered, axis=1)) ** 2
        hz = np.fft.rfftfreq(count, d=1 / rate)
        total = power[:, 1:].sum(axis=1)  # DC (k = 0) is excluded from the total power
        dominant = np.where(total > epsilon, hz[1 + np.argmax(power[:, 1:], axis=1)], 0)
        band_fractions = [
            power[:, (hz >= lo) & (hz < hi)].sum(axis=1) / (total + epsilon)
            for lo, hi in rules["fft_bands"]
        ]
        stats = np.stack(
            (
                mean,
                channels.std(axis=1),
                channels.min(axis=1),
                channels.max(axis=1),
                np.sqrt(np.mean(channels**2, axis=1)),
                np.abs(np.diff(channels, axis=1)).mean(axis=1),
                dominant,
                *band_fractions,
            ),
            axis=2,
        )
        result[batch] = stats.reshape(len(batch), -1)
    result[~np.isfinite(result)] = np.nan
    return result


def multi_scale_features(
    samples: Samples, windows: Windows, config: Config, rows: np.ndarray, base: np.ndarray
) -> np.ndarray:
    """Compute the multi-scale features (``multiscale``).

    Parameters
    ----------
    samples : Samples
        Sampling points of the subject.
    windows : Windows
        The full output grid (earlier windows are looked up by index).
    config : dict
        Method configuration (``multiscale_seconds``, ``multiscale_coverage``).
    rows : numpy.ndarray of int64
        Windows to compute.
    base : numpy.ndarray of float32, shape (len(rows), 80)
        Base features of these windows (reused as the 2 s block).

    Returns
    -------
    numpy.ndarray of float32, shape (len(rows), 324)
        Blocks for 1, 2, 4 and 8 s, then four 0/1 availability indicators in
        the same order.

    Notes
    -----
    The L-second block of the output at t uses the sampling points in ``[t - L, t)``:

    * L shorter than the window (1 s): inside the current window, requiring at
      least ``ceil(multiscale_coverage * rate * L)`` sampling points (48);
    * L equal to the window (2 s): the base features;
    * longer L (4, 8 s): the current window and the 1 or 3 preceding outputs,
      which must belong to the same state chain and start exactly at ``t - L``.

    An unavailable block is NaN and its indicator is 0. Preceding windows with
    excluded labels still supply valid signal history.
    """
    rate = config["data"]["sample_rate"]
    step = config["data"]["window_seconds"]
    rules = config["features"]
    first = windows.sample_start[rows]
    last = windows.sample_stop[rows]
    ends = windows.end_ns[rows]
    blocks, indicators = [], []
    for length in rules["multiscale_seconds"]:
        left_edge = ends - round(length * SECOND)
        if length < step:
            # Inside the current window: earlier data cannot be used.
            left = np.searchsorted(samples.time_ns, left_edge)
            needed = math.ceil(rules["multiscale_coverage"] * rate * length)
            valid = (last - left >= needed) & (left >= first)
        else:
            lag = int(length / step) - 1
            prior = np.maximum(0, rows - lag)
            left = windows.sample_start[prior]
            # Same chain (no reset in between) and no missing window in between.
            valid = (
                (rows >= lag)
                & (windows.chains[prior] == windows.chains[rows])
                & (windows.start_ns[prior] == left_edge)
            )
        if length == step:
            block = base
        else:
            block = np.full_like(base, np.nan)
            block[valid] = base_features(samples.values, left[valid], last[valid], config)
        blocks.append(block)
        indicators.append(valid.astype(np.float32))
    return np.column_stack((*blocks, *indicators))


def magnitude_std(samples: Samples, windows: Windows, config: Config) -> np.ndarray:
    """Return the float64 standard deviation (g) of the back and thigh magnitudes per window.

    Parameters
    ----------
    samples : Samples
        Sampling points of the subject.
    windows : Windows
        Output grid.
    config : dict
        Method configuration.

    Returns
    -------
    numpy.ndarray of float64, shape (w, 2)
        Population standard deviation for (back, thigh).
    """
    result = np.empty((len(windows.sample_start), len(SENSORS)), dtype=np.float64)
    for _, batch, batch_values in _batches(
        samples.values,
        windows.sample_start,
        windows.sample_stop,
        config["features"]["batch_size"],
    ):
        result[batch] = _magnitudes(batch_values).std(axis=1)
    return result


def periodicity_features(
    samples: Samples, windows: Windows, config: Config, rows: np.ndarray
) -> np.ndarray:
    """Compute the six gait-periodicity (autocorrelation) features.

    Parameters
    ----------
    samples : Samples
        Sampling points of the subject.
    windows : Windows
        Output grid.
    config : dict
        Method configuration (``gait_lag_seconds``, ``gait_threshold_g``).
    rows : numpy.ndarray of int64
        Windows to compute.

    Returns
    -------
    numpy.ndarray of float32, shape (len(rows), 6)
        For back, then thigh: peak height, peak lag (s), no-periodicity indicator.

    Notes
    -----
    With ``z`` the centred magnitude of the current window, the normalized
    autocorrelation at lag ``l`` is ``sum_j z[j] z[j + l] / sum_j z[j]^2``.
    Candidate lags run from ``ceil(rate * 0.25)`` to ``floor(rate * 1.2)``
    sampling points. A peak must be a strict local maximum (its neighbours may lie
    outside the candidate range) and strictly positive; the highest peak wins,
    ties go to the smaller lag. Below the magnitude threshold, with zero
    energy or without a peak the output is (0, NaN, 1).
    """
    rate = config["data"]["sample_rate"]
    rules = config["features"]
    low, high = rules["gait_lag_seconds"]
    minimum, maximum = math.ceil(rate * low), math.floor(rate * high)
    result = np.empty((len(rows), len(PERIODICITY_NAMES)), dtype=np.float32)
    for count, batch, batch_values in _batches(
        samples.values, windows.sample_start[rows], windows.sample_stop[rows], rules["batch_size"]
    ):
        magnitude = _magnitudes(batch_values)
        centered = magnitude - magnitude.mean(axis=1, keepdims=True)
        energy = np.square(centered).sum(axis=1)
        active = (magnitude.std(axis=1) >= rules["gait_threshold_g"]) & (energy > 0)
        best_height = np.zeros_like(energy)
        best_lag = np.full_like(energy, np.nan)
        denominator = np.where(energy > 0, energy, 1)
        # One extra lag on each side, so that every candidate has two neighbours.
        upper = min(maximum, count - 2)
        if upper >= minimum:
            autocorrelation = np.stack(
                [
                    (centered[:, : count - lag] * centered[:, lag:]).sum(axis=1) / denominator
                    for lag in range(minimum - 1, upper + 2)
                ],
                axis=2,
            )
            for offset, lag in enumerate(range(minimum, upper + 1), 1):
                height = autocorrelation[:, :, offset]
                # Strictly greater than the best so far (initially 0): positive, smaller lag wins.
                wins = (
                    active
                    & (height > best_height)
                    & (height > autocorrelation[:, :, offset - 1])
                    & (height > autocorrelation[:, :, offset + 1])
                )
                best_height[wins] = height[wins]
                best_lag[wins] = lag / rate
        block = np.stack((best_height, best_lag, np.isnan(best_lag)), axis=2)
        result[batch] = block.reshape(len(batch), -1)
    return result


def _inclination_filter(config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Design the inclination-angle gravity low-pass filter.

    Parameters
    ----------
    config : dict
        Method configuration (``inclination_filter_order``,
        ``inclination_cutoff_hz``, ``sample_rate``).

    Returns
    -------
    sos : numpy.ndarray
        Second-order sections of a digital Butterworth low-pass filter.
    zi : numpy.ndarray
        Unit-step initial state, with a trailing axis that broadcasts over the
        six signal axes.
    """
    rules = config["features"]
    sos = butter(
        rules["inclination_filter_order"],
        rules["inclination_cutoff_hz"],
        fs=config["data"]["sample_rate"],
        output="sos",
    )
    return sos, sosfilt_zi(sos)[:, :, None]


def inclination_features(
    samples: Samples, windows: Windows, config: Config, rows: np.ndarray
) -> np.ndarray:
    """Compute the twelve inclination-angle features.

    Parameters
    ----------
    samples : Samples
        Sampling points of the subject.
    windows : Windows
        The full output grid.
    config : dict
        Method configuration.
    rows : numpy.ndarray of int64
        Windows to compute.

    Returns
    -------
    numpy.ndarray of float32, shape (len(rows), 12)
        For each axis: mean and range (max - min) of the angle between the
        estimated gravity vector and the axis, in degrees.

    Notes
    -----
    Gravity is estimated per axis with a causal (one-way) Butterworth
    low-pass filter. Its state starts at the first sampling point of the state chain
    (initial state ``zi * x[0]``) and is carried through all windows of the
    chain, including windows with excluded labels; a new chain restarts it.
    The angle is ``arccos(clip(g_axis / |g|, -1, 1))``; a zero gravity vector
    gives NaN.
    """
    sos, zi = _inclination_filter(config)
    result = np.empty((len(rows), len(INCLINATION_NAMES)), dtype=np.float32)
    chains = windows.chains[rows]
    for chain in np.unique(chains):
        group = np.flatnonzero(chains == chain)
        selected = rows[group]
        # Start at the chain's first sampling point: a missing window or break restarts the filter.
        start = windows.sample_start[np.searchsorted(windows.chains, chain)]
        stop = windows.sample_stop[selected.max()]
        axes = samples.values[start:stop]
        gravity, _ = sosfilt(sos, axes, axis=0, zi=zi * axes[0][None, None, :])
        vector = gravity.reshape(-1, len(SENSORS), 3)
        norm = np.linalg.norm(vector, axis=2, keepdims=True)
        ratio = np.divide(vector, norm, out=np.full_like(vector, np.nan), where=norm > 0)
        angles = np.degrees(np.arccos(np.clip(ratio, -1, 1))).reshape(-1, len(SIGNALS))
        for _, batch, values in _batches(
            angles,
            windows.sample_start[selected] - start,
            windows.sample_stop[selected] - start,
            config["features"]["batch_size"],
        ):
            stats = np.stack((values.mean(axis=1), np.ptp(values, axis=1)), axis=2)
            result[group[batch]] = stats.reshape(len(batch), -1)
    return result


def inclination_filter_states(
    samples: Samples, windows: Windows, config: Config, rows: ArrayLike
) -> np.ndarray:
    """Return the inclination-angle filter state after the last sampling point of selected outputs.

    Parameters
    ----------
    samples : Samples
        Sampling points of the subject.
    windows : Windows
        The full output grid.
    config : dict
        Method configuration.
    rows : array_like of int
        Output windows.

    Returns
    -------
    numpy.ndarray of float64, shape (len(rows), sections, 2, 6)
        The filter state after sampling point ``sample_stop[row] - 1``, in the order of
        ``rows``.

    Notes
    -----
    Used by the causality audit to compare filter states exactly. The state
    is advanced in time order, so every sampling point passes through the filter
    once.
    """
    rows = np.asarray(rows, dtype=np.int64)
    sos, zi = _inclination_filter(config)
    result = np.empty((len(rows), len(sos), 2, len(SIGNALS)), dtype=np.float64)
    chains = windows.chains[rows]
    for chain in np.unique(chains):
        group = np.flatnonzero(chains == chain)
        start = windows.sample_start[np.searchsorted(windows.chains, chain)]
        state = zi * samples.values[start][None, None, :]
        for i in group[np.argsort(rows[group])]:
            stop = windows.sample_stop[rows[i]]
            if stop > start:
                _, state = sosfilt(sos, samples.values[start:stop], axis=0, zi=state)
            result[i] = state
            start = stop
    return result


def build_features(
    samples: Samples,
    windows: Windows,
    config: Config,
    views: Iterable[str] = VIEWS,
    *,
    rows: ArrayLike | None = None,
) -> dict[str, np.ndarray]:
    """Compute feature matrices for selected output windows.

    Parameters
    ----------
    samples : Samples
        Sampling points with sensor values.
    windows : Windows
        The full output grid of the same recording.
    config : dict
        Method configuration.
    views : iterable of str, optional
        Any of ``"base"`` (80 columns), ``"multiscale"`` (324), ``"gait_periodicity"`` (86) and
        ``"inclination"`` (92). Default all four.
    rows : array_like of int, optional
        Windows to compute; default all.

    Returns
    -------
    dict of str to numpy.ndarray of float32
        One matrix per view with ``len(rows)`` rows.

    Raises
    ------
    ValueError
        If the recording has no sensor values or a view is unknown.

    Notes
    -----
    A subset of rows gives the same values as the full computation, because
    the 4 s and 8 s windows and the inclination-angle filter still use the history of the
    chain.
    """
    views = tuple(views)
    if samples.values is None:
        raise ValueError("feature computation needs sensor values (read with signals=True)")
    if set(views) - set(VIEWS):
        raise ValueError(f"unknown feature views {sorted(set(views) - set(VIEWS))}")
    rows = (
        np.arange(len(windows.sample_start)) if rows is None else np.asarray(rows, dtype=np.int64)
    )
    base = base_features(
        samples.values, windows.sample_start[rows], windows.sample_stop[rows], config
    )
    result = {}
    for view in views:
        if view == "base":
            result[view] = base
        elif view == "multiscale":
            result[view] = multi_scale_features(samples, windows, config, rows, base)
        elif view == "gait_periodicity":
            result[view] = np.column_stack(
                (base, periodicity_features(samples, windows, config, rows))
            )
        else:
            result[view] = np.column_stack(
                (base, inclination_features(samples, windows, config, rows))
            )
    return result
