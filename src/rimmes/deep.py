"""Deep classifiers of the classifier comparisons: 1D-CNN, LSTM and GRU.

The networks classify each 2 s window from its raw signals. The sampling
points of a window are linearly interpolated, per channel, onto
``classifiers.points`` equally spaced times between the start and the end of
the window (the last point uses the last sampling point recorded in the
window), giving an input of 6 channels x ``points`` values. The channels are
standardized with the mean and standard deviation of the eligible training
windows.

* 1D-CNN: ``convolution_blocks`` blocks of a same-length convolution, ReLU and
  max pooling, then average pooling over time, dropout and a linear layer.
* LSTM and GRU: a unidirectional recurrent stack over the time points of the
  window; the last state passes through dropout and a linear layer.

Training uses Adam, cross-entropy, mini-batches of ``batch_size`` windows in a
random order drawn by PyTorch from the seed of the fit, and deterministic
algorithms. With validation subjects, the epoch with the lowest mean
validation loss (the mean over subjects of each subject's mean cross-entropy)
is kept, and training stops ``patience`` epochs after it; otherwise a fixed
number of epochs is trained.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from .data import SIGNALS, Samples, Windows

CNN, LSTM, GRU = "cnn", "lstm", "gru"
DEEP_CLASSIFIERS = (CNN, LSTM, GRU)
"""Names of the deep classifiers."""


def interpolate(samples: Samples, windows: Windows, points: int) -> np.ndarray:
    """Interpolate the six channels of every window onto equally spaced times.

    Parameters
    ----------
    samples : Samples
        Sampling points with signals.
    windows : Windows
        Output grid (all windows of the grid, eligible or not).
    points : int
        Number of time points per channel (at least 2).

    Returns
    -------
    numpy.ndarray of float32, shape (w, 6, points)
        Interpolated signals.

    Raises
    ------
    ValueError
        If ``points`` is smaller than 2, the signals were not read, or the
        windows have different lengths.
    """
    if points < 2 or samples.values is None:
        raise ValueError("interpolation needs the signals and at least two points")
    raw = np.empty((len(windows.end_ns), len(SIGNALS), points), dtype=np.float32)
    if not len(raw):
        return raw
    spans = windows.end_ns - windows.start_ns
    if np.any(spans != spans[0]):
        raise ValueError("all windows must have the same length")
    grid = np.linspace(0, spans[0], points)
    rows = zip(windows.sample_start, windows.sample_stop, windows.start_ns, strict=True)
    for row, (lo, hi, start) in enumerate(rows):
        relative = samples.time_ns[lo:hi] - start
        for channel in range(len(SIGNALS)):
            # The right end uses the last sampling point already recorded in the window.
            raw[row, channel] = np.interp(grid, relative, samples.values[lo:hi, channel])
    return raw


def prediction_blocks(chains: np.ndarray, size: int) -> list[tuple[int, int]]:
    """Return blocks of at most ``size`` consecutive windows of one state chain.

    The blocks start at the first window of each state chain, so that the
    block of a window does not depend on later windows.

    Parameters
    ----------
    chains : numpy.ndarray of int, shape (w,)
        State-chain identifier of each window.
    size : int
        Block size.

    Returns
    -------
    list of tuple of int
        Half-open row ranges.
    """
    bounds = np.r_[0, 1 + np.flatnonzero(np.diff(chains)), len(chains)]
    return [
        (lo, min(lo + size, end))
        for first, end in pairwise(bounds)
        for lo in range(first, end, size)
    ]


def padded(block: np.ndarray, size: int) -> np.ndarray:
    """Pad a block with zero rows to ``size`` rows (constant computation shape).

    Parameters
    ----------
    block : numpy.ndarray
        Rows of one block.
    size : int
        Block size.

    Returns
    -------
    numpy.ndarray
        C-contiguous array with ``size`` rows.
    """
    if len(block) == size:
        return np.ascontiguousarray(block)
    result = np.zeros((size, *block.shape[1:]), dtype=block.dtype)
    result[: len(block)] = block
    return result


def normalize(probability: np.ndarray) -> np.ndarray:
    """Divide each row of class probabilities by its sum, in float64.

    Parameters
    ----------
    probability : numpy.ndarray, shape (n, c)
        Non-negative class probabilities.

    Returns
    -------
    numpy.ndarray of float64, shape (n, c)
        Rows summing to 1.

    Raises
    ------
    ValueError
        If a row is not finite, negative or sums to 0.
    """
    values = np.asarray(probability, dtype=np.float64)
    total = values.sum(axis=1, keepdims=True)
    if not np.isfinite(values).all() or (values < 0).any() or (total <= 0).any():
        raise ValueError("invalid class probabilities")
    return values / total


def _torch(settings: dict[str, Any]) -> Any:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", settings["cublas_workspace"])
    import torch

    torch.set_num_threads(settings["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return torch


def network(classifier: str, params: dict[str, Any], settings: dict[str, Any]) -> Any:
    """Build an untrained network (initialized from PyTorch's current seed).

    Parameters
    ----------
    classifier : str
        One of :data:`DEEP_CLASSIFIERS`.
    params : dict
        Grid point (``channels`` and ``kernel``, or ``hidden`` and ``layers``).
    settings : dict
        Training settings (``classifiers.deep`` section).

    Returns
    -------
    torch.nn.Module
        The network on the CPU.
    """
    torch = _torch(settings)
    nn = torch.nn
    classes, channels = settings["class_count"], len(SIGNALS)
    if classifier in (LSTM, GRU):

        class Recurrent(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                layer = nn.LSTM if classifier == LSTM else nn.GRU
                self.recurrent = layer(
                    channels,
                    params["hidden"],
                    params["layers"],
                    batch_first=True,
                    dropout=settings["dropout"] if params["layers"] > 1 else 0.0,
                )
                self.readout = nn.Sequential(
                    nn.Dropout(settings["dropout"]), nn.Linear(params["hidden"], classes)
                )

            def forward(self, x: Any) -> Any:
                states, _ = self.recurrent(x.transpose(1, 2).contiguous())
                return self.readout(states[:, -1])

        return Recurrent()
    layers, width, kernel = [], channels, params["kernel"]
    for _ in range(settings["convolution_blocks"]):
        layers += [
            nn.Conv1d(width, params["channels"], kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.MaxPool1d(settings["pool_stride"]),
        ]
        width = params["channels"]
    layers += [
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(1),
        nn.Dropout(settings["dropout"]),
        nn.Linear(width, classes),
    ]
    return nn.Sequential(*layers)


def parameter_count(classifier: str, params: dict[str, Any], settings: dict[str, Any]) -> int:
    """Count the trainable parameters without building the network.

    Parameters
    ----------
    classifier : str
        One of :data:`DEEP_CLASSIFIERS`.
    params : dict
        Grid point.
    settings : dict
        Training settings.

    Returns
    -------
    int
        Number of weights and biases.
    """
    inputs, classes = len(SIGNALS), settings["class_count"]
    if classifier == CNN:
        width, kernel = params["channels"], params["kernel"]
        count = width * (inputs * kernel + 1)
        count += (settings["convolution_blocks"] - 1) * width * (width * kernel + 1)
    else:
        width = params["hidden"]
        # Each gate has input weights, hidden weights and two bias vectors.
        gates = 4 if classifier == LSTM else 3
        count = gates * width * (inputs + width + 2)
        count += (params["layers"] - 1) * gates * width * (2 * width + 2)
    return count + (width + 1) * classes


@dataclass
class Deep:
    """A trained network with the channel statistics of its training windows.

    Attributes
    ----------
    net : torch.nn.Module
        Trained network in evaluation mode.
    mean, std : torch.Tensor
        Channel means and standard deviations, shape (1, 6, 1).
    settings : dict
        Training settings.
    inference_batch : int or None
        Prediction in zero-padded blocks of this many windows of one state
        chain (:func:`prediction_blocks`), or None for consecutive batches of
        ``batch_size`` windows.
    """

    net: Any
    mean: Any
    std: Any
    settings: dict[str, Any]
    inference_batch: int | None

    def standardize(self, raw: np.ndarray) -> Any:
        """Standardize interpolated signals with the training statistics."""
        torch = _torch(self.settings)
        values = torch.as_tensor(raw, dtype=torch.float32, device=self.mean.device)
        return (values - self.mean) / self.std

    def predict(self, raw: np.ndarray, chains: np.ndarray) -> np.ndarray:
        """Predict the class probabilities of every window.

        Parameters
        ----------
        raw : numpy.ndarray of float32, shape (w, 6, points)
            Interpolated signals.
        chains : numpy.ndarray of int, shape (w,)
            State chains (used for the blocks of ``inference_batch``).

        Returns
        -------
        numpy.ndarray of float64, shape (w, 6)
            Probabilities (softmax of the logits, normalized in float64).
        """
        torch = _torch(self.settings)
        self.net.eval()
        result = np.empty((len(raw), self.settings["class_count"]), dtype=np.float64)
        with torch.inference_mode():
            if self.inference_batch is None:
                x = self.standardize(raw)
                rows = torch.arange(len(x), device=x.device).split(self.settings["batch_size"])
                for index in rows:
                    lo, hi = int(index[0]), int(index[-1]) + 1
                    result[lo:hi] = normalize(self.net(x[index]).softmax(1).cpu().numpy())
            else:
                size = self.inference_batch
                for lo, hi in prediction_blocks(chains, size):
                    block = self.standardize(padded(raw[lo:hi], size))
                    probability = self.net(block).softmax(1)[: hi - lo].cpu().numpy()
                    result[lo:hi] = normalize(probability)
        return result


def subject_losses(net: Any, validation: dict[str, tuple[Any, Any]], batch_size: int) -> float:
    """Return the mean over validation subjects of their mean cross-entropy.

    Parameters
    ----------
    net : torch.nn.Module
        Network in evaluation mode.
    validation : dict
        Standardized inputs and labels of the eligible windows of each
        validation subject.
    batch_size : int
        Batch size.

    Returns
    -------
    float
        Early-stopping loss.
    """
    import torch

    losses = []
    with torch.inference_mode():
        for x, y in validation.values():
            total = torch.zeros((), dtype=torch.float64, device=x.device)
            for batch_x, batch_y in zip(x.split(batch_size), y.split(batch_size), strict=True):
                total += torch.nn.functional.cross_entropy(net(batch_x), batch_y, reduction="sum")
            losses.append(float(total / len(x)))
    return float(np.mean(losses, dtype=np.float64))


def fit_deep(
    classifier: str,
    params: dict[str, Any],
    training: list[tuple[np.ndarray, np.ndarray]],
    validation: dict[str, tuple[np.ndarray, np.ndarray]],
    seed: int,
    settings: dict[str, Any],
    inference_batch: int | None,
    epochs: int | None = None,
) -> tuple[Deep, int]:
    """Train one network.

    Parameters
    ----------
    classifier : str
        One of :data:`DEEP_CLASSIFIERS`.
    params : dict
        Grid point.
    training : list of (numpy.ndarray, numpy.ndarray)
        Interpolated signals and labels of the eligible windows of each
        training subject, in subject order.
    validation : dict
        Signals and labels of the eligible windows of each validation subject
        (early stopping); empty if ``epochs`` is given.
    seed : int
        PyTorch seed (initial weights and batch order).
    settings : dict
        Training settings (``classifiers.deep`` section).
    inference_batch : int or None
        Prediction mode of the returned model (see :class:`Deep`).
    epochs : int, optional
        Fixed number of epochs (no early stopping).

    Returns
    -------
    model : Deep
        Trained network (the weights of the best epoch with early stopping).
    epoch : int
        Best epoch, or ``epochs``.

    Raises
    ------
    ValueError
        If neither validation subjects nor a number of epochs are given.
    FloatingPointError
        If the validation loss is not finite.
    """
    if (epochs is None) != bool(validation):
        raise ValueError("give either validation subjects or a fixed number of epochs")
    torch = _torch(settings)
    torch.manual_seed(seed)
    device = torch.device(settings["device"])
    raw = np.concatenate([signals for signals, _ in training])
    # Channel statistics of the training windows (population standard deviation).
    mean = raw.mean(axis=(0, 2), dtype=np.float64)
    std = raw.std(axis=(0, 2), dtype=np.float64)
    scale = [
        torch.as_tensor(value, device=device, dtype=torch.float32)[None, :, None]
        for value in (mean, np.where(std > 0, std, 1))
    ]
    net = network(classifier, params, settings).to(device)
    model = Deep(net, *scale, settings, inference_batch)
    x = model.standardize(raw)
    y = torch.as_tensor(
        np.concatenate([labels for _, labels in training]), device=device, dtype=torch.long
    )
    stopping = {
        sid: (model.standardize(signals), torch.as_tensor(labels, device=device, dtype=torch.long))
        for sid, (signals, labels) in sorted(validation.items())
    }
    optimizer = torch.optim.Adam(net.parameters(), lr=settings["learning_rate"])
    best_loss, best_epoch, best_state = float("inf"), 0, None
    size = settings["batch_size"]
    for epoch in range(1, (epochs or settings["max_epochs"]) + 1):
        net.train()
        for rows in torch.randperm(len(x), device=device).split(size):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(x[rows]), y[rows])
            loss.backward()
            optimizer.step()
        if epochs is not None:
            best_epoch = epoch
            continue
        net.eval()
        current = subject_losses(net, stopping, size)
        if not np.isfinite(current):
            raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
        if current < best_loss:
            best_loss, best_epoch = current, epoch
            best_state = copy.deepcopy(net.state_dict())
        if epoch - best_epoch >= settings["patience"]:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return model, best_epoch
