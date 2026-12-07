import numpy as np
import pytest

from conftest import SUBJECTS
from rimmes.data import (
    EXCLUDED,
    SECOND,
    manifest_text,
    read_samples,
    truncate_samples,
    verify_manifest,
    window_grid,
)


def test_windows_are_causal_and_within_physical_segments(loaded, config):
    samples, subject = loaded[SUBJECTS[0]]
    windows = subject.windows
    width = config["data"]["window_seconds"] * SECOND
    assert np.all(windows.end_ns - windows.start_ns == width)
    assert np.all(
        windows.sample_stop - windows.sample_start >= config["data"]["min_window_samples"]
    )
    for first, last, end in zip(
        windows.sample_start, windows.sample_stop, windows.end_ns, strict=True
    ):
        times = samples.time_ns[first:last]
        assert times.max() < end  # half-open: no sampling point at or after the output time
        segment = np.searchsorted(samples.physical_bounds, first, side="right") - 1
        assert last <= samples.physical_bounds[segment + 1]


def test_label_is_last_sample_and_excluded_windows_are_ineligible(loaded):
    samples, subject = loaded[SUBJECTS[1]]
    windows = subject.windows
    np.testing.assert_array_equal(windows.labels, samples.labels[windows.sample_stop - 1])
    assert np.any(~windows.eligible)
    assert np.all(windows.scoring_segments[~windows.eligible] == -1)
    for first, last, eligible in zip(
        windows.sample_start, windows.sample_stop, windows.eligible, strict=True
    ):
        assert eligible == bool(np.all(samples.labels[first:last] != EXCLUDED))


def test_chain_restarts_at_breaks_and_missing_windows(loaded):
    _, subject = loaded[SUBJECTS[2]]
    windows = subject.windows
    restart = np.r_[True, windows.chains[1:] != windows.chains[:-1]]
    new_segment = np.r_[True, windows.physical_segments[1:] != windows.physical_segments[:-1]]
    assert np.all(restart[new_segment])
    assert np.any(restart & ~new_segment)  # a too-short window interrupts the chain


def test_truncated_recording_reproduces_the_grid(loaded, config):
    samples, subject = loaded[SUBJECTS[3]]
    full = subject.windows
    row = len(full.end_ns) // 2
    physical = int(full.physical_segments[row])
    partial = window_grid(truncate_samples(samples, full.end_ns[row], physical), config)
    rows = np.flatnonzero((full.physical_segments == physical) & (full.end_ns <= full.end_ns[row]))
    np.testing.assert_array_equal(full.end_ns[rows], partial.end_ns)
    np.testing.assert_array_equal(full.labels[rows], partial.labels)


def test_manifest_detects_changed_files(data_dir, tmp_path):
    manifest = tmp_path / "manifest.sha256"
    manifest.write_text(manifest_text(data_dir, SUBJECTS[:2]), encoding="utf-8")
    assert verify_manifest(data_dir, manifest, SUBJECTS[:2]) == tuple(sorted(SUBJECTS[:2]))
    with pytest.raises(ValueError):
        verify_manifest(data_dir, manifest, SUBJECTS[:3])
    with pytest.raises(ValueError):
        verify_manifest(data_dir, manifest, SUBJECTS[:1])
    assert verify_manifest(data_dir, manifest, SUBJECTS[:1], subset=True) == (SUBJECTS[0],)
    with pytest.raises(ValueError):
        verify_manifest(data_dir, manifest, SUBJECTS[1:3], subset=True)
    lines = manifest.read_text(encoding="utf-8").splitlines()
    manifest.write_text("0" * 64 + lines[0][64:] + "\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        verify_manifest(data_dir, manifest, SUBJECTS[:2])


def test_disallowed_subject_and_undefined_label_are_refused(data_dir, config, tmp_path):
    with pytest.raises(ValueError):
        read_samples(data_dir, SUBJECTS[0], {SUBJECTS[1]}, config)
    text = (data_dir / f"{SUBJECTS[0]}.csv").read_text(encoding="utf-8").splitlines()
    text[5] = text[5].rsplit(",", 1)[0] + ",99"
    (tmp_path / "X001.csv").write_text("\n".join(text) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="undefined raw labels"):
        read_samples(tmp_path, "X001", {"X001"}, config)
