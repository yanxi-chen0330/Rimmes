import json

import pytest

from rimmes.config import DEFAULT_SPLITS
from rimmes.splits import final_folds, make_folds, partition, set_key, validation_folds


def test_shipped_folds_are_reproduced():
    split = json.loads((DEFAULT_SPLITS / "split.json").read_text(encoding="utf-8"))
    development = split["development"]
    folds = make_folds(development, 5)
    text = json.dumps(folds, ensure_ascii=False, indent=2) + "\n"
    assert text.encode("utf-8") == (DEFAULT_SPLITS / "folds.json").read_bytes()
    final = json.dumps(final_folds(development, 5), ensure_ascii=False, indent=2) + "\n"
    assert final.encode("utf-8") == (DEFAULT_SPLITS / "final_folds.json").read_bytes()
    assert len(set(development) | set(split["test"])) == 31


def test_partition_is_deterministic_and_complete():
    subjects = tuple(f"S{i:03d}" for i in range(1, 12))
    first, second = partition(subjects, 5), partition(subjects, 5)
    assert first == second
    assert sorted(sid for fold in first for sid in fold) == list(subjects)
    assert max(map(len, first)) - min(map(len, first)) <= 1


def test_validation_folds_checks():
    subjects = tuple(f"S{i:03d}" for i in range(1, 9))
    folds = final_folds(subjects, 4)
    assert len(validation_folds(folds, subjects)) == 4
    with pytest.raises(KeyError):
        validation_folds(folds, subjects[1:])
    with pytest.raises(ValueError):
        set_key(("S001", "S001"))
