from collections import Counter, defaultdict

import pytest

from plantpipe.i18n import PlantpipeError
from plantpipe.split import stratified_group_split

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def test_ungrouped_is_stratified():
    labels = ["a"] * 100 + ["b"] * 40
    groups = [str(i) for i in range(len(labels))]
    splits = stratified_group_split(labels, groups, RATIOS, seed=1)
    per = Counter(zip(labels, splits, strict=True))
    assert per[("a", "train")] == 70 and per[("a", "val")] == 15 and per[("a", "test")] == 15
    assert per[("b", "train")] == 28 and per[("b", "val")] == 6 and per[("b", "test")] == 6


def test_groups_never_cross_splits():
    labels, groups = [], []
    for g in range(30):
        for _ in range(1 + g % 5):
            labels.append("a" if g % 2 else "b")
            groups.append(f"g{g}")
    splits = stratified_group_split(labels, groups, RATIOS, seed=7)
    seen = defaultdict(set)
    for g, s in zip(groups, splits, strict=True):
        seen[g].add(s)
    assert all(len(v) == 1 for v in seen.values())
    assert set(splits) == {"train", "val", "test"}


def test_deterministic_and_seed_sensitive():
    labels = ["a"] * 50 + ["b"] * 50
    groups = [str(i // 2) for i in range(100)]
    first = stratified_group_split(labels, groups, RATIOS, seed=3)
    assert first == stratified_group_split(labels, groups, RATIOS, seed=3)
    assert first != stratified_group_split(labels, groups, RATIOS, seed=4)


def test_test_split_can_be_disabled():
    labels = ["a"] * 20 + ["b"] * 20
    groups = [str(i) for i in range(40)]
    splits = stratified_group_split(labels, groups, {"train": 0.8, "val": 0.2}, seed=0)
    assert set(splits) == {"train", "val"}


@pytest.mark.parametrize(
    "ratios",
    [
        {"train": 0.8, "val": 0.3},
        {"train": 1.0, "val": 0.0},
        {"train": 0.9, "val": 0.2, "test": -0.1},
    ],
)
def test_invalid_ratios(ratios):
    with pytest.raises(PlantpipeError):
        stratified_group_split(["a", "b"], ["1", "2"], ratios, seed=0)


def test_warns_when_class_has_too_few_groups(capsys):
    labels = ["a"] * 10 + ["b"] * 2
    groups = [str(i) for i in range(10)] + ["x", "x"]
    stratified_group_split(labels, groups, RATIOS, seed=0)
    err = capsys.readouterr().err
    assert "'b'" in err and "grupo" in err
