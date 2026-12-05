import numpy as np

from membrane_topology_audit import confusion, metrics_from_confusion, paired_bootstrap, pooled_paired_bootstrap


def test_confusion_and_metrics_for_perfect_predictions():
    counts = confusion(np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0]))
    assert counts == {"tp": 2, "tn": 2, "fp": 0, "fn": 0}
    values = metrics_from_confusion(counts)
    assert values["balanced_accuracy"] == 1.0
    assert values["macro_f1"] == 1.0
    assert values["tmd_recall"] == 1.0
    assert values["non_tmd_recall"] == 1.0


def test_paired_bootstrap_is_deterministic():
    counts = {"tp": 1, "tn": 1, "fp": 1, "fn": 1}
    candidate = [{"id": "a", "balanced_accuracy": 0.8, "counts": counts},
                 {"id": "b", "balanced_accuracy": 0.7, "counts": counts}]
    control = [{"id": "a", "balanced_accuracy": 0.7, "counts": counts},
               {"id": "b", "balanced_accuracy": 0.7, "counts": counts}]
    first = paired_bootstrap(candidate, control, 11, draws=1000)
    second = paired_bootstrap(candidate, control, 11, draws=1000)
    assert first == second
    assert first["n_proteins"] == 2
    assert first["delta"] > 0


def test_pooled_paired_bootstrap_is_deterministic():
    counts = {"tp": 1, "tn": 1, "fp": 1, "fn": 1}
    candidate = [{"id": "a", "counts": counts}, {"id": "b", "counts": counts}]
    control = [{"id": "a", "counts": counts}, {"id": "b", "counts": counts}]
    first = pooled_paired_bootstrap(candidate, control, 11, draws=1000)
    second = pooled_paired_bootstrap(candidate, control, 11, draws=1000)
    assert first == second
    assert first["delta"] == 0.0
