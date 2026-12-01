import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("claim_gate_audit", ROOT / "experiments" / "04_linear_probes" / "claim_gate_audit.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def _row(**kw):
    base = {"residual": "0.01", "test_r2": "0.8", "direction": "0.95", "margin": "0.2",
            "expected": "NDVI:ND(nir,red)", "verdict": "ratio-type ND(nir,red)"}
    base.update({k: str(v) for k, v in kw.items()})
    return base


def test_a_clean_readout_passes_every_gate():
    for identity in (False, True):
        for ties in (False, True):
            assert gate.passes(_row(), 0.02, identity, ties)


def test_the_original_gate_accepted_a_wrong_pair_and_the_corrected_gate_does_not():
    wrong = _row(verdict="ratio-type ND(green,red)")
    assert gate.passes(wrong, 0.02, False, False)
    assert not gate.passes(wrong, 0.02, True, False)


def test_a_readout_that_is_not_ratio_type_fails_the_corrected_gate():
    assert not gate.passes(_row(verdict="band(nir)"), 0.02, True, False)


def test_a_tie_with_the_cutoff_counts_only_when_ties_are_kept():
    tau = 0.02
    tie = _row(residual=tau * (1 - 5e-7))
    assert gate.passes(tie, tau, True, False)
    assert not gate.passes(tie, tau, True, True)


def test_each_threshold_can_fail_the_gate():
    assert not gate.passes(_row(residual=0.05), 0.02, True, False)
    assert not gate.passes(_row(test_r2=0.3), 0.02, True, False)
    assert not gate.passes(_row(direction=0.8), 0.02, True, False)
    assert not gate.passes(_row(margin=0.05), 0.02, True, False)
