"""Synthetic checks for motion-profile assignment, budget reservations and calibration."""

from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPTS = str(Path(__file__).resolve().parents[1]/"scripts")
sys.path.insert(0, SCRIPTS)
try:
    from acquire_v33_data import LimitedLedger, LIMIT_BYTES
    from audit_v33_data import checked_calibration
    from freeze_v33_windows import choose
    from v33_frozen_run import fingerprint, validate_jobs, verify_pairs
finally:
    sys.path.remove(SCRIPTS)


def test_profile_assignment_uses_motion_not_sequence_name():
    # Each synthetic drive contains exactly one candidate and matches a different target.
    stats = [(121., -90., 99.), (175., 0., 5.), (110., 0., 150.)]
    windows = {s: (np.array([0]), np.array([net]), np.array([total]), np.array([d]))
               for s, (d, net, total) in zip(("05","08","09"), stats)}
    actual = choose(windows)
    assert [actual[s][0] for s in sorted(actual)] == ["one_turn","low_turn","opposing_turns"]


def test_ledger_charges_unfinished_requests_across_restarts(tmp_path):
    ledger = LimitedLedger(tmp_path)
    ledger.reserve("scan", 0, LIMIT_BYTES)
    ledger.db.close()
    again = LimitedLedger(tmp_path)
    with pytest.raises(RuntimeError, match="3 GiB"):
        again.reserve("scan", 0, 1)
    again.db.close()


def test_calibrations_require_five_matrices_and_proper_rotation():
    mat = "1 0 0 0 0 1 0 0 0 0 1 0"
    fields = [f"{k}: {mat}" for k in ("P0","P1","P2","P3","Tr")]
    assert checked_calibration("\n".join(fields).encode()) == ["P0","P1","P2","P3","Tr"]
    with pytest.raises(ValueError):
        checked_calibration("\n".join(fields[:-1]).encode())
    fields[-1] = "Tr: -"+mat
    with pytest.raises(ValueError):
        checked_calibration("\n".join(fields).encode())


def test_method_freeze_detects_changed_bytes(tmp_path):
    artifact = tmp_path/"candidate.pt"
    artifact.write_bytes(b"synthetic model")
    expected = {str(artifact): fingerprint(artifact)}
    verify_pairs(expected)
    artifact.write_bytes(b"replaced model")
    with pytest.raises(ValueError, match="fingerprint"):
        verify_pairs(expected)


def test_method_freeze_requires_complete_unambiguous_job_schedule():
    jobs = [{"name": k, "family": k, "argv": [sys.executable, "-V"]}
            for k in ("ground", "network", "odometry")]
    validate_jobs({"jobs": jobs})
    with pytest.raises(ValueError):
        validate_jobs({"jobs": jobs[:-1]})
    with pytest.raises(ValueError):
        validate_jobs({"jobs": jobs+[jobs[0]]})
