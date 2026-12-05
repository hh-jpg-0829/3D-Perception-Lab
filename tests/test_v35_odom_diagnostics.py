"""Synthetic checks of the reported vertical error identity and weighted condition number."""
import importlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def diagnostics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("v35_odom_diagnose")


def test_forward_step_projects_past_pitch_and_current_vertical_bias(monkeypatch):
    diag = diagnostics(monkeypatch)
    prev = np.eye(4)
    prev[:3,:3] = Rotation.from_euler("y", 10, degrees=True).as_matrix()
    truth = np.eye(4)
    truth[0,3] = 2.
    estimate = truth.copy()
    estimate[2,3] = .1
    row = diag.decompose(prev, prev @ estimate, np.eye(4), truth)
    assert np.isclose(row["historical_attitude_m"], -2*np.sin(np.deg2rad(10)))
    assert np.isclose(row["local_translation_m"], .1*np.cos(np.deg2rad(10)))
    assert np.isclose(row["z_error_m"], row["historical_attitude_m"]+row["local_translation_m"])
    assert np.isclose(row["relative_pitch_deg"], 0.)


def test_weighted_spectrum_uses_jacobian_and_scaled_lever(monkeypatch):
    diag = diagnostics(monkeypatch)
    rng=np.random.default_rng(530)
    points=rng.normal(size=(60,3))
    normals=rng.normal(size=(60,3))
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    weights=rng.uniform(.1,1.,size=len(points))
    result=diag.spectrum(points,normals,weights)
    jac=np.column_stack((np.cross(points,normals),normals))
    for lever in (1,10):
        scaled=jac @ np.diag([1/lever]*3 + [1.]*3)
        hessian=scaled.T @ np.diag(weights) @ scaled
        assert np.isclose(result[f"hessian_kappa_{lever}m"], np.linalg.cond(hessian))
