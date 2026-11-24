"""Synthetic matched camera/LiDAR inputs for the complete perturbation benchmark."""

import csv
import json
from pathlib import Path
from runpy import run_path

import matplotlib
import numpy as np
import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def test_real_entrypoint_checks_raw_rows_matches_projection_and_restores_nearest_depth(tmp_path):
    run = run_path(str(ROOT/"scripts/run_fusion_perturbation.py"))["run"]
    scene = tmp_path/"77"
    scene.mkdir()
    scope = tmp_path/"scope.json"
    scope.write_text(json.dumps({"sequences":{"77":{"scans":[6,8],"image_2":[6,8]}},
                                "dataset_layout":{"image_2":"{sequence}/{frame:06d}.png",
                                "scan":"{sequence}/{frame:06d}.bin","calib":"{sequence}/calib.txt"}}),encoding="utf-8")
    (scene/"calib.txt").write_text(
        "P2: 40 0 64 0 0 40 32 0 0 0 1 0\nTr: 0 -1 0 0 0 0 -1 0 1 0 0 0\n",encoding="ascii")
    # All visible points fall on pixel (64,32). Negative forward distance is behind the camera.
    for frame, distances in ((6, [5,15,30,40,-2]),(7,[10,12])):
        xyz = np.zeros((len(distances),4),dtype="<f4")
        xyz[:,0] = distances
        xyz.tofile(scene/f"{frame:06d}.bin")
        Image.new("RGB",(128,64),color=(20,25,35)).save(scene/f"{frame:06d}.png")
    config = ROOT/"configs/fusion_kitti.yaml"
    pipeline = ROOT/"configs/perception_kitti.yaml"
    out = tmp_path/"out"
    assert not run(tmp_path,scope,config,pipeline,out)
    meta = json.loads((out/"run_meta.json").read_bytes())
    assert (meta["requested"], meta["succeeded"], meta["processing_failed"], meta["input_issues"]) == (3,2,0,1)
    with (out/"per_frame_perturbation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows)==96
    selected = next(r for r in rows if r["frame"]=="000006" and r["condition"]=="ty_positive" and r["band"]=="all")
    assert selected["nominal_pixels"]=="1" and selected["nominal_visible"]=="4"
    assert float(selected["nominal_coverage"]) == 1/(128*64)
    assert selected["common"]=="4"
    path = out/"frames/77_000006"
    with np.load(path/"displacements.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ty_positive_rows"],[0,1,2,3])
        np.testing.assert_allclose(data["ty_positive_px"],[.4,2/15,2/30,.05],atol=1e-12)
        np.testing.assert_array_equal(data["range_band"],[0,1,1,2,0])
        assert data["geometric_label"][3] == -3
    with (out/"summary.csv").open() as stream:
        combined = next(r for r in csv.DictReader(stream) if r["condition"]=="ty_positive" and r["band"]=="all")
    assert combined["point_n"]=="6" and combined["successful_frames"]=="2"
    first = np.array([.4,2/15,2/30,.05])
    second = np.array([.2,2/12])
    assert float(combined["point_mean"])==pytest.approx(np.r_[first,second].mean())
    assert float(combined["frame_mean_px_mean"])==pytest.approx((first.mean()+second.mean())/2)
    with Image.open(path/"depth.png") as image:
        expected = matplotlib.colormaps["viridis"](5/60,bytes=True)[:3]
        np.testing.assert_array_equal(image.getpixel((64,32)),expected)
        assert image.getpixel((5,5))==(20,25,35)
    with Image.open(path/"geometry.png") as image:
        assert image.getpixel((64,32))==(255,110,35)
    assert (out/"displacement_by_range.png").is_file()
    with pytest.raises(FileExistsError):
        run(tmp_path,scope,config,pipeline,out)
