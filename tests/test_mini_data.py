"""Offline tests on generated nuScenes-format records; no real dataset or devkit required."""
import json
import numpy as np
import pytest
from PIL import Image

from perception_lab.world_model.mini_data import MiniData, ordered_channel
from perception_lab.world_model.mini_geometry import cells, read_radar, sector_rows


def write_radar(path, *, x=2., velocity=4.):
    names = "x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state x_rms y_rms invalid_state pdh0 vx_rms vy_rms".split()
    sizes = [4, 4, 4, 1, 2, 4, 4, 4, 4, 4, 1, 1, 1, 1, 1, 1, 1, 1]
    types = "F F F I I F F F F F I I I I I I I I".split()
    fields = [(name, "<" + kind.lower() + str(size)) for name, kind, size in zip(names, types, sizes, strict=True)]
    values = np.zeros(2, dtype=fields)
    values["x"], values["vx_comp"], values["ambig_state"] = x, velocity, 3
    values["invalid_state"][1] = 7
    header = "\n".join(["# generated", "VERSION 0.7", "FIELDS "+" ".join(names),
                        "SIZE "+" ".join(map(str,sizes)), "TYPE "+" ".join(types),
                        "COUNT "+" ".join(["1"]*len(names)), "WIDTH 2", "HEIGHT 1",
                        "VIEWPOINT 0 0 0 1 0 0 0", "POINTS 2", "DATA binary", ""])
    path.write_bytes(header.encode()+values.tobytes()+b"\n")


@pytest.fixture
def mini(tmp_path):
    meta = tmp_path/"v1.0-mini"
    meta.mkdir()
    for folder in ("samples", "sweeps"):
        (tmp_path/folder).mkdir()
    channels = ("LIDAR_TOP", "CAM_FRONT", "RADAR_FRONT")
    tables = dict(scene=[dict(token="s", name="scene-test", log_token="log")],
                  sensor=[dict(token=c, channel=c) for c in channels], calibrated_sensor=[],
                  sample=[], sample_data=[], ego_pose=[], sample_annotation=[],
                  instance=[dict(token="inst", category_token="car")],
                  category=[dict(token="car", name="vehicle.car")])
    for c in channels:
        rotation = [np.sqrt(.5), 0., 0., np.sqrt(.5)] if c == "RADAR_FRONT" else [1., 0., 0., 0.]
        tables["calibrated_sensor"].append(dict(token=c+"cal", sensor_token=c, rotation=rotation,
            translation=[.3, 0., 0.] if c=="LIDAR_TOP" else [0., 0., 0.],
            camera_intrinsic=[[8., 0., 4.], [0., 8., 3.], [0., 0., 1.]] if c=="CAM_FRONT" else []))
    for i in range(19):
        stamp = 1_000_000 + 50_000*i
        tables["sample"].append(dict(token=f"s{i}", timestamp=stamp, scene_token="s"))
        tables["ego_pose"].append(dict(token=f"p{i}", rotation=[1.,0.,0.,0.], translation=[.1*i,0.,0.]))
        if i%3 == 0:
            tables["sample_annotation"].append(dict(token=f"a{i}", sample_token=f"s{i}", instance_token="inst",
                translation=[5.+.1*i,0.,0.], rotation=[1.,0.,0.,0.], size=[2.,4.,1.],
                prev=f"a{i-3}" if i else "",next=f"a{i+3}" if i<18 else ""))
        for c, lag, extension in zip(channels,(0,2000,-1000),(".pcd.bin",".jpg",".pcd"),strict=True):
            is_key=i%3==0
            rel=f"{'samples' if is_key else 'sweeps'}/{c}_{i:02d}{extension}"
            path=tmp_path/rel
            if c=="LIDAR_TOP":
                np.array([[3.,0.,.6,12.,1.],[5.,3.,.7,22.,2.],[-2.,0.,0.,3.,1.]],
                         dtype="<f4").tofile(path)
            elif c=="CAM_FRONT":
                Image.fromarray(np.full((6,8,3),i*10,np.uint8)).save(path)
            else:
                write_radar(path)
            tables["sample_data"].append(dict(token=c+str(i),prev=c+str(i-1) if i else "",
                next=c+str(i+1) if i<18 else "",timestamp=stamp+lag,is_key_frame=is_key,
                sample_token=f"s{i}",calibrated_sensor_token=c+"cal",ego_pose_token=f"p{i}",filename=rel,
                height=6 if c=="CAM_FRONT" else 0,width=8 if c=="CAM_FRONT" else 0))
    tables.update(attribute=[], visibility=[], log=[], map=[])
    for key, table in tables.items():
        (meta/f"{key}.json").write_text(json.dumps(table),encoding="utf-8")
    return tmp_path


def test_chain_pose_and_sensor_matching(mini):
    data=MiniData(mini)
    assert data.verify_files()=={"samples":21,"sweeps":36}
    assert data.windows("scene-test")==[6,7,8]
    assert data.recovery_anchors("scene-test")==[0,3,6,9,12,15,18]
    x=data.inputs("scene-test",6)
    assert x["lidar"].shape==(4,5,160,160)
    assert x["image"].shape==(4,3,224,400)
    np.testing.assert_array_equal(x["camera_valid"],[False,True,True,True])
    np.testing.assert_array_equal(x["timestamps"][:,0],[1_000_000,1_100_000,1_200_000,1_300_000])
    np.testing.assert_array_equal(x["timestamps"][:,1],[-1,1_052_000,1_152_000,1_252_000])
    assert np.all(x["timestamps"][:,1:]<=x["timestamps"][:,0,None])
    np.testing.assert_allclose(x["intrinsics"][3,0], [400.,0.,200.])
    np.testing.assert_allclose(x["anchor_from_camera"][3,0,3], -.1)
    radar=data.raw_radar("scene-test",6,6)
    np.testing.assert_allclose(radar[0], [0.,2.,0.,0.,0.,4.], atol=1e-6)
    np.testing.assert_allclose(data.raw_lidar("scene-test",4,6)[0,:3],[3.1,0.,.6])
    np.testing.assert_allclose(data.lidar_origin("scene-test",6,6), [.3,0.,0.])


def test_causal_inputs_ignore_future_and_annotations(mini):
    data=MiniData(mini)
    scene="scene-test"
    initial=data.inputs(scene,6,sector_center=0.)
    for row in data.sweeps.values():
        if row["timestamp"]>data.timestamp(scene,6):
            (mini/row["filename"]).write_bytes(b"future payload would break any reader")
    poses_file = mini / "v1.0-mini" / "ego_pose.json"
    poses = json.loads(poses_file.read_bytes())
    for i in range(7, len(poses)):
        poses[i]["rotation"] = [0., 0., 0., 0.]
    poses_file.write_text(json.dumps(poses))
    (mini/"v1.0-mini"/"sample_annotation.json").write_text("future labels are inaccessible")
    again=MiniData(mini).inputs(scene,6,sector_center=0.)
    for key in initial:
        np.testing.assert_array_equal(initial[key],again[key])
    with pytest.raises(json.JSONDecodeError):
        MiniData(mini).targets(scene,6)


def test_causal_m7_predictions_are_bitwise_unchanged(mini):
    torch = pytest.importorskip("torch")
    from perception_lab.world_model.mini_model import FEATURE_KEYS, MiniWorldModel

    scene = "scene-test"
    model = MiniWorldModel("M7", width=4).cpu().eval()

    def predict(data):
        clean = data.inputs(scene, 6)
        damaged = data.inputs(scene, 6, sector_center=0.)
        prediction = {}
        with torch.inference_mode():
            for task, inputs in (("future", clean), ("posterior", damaged)):
                batch = {k: torch.from_numpy(inputs[k][None]) for k in FEATURE_KEYS}
                prediction[task] = model(batch, task=task)
        return prediction

    data = MiniData(mini)
    before = predict(data)
    for row in data.sweeps.values():
        if row["timestamp"] > data.timestamp(scene, 6):
            (mini / row["filename"]).write_bytes(b"future payload inaccessible")
    after = predict(MiniData(mini))
    for task, values in before.items():
        for key, value in values.items():
            assert torch.equal(value, after[task][key]), (task, key)


def test_hidden_rows_not_reintroduced_and_partial_windows(mini):
    data=MiniData(mini)
    scene="scene-test"
    x=data.inputs(scene,6,sector_center=0.)
    assert x["lidar"][-1,0].sum()==1
    assert data.lidar_frame(scene,6,6)[0].sum()==2
    assert data.free_voxels(scene,6,6).shape==(160,160,3)
    raw=mini/data.scenes[scene].lidar[6]["filename"]
    rows=np.fromfile(raw,np.float32).reshape(-1,5)
    rows[0]=[18.,1.,2.,77.,9.]
    rows.tofile(raw)
    again=MiniData(mini).inputs(scene,6,sector_center=0.)
    np.testing.assert_array_equal(again["lidar"],x["lidar"])
    with pytest.raises(IndexError,match="Insufficient"):
        data.inputs(scene,0)
    first=data.inputs(scene,0,allow_partial=True)
    assert first["history_valid"].tolist()==[False,False,False,True]
    with pytest.raises(IndexError,match="Incomplete"):
        data.targets(scene,18)
    assert data.targets(scene,18,allow_partial=True)["target_valid"].tolist()==[True,False,False,False]


def test_keyframe_supervision_uses_poses_and_speed(mini):
    data=MiniData(mini)
    scene="scene-test"
    targets=data.targets(scene,6)
    assert targets["annotated"].tolist()==[True,False,True,False]
    assert targets["dynamic"][0].any() and not targets["static"][0].any()
    assert not targets["dynamic"][1].any() and not targets["box_valid"][1].any()
    b=data.boxes(scene,12,6)[0]
    np.testing.assert_allclose(b["center"], [5.6,0.,0.])
    assert b["speed"]==pytest.approx(2.)
    assert data.scene_statistics()[0]["moving_vehicles"]==7


def test_split_inventories_and_pcd_guard(mini):
    stats=[dict(scene=f"fake-{i}", moving_vehicles=10-i,moving_pedestrians=i) for i in range(10)]
    result=MiniData.freeze_split(stats)
    assert result==MiniData.freeze_split(stats[::-1])
    assert [len(result[k]) for k in ("train","val","test")]==[6,2,2]
    assert len(set(sum(result.values(),[])))==10
    (mini/"sweeps"/"LIDAR_TOP_01.pcd.bin").write_bytes(b"truncated")
    with pytest.raises(ValueError,match="missing, empty or truncated"):
        MiniData(mini).verify_files()
    path=mini/"sweeps"/"RADAR_FRONT_01.pcd"
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError,match="payload length"):
        read_radar(path)


def test_radar_pcd_exact_zero_padding_and_invalid_trailers(tmp_path):
    path = tmp_path / "radar.pcd"
    write_radar(path)
    compact = path.read_bytes()[:-1]  # remove fixture's trailing newline
    expected = read_radar(path)
    marker = b"DATA binary\n"
    header_bytes = compact.index(marker) + len(marker)
    padding = bytes(4096 - header_bytes)
    path.write_bytes(compact + padding)
    np.testing.assert_array_equal(read_radar(path), expected)
    for bad in (padding[:-1], padding + b"\0", padding[:-1] + b"X", b"\0"):
        path.write_bytes(compact + bad)
        with pytest.raises(ValueError, match="payload length"):
            read_radar(path)


def test_synthetic_raw_points_and_extrinsic_match_official_devkit(mini):
    pytest.importorskip("nuscenes")
    audit = MiniData(mini).verify_devkit()
    assert audit["scene"] == "scene-test"
    assert audit["lidar_rows"] == 3 and audit["radar_rows"] == 1


def test_half_open_grid_sector_and_chain():
    pts=np.array([[40.,0.,0.],[39.99,19.99,3.49],[0.,-20.,-.5],[1.,20.,1.],[1.,0.,-.51],[2.,0.,3.5]])
    rows,indices=cells(pts)
    assert rows.tolist()==[1,2] and indices.tolist()==[[159,159],[0,0]]
    assert sector_rows(np.array([[10,0,0],[10,4,0],[-10,0,0]])).tolist()==[True,False,False]
    with pytest.raises(ValueError,match="single start"):
        ordered_channel([dict(token="a",prev="b",next="b",timestamp=1),
                         dict(token="b",prev="a",next="a",timestamp=2)])
