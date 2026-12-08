"""Check manifest timestamps and role identity with a synthetic four-sweep window."""
import copy
import json
import sqlite3

import pytest
import numpy as np

from perception_lab.world_model.full_training_data import validate_window
from perception_lab.world_model.full_box_labels import build_box_index, load_boxes


def window():
    sensors, history, targets = {}, [], []
    for offset in (-6, -4, -2, 0, 2, 6, 10):
        stamp = 500_000+offset*50_000
        sensor = {"channel":"LIDAR_TOP","timestamp":stamp,"scene":"a","is_key_frame":offset in (0,10),
                  "sample_token":str(offset)}
        token=str(offset)
        sensors[token]=sensor
        if offset<=0:
            for key,ch in (("c","CAM_FRONT"),("r","RADAR_FRONT")):
                sensors[key+token]={**sensor,"channel":ch,"timestamp":stamp-12}
            history.append(dict(offset=offset,lidar=token,lidar_us=stamp,cam="c"+token,cam_us=stamp-12,
                                radar="r"+token,radar_us=stamp-12))
        if offset>=0:
            targets.append(dict(offset=offset,lidar=token,delta_us=stamp-500_000,
                                annotation_sample=token if sensor["is_key_frame"] else None))
    both={"anchor":"0","scene":"a","split":"train"}
    return {**both,"history":history,"anchor_us":500_000}, {**both,"targets":targets}, sensors


def test_causal_keyframe_window():
    validate_window(*window())


@pytest.mark.parametrize("change", ("future_camera","swapped_group","future_label","future_input","wrong_anchor","scene"))
def test_manifest_role_changes_rejected(change):
    row, target, sensors = copy.deepcopy(window())
    if change=="future_camera":
        row["history"][0]["cam_us"] += 100
        sensors[row["history"][0]["cam"]]["timestamp"] += 100
    elif change=="swapped_group":
        target["split"]="val"
    elif change=="future_label":
        target["targets"][1]["annotation_sample"]="0"
    elif change=="future_input":
        row["history"][0]["lidar"]="2"
        row["history"][0]["lidar_us"]=sensors["2"]["timestamp"]
    elif change=="wrong_anchor":
        row["anchor_us"]+=1
    else:
        sensors[row["history"][1]["radar"]]["scene"]="b"
    with pytest.raises(ValueError):
        validate_window(row,target,sensors)


def test_box_index_keeps_speed_and_rejects_other_scene(tmp_path):
    scenes = [dict(token="t", name="train"), dict(token="v", name="val")]
    samples = [dict(token=k, scene_token=s, timestamp=i*500000) for i,(k,s) in
               enumerate([("a","t"),("b","t"),("c","t"),("empty","t"),("hidden","v")])]
    boxes = [dict(token=k,sample_token=k,prev=p,next=n,translation=[i,0.,1.],
                  rotation=[1.,0.,0.,0.],size=[1.,2.,3.]) for i,(k,p,n) in
             enumerate([("a","","b"),("b","a","c"),("c","b",""),("hidden","","")])]
    for table, rows in (("scene",scenes),("sample",samples),("sample_annotation",boxes)):
        (tmp_path/(table+".json")).write_text(json.dumps(rows), encoding="utf8")
    path = tmp_path/"labels.sqlite"
    build_box_index(path, tmp_path, {"train"})
    connection = sqlite3.connect(path)
    try:
        np.testing.assert_array_equal(load_boxes(connection,"b"), [[1.,0.,1.,1.,0.,0.,0.,1.,2.,3.,2.]])
        assert load_boxes(connection,"empty").shape == (0,11)
        with pytest.raises(ValueError,match="split"):
            load_boxes(connection,"hidden")
    finally:
        connection.close()
