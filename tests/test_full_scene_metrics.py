"""Whole-scene uncertainty and equality of evaluation supports on synthetic counts."""
import csv
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from v23_full_scene_metrics import paired_table


def table(path,method,counts):
    with path.open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("scene","anchor","domain","sweep_offset","tp","fp","fn","evaluated_cells","method","seed"))
        for i,(tp,fp,fn,n) in enumerate(counts):
            writer.writerow((str(i),str(i),"known_occ",2,tp,fp,fn,n,method,1))


def test_paired_unit_is_whole_scene(tmp_path):
    a,b=tmp_path/"A",tmp_path/"B"
    table(a,"candidate",[(9,0,1,12),(0,0,1,1)])
    table(b,"reference",[(8,0,2,12),(1,0,0,1)])
    result=paired_table(a,b,200,42)["rows"][0]
    assert result["delta_micro_pp"] == 0
    assert result["delta_scene_macro_pp"] == pytest.approx(-45)
    assert result["micro_delta_pp_ci95"] == pytest.approx([-100,10])
    table(b,"reference",[(8,0,2,12),(1,0,0,2)])
    with pytest.raises(ValueError,match="supports differ"):
        paired_table(a,b,200,42)


def test_unannotated_slice_remains_undefined(tmp_path):
    a=tmp_path/"A"
    table(a,"candidate",[(0,0,0,0)])
    row=paired_table(a,a,200,42)["rows"][0]
    assert row["candidate_micro_iou"] is None and row["micro_delta_pp_ci95"] is None
    assert row["defined_bootstrap_draws"] == 0
