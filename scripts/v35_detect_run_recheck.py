"""Compare three frozen validation positions with OpenPCDet's native get_infos / __getitem__ path."""
import argparse
import json
import os
from pathlib import Path
import pickle

import numpy as np

from v35_detect_run import MODEL, sha


def compare(run,training,out):
    import torch
    import pcdet
    from pcdet.config import cfg,cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network,load_data_to_gpu
    receipt=json.loads((run/"freeze.json").read_bytes())
    root=Path(receipt["source"])
    if not Path(pcdet.__file__).resolve().is_relative_to(root):
        raise ValueError("Unexpected installed OpenPCDet source")
    os.chdir(root/"tools")
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml",cfg)
    ids=(run/"frame_ids.txt").read_text().splitlines()
    chosen=[ids[j] for j in (0,len(ids)//2,len(ids)-1)]
    dataset=KittiDataset(dataset_cfg=cfg.DATA_CONFIG,class_names=cfg.CLASS_NAMES,training=False,root_path=training.parent)
    dataset.kitti_infos=dataset.get_infos(num_workers=1,has_label=True,count_inside_pts=False,sample_id_list=chosen)
    net=build_network(model_cfg=cfg.MODEL,num_class=len(cfg.CLASS_NAMES),dataset=dataset)
    weight=next(Path(p) for p,digest in receipt["files"].items() if digest==MODEL)
    if sha(weight)!=MODEL: raise ValueError("Weight checksum changed")
    net.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu")["model_state"],strict=True)
    net.cuda().eval()
    rows=[]
    with torch.inference_mode():
        for i,stem in enumerate(chosen):
            data=dataset.collate_batch([dataset[i]])
            load_data_to_gpu(data)
            pred,_=net(data)
            expected=dataset.generate_prediction_dicts(data,pred,cfg.CLASS_NAMES)[0]
            with (run/"per_frame"/(stem+".pkl")).open("rb") as f: actual=pickle.load(f)
            fields={key:bool(np.array_equal(expected[key],actual[key])) for key in actual}
            rows.append(dict(frame=stem,boxes=len(expected["name"]),matches_by_field=fields))
    with out.open("x") as f:
        json.dump(rows,f,indent=2)
    if not all(all(r["matches_by_field"].values()) for r in rows):
        raise RuntimeError("Report contains a mismatch")
    print("Native validation info + getitem prediction matched on all fields:",chosen)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--training",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_object_val_v35/training")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    compare(args.run,args.training,args.out)
