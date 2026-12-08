"""Three fixed KITTI Object validation examples with official camera-coordinate 3D boxes."""
import argparse
import csv
import os
from pathlib import Path
import pickle

import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS={"Car":"#e69f00","Pedestrian":"#56b4e9","Cyclist":"#cc79a7"}
EDGES=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))


def draw_boxes(image, anno, calibration, predicted):
    from pcdet.utils.box_utils import boxes3d_to_corners3d_kitti_camera
    draw=ImageDraw.Draw(image)
    for i,name in enumerate(anno["name"]):
        if name not in COLORS:
            continue
        box=np.r_[anno["location"][i],anno["dimensions"][i],anno["rotation_y"][i]]
        xyz=boxes3d_to_corners3d_kitti_camera(box[None,:])[0]
        label=str(name)
        if predicted:
            label+=f" {anno['score'][i]:.2f}"
        near=.1
        for a,b in EDGES:
            p,q=xyz[a].copy(),xyz[b].copy()
            if max(p[2],q[2])<near:
                continue
            if p[2]<near:
                p=p+(near-p[2])/(q[2]-p[2])*(q-p)
            if q[2]<near:
                q=q+(near-q[2])/(p[2]-q[2])*(p-q)
            uv,_=calibration.rect_to_img(np.stack((p,q)))
            draw.line([tuple(uv[0]),tuple(uv[1])],fill=COLORS[name],width=2)
        # KITTI 2D box provides a visible anchor even on a truncated object.
        x,y=np.maximum(0,anno["bbox"][i,:2])
        draw.text((x,y),label,fill=COLORS[name],stroke_width=1,stroke_fill="black")


def examples(run, training, out):
    from pcdet.utils.calibration_kitti import Calibration
    ids=(run/"frame_ids.txt").read_text().splitlines()
    with (run/"gt_annos.pkl").open("rb") as f:
        gt=pickle.load(f)
    with (run/"det_annos.pkl").open("rb") as f:
        dt=pickle.load(f)
    if not (len(ids)==len(gt)==len(dt)==3769):
        raise ValueError("Require full official val")
    out.mkdir(exist_ok=False)
    rows=[]
    for j in (0,len(ids)//2,len(ids)-1):
        frame=ids[j]
        if dt[j]["frame_id"]!=frame or gt[j]["frame_id"]!=frame:
            raise ValueError("Frame ordering differs")
        with Image.open(training/"image_2"/(frame+".png")) as f:
            original=f.convert("RGB")
        calibration=Calibration(str(training/"calib"/(frame+".txt")))
        header=30
        w,h=original.size
        sheet=Image.new("RGB",(w,2*(h+header)),"#151515")
        font_file=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        font=ImageFont.truetype(str(font_file),16) if font_file.is_file() else ImageFont.load_default()
        for k, (values,predicted,legend) in enumerate(((gt[j],False,"KITTI labels | Car / Pedestrian / Cyclist"),
                (dt[j],True,"PointPillars | all predictions at official threshold 0.10 | labels show confidence"))):
            panel=original.copy()
            draw_boxes(panel,values,calibration,predicted)
            y=k*(h+header)
            sheet.paste(panel,(0,y+header))
            ImageDraw.Draw(sheet).text((8,y+4),f"Val {frame}   {legend}",fill="white",font=font)
        sheet.save(out/(frame+".png"))
        rows.append(dict(order_index=j,id=frame,GT_target_classes=sum(x in COLORS for x in gt[j]["name"]),
                         predicted_boxes=len(dt[j]["name"]),selection="first, middle, last val position"))
    with (out/"selection.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--training",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_object_val_v35/training")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    examples(a.run,a.training,a.out)
