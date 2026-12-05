"""Trace the pinned native CUDA polygon functions on the archived 000089 pair."""
import argparse
import json
from pathlib import Path
import pickle
import tempfile

from v35_ap_score import configure


def trace_native(archive, training, wheels, source, out):
    with tempfile.TemporaryDirectory(prefix="v4-overlap-native-") as tmp:
        _, versions = configure(wheels, source, Path(tmp))
        import numpy as np
        import numba
        from numba import cuda
        from kitti_object_eval_python import rotate_iou as native
        from kitti_object_eval_python.kitti_common import get_label_anno

        @cuda.jit
        def trace(box_a, box_b, output):
            a = cuda.local.array(8, numba.float32)
            b = cuda.local.array(8, numba.float32)
            vertices = cuda.local.array(16, numba.float32)
            native.rbbox_to_corners(a, box_a)
            native.rbbox_to_corners(b, box_b)
            count = native.quadrilateral_intersection(a, b, vertices)
            for j in range(8):
                output[1+j] = a[j]
                output[9+j] = b[j]
            output[0] = count
            for j in range(2*count):
                output[17+j] = vertices[j]
            native.sort_vertex_in_convex_polygon(vertices, count)
            for j in range(2*count):
                output[33+j] = vertices[j]
            output[49] = native.area(vertices, count)
            for i in range(4):
                output[50+i] = native.point_in_quadrilateral(a[2*i], a[2*i+1], b)
                output[54+i] = native.point_in_quadrilateral(b[2*i], b[2*i+1], a)
            point = cuda.local.array(2, numba.float32)
            for i in range(4):
                for j in range(4):
                    output[58+4*i+j] = native.line_segment_intersection(a, b, i, j, point)

        gt = get_label_anno(training / "label_2/000089.txt")
        with (archive / "detection_coverage/outlier_injection_ror.pkl").open("rb") as f:
            dt = next(row for row in pickle.load(f) if row["frame_id"] == "000089")

        def rectangle(row, idx):
            x, y, z = row["location"][idx].astype(np.float64)
            l, h, w = row["dimensions"][idx].astype(np.float64)
            return np.array([x, z, l, w, float(row["rotation_y"][idx])]), [x, y, z, l, h, w, float(row["rotation_y"][idx])]

        ref, gt7 = rectangle(gt, 4)
        pred, dt7 = rectangle(dt, 2)
        cases = []
        for dx, dz in ((0., 0.), (-2.68, -12.49), (1., 0.), (10., 30.)):
            delta = np.array([dx, dz, 0., 0., 0.])
            a = cuda.to_device((ref + delta).astype("float32"))
            b = cuda.to_device((pred + delta).astype("float32"))
            output = cuda.to_device(np.zeros(74, dtype="float32"))
            trace[1, 1](a, b, output)
            v = output.copy_to_host()
            n = int(v[0])
            # Verify the trace reproduces the exact frozen CUDA entry point.
            direct = native.rotate_iou_gpu_eval((pred+delta)[None], (ref+delta)[None], 2)[0,0]
            np.testing.assert_allclose(v[49], direct, rtol=1e-6)
            area = float(direct)
            volume = area * max(0., min(gt7[1], dt7[1])-max(gt7[1]-gt7[4], dt7[1]-dt7[4]))
            cases.append(dict(dx=dx, dz=dz, count=n, gt_corners=v[1:9].reshape(4,2).tolist(),
                pred_corners=v[9:17].reshape(4,2).tolist(), unsorted=v[17:17+2*n].reshape(n,2).tolist(),
                sorted=v[33:33+2*n].reshape(n,2).tolist(), area=area,
                gt_vertices_inside=v[50:54].tolist(), pred_vertices_inside=v[54:58].tolist(),
                edge_crossings=v[58:74].reshape(4,4).tolist(),
                iou_bev=area/(gt7[3]*gt7[5]+dt7[3]*dt7[5]-area),
                iou_3d=volume/(gt7[3]*gt7[4]*gt7[5]+dt7[3]*dt7[4]*dt7[5]-volume)))
        with out.open("x", encoding="utf8") as f:
            json.dump(dict(versions=versions, gt=gt7, prediction=dt7, cases=cases), f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "training", "wheels", "source", "out"):
        p.add_argument("--"+argument, required=True, type=Path)
    trace_native(**vars(p.parse_args()))
