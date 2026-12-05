"""Freeze an observable-motion pilot and verify the frontal axes using full-val sensor data.

Run only after the independent Clean score admits stage 1. The selection uses
front-radar returns and calibration, before any recovery-arm scores are read.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import v5_smoke_manifest as manifest
else:
    import v5_smoke_manifest as manifest


def front_sector(points):
    x, y = points[:, 0], points[:, 1]
    return (x > 0) & (np.abs(np.arctan2(y, x)) <= np.deg2rad(15.))


def select_pilot(rows, count=30):
    """Rank by the fraction of all keyframes with an observable moving front return."""
    total, active, observations = Counter(), Counter(), Counter()
    for r in rows:
        scene = r['scene_name']
        total[scene] += 1
        active[scene] += r['dynamic_front_returns'] > 0
        observations[scene] += r['dynamic_front_returns']
    if not 0 < count <= len(total):
        raise ValueError('Pilot exceeds the available scenes')
    scenes = sorted(total, key=lambda s: (-active[s] / total[s], -active[s], s))
    return [dict(rank=i+1, scene_name=s, keyframes=total[s], active_frames=active[s],
                 fraction=active[s]/total[s], dynamic_front_returns=observations[s], selected=i < count)
            for i, s in enumerate(scenes)]


def transform_xyz(xyz, matrix):
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]


def project_camera(xyz, camera_from_ego, intrinsic, width, height):
    camera = transform_xyz(xyz, camera_from_ego)
    uvw = camera @ np.asarray(intrinsic).T
    front = camera[:, 2] > 0
    uv = np.full((len(camera), 2), np.nan)
    np.divide(uvw[:, :2], uvw[:, 2:3], out=uv, where=front[:, None])
    visible = front & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv, visible


def write_table(path, rows):
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(root, gate, output):
    from nuscenes.utils.data_classes import RadarPointCloud
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.utils.splits import val
    from pyquaternion import Quaternion

    gate_bytes = gate.read_bytes()
    report = json.loads(gate_bytes)
    if (report.get('status'), report.get('admit_next_stage'), report.get('samples'), report.get('scenes')) != (
            'scored', True, 6019, 150):
        raise ValueError('Completed, admitted Clean full-val score required')
    output.mkdir(parents=True, exist_ok=False)
    meta = root / 'v1.0-trainval'
    scene = {s['token']: s['name'] for s in manifest.table(meta, 'scene') if s['name'] in val}
    sample = {s['token']: s for s in manifest.table(meta, 'sample') if s['scene_token'] in scene}
    if len(scene) != 150 or len(sample) != 6019:
        raise ValueError('Official val metadata incomplete')
    cal = manifest.by_token(manifest.table(meta, 'calibrated_sensor'))
    sensor = manifest.by_token(manifest.table(meta, 'sensor'))
    by_cal = {key: sensor[c['sensor_token']]['channel'] for key, c in cal.items()}
    lidar, camera, radar = {}, {}, defaultdict(list)
    for r in manifest.table(meta, 'sample_data'):
        token = r['sample_token']
        if token not in sample:
            continue
        channel = by_cal[r['calibrated_sensor_token']]
        if channel == 'RADAR_FRONT':
            radar[sample[token]['scene_token']].append(r)
        elif r['is_key_frame'] and channel in ('LIDAR_TOP', 'CAM_FRONT'):
            target = lidar if channel == 'LIDAR_TOP' else camera
            if token in target:
                raise ValueError('Duplicate sensor keyframe')
            target[token] = r
    if set(lidar) != set(sample) or set(camera) != set(sample):
        raise ValueError('Missing front camera or lidar metadata')
    pose_keys = {r['ego_pose_token'] for group in (lidar.values(), camera.values(), *(radar.values())) for r in group}
    pose = {p['token']: p for p in manifest.table(meta, 'ego_pose') if p['token'] in pose_keys}

    @lru_cache(maxsize=8192)
    def matrix(table, token, inverse=False):
        r = (pose if table == 'pose' else cal)[token]
        return transform_matrix(r['translation'], Quaternion(r['rotation']), inverse=inverse)

    times = {}
    for key, group in radar.items():
        group.sort(key=lambda r: r['timestamp'])
        times[key] = [r['timestamp'] for r in group]
        if len(set(times[key])) != len(group):
            raise ValueError('Ambiguous radar timestamps')
    frames, alignment, marked = [], [], set()
    ordered = sorted(sample, key=lambda k: (scene[sample[k]['scene_token']], sample[k]['timestamp'], k))
    for token in ordered:
        scene_token = sample[token]['scene_token']
        l = lidar[token]
        inv_pose = matrix('pose', l['ego_pose_token'], True)
        j = bisect_right(times.get(scene_token, []), l['timestamp']) - 1
        r = radar[scene_token][j] if j >= 0 else None
        motion_count = 0
        if r is not None:
            # Filtering states and velocity never touches annotations or detector predictions.
            raw = RadarPointCloud.from_file(str(root / manifest.filename(r, 'RADAR_FRONT')),
                                            invalid_states=[0], dynprop_states=[0, 2, 6], ambig_states=[3]).points.T
            ego_from_radar = inv_pose @ matrix('pose', r['ego_pose_token']) @ matrix('cal', r['calibrated_sensor_token'])
            xyz = transform_xyz(raw[:, :3], ego_from_radar)
            velocity3 = np.column_stack((raw[:, 8:10], np.zeros(len(raw)))) @ ego_from_radar[:3, :3].T
            speed = np.linalg.norm(velocity3[:, :2], axis=1)
            motion_count = int(np.count_nonzero(front_sector(xyz) & (np.linalg.norm(xyz[:, :2], axis=1) <= 50)
                                                & (speed >= .5) & (speed <= 40)))
        frames.append(dict(scene_name=scene[scene_token], sample_token=token, lidar_timestamp_us=l['timestamp'],
                           radar_token=r['token'] if r else '', radar_age_us=l['timestamp']-r['timestamp'] if r else '',
                           dynamic_front_returns=motion_count))
        if r is None or scene_token in marked:
            continue
        # First eligible real keyframe in each scene. Camera metadata is for geometry audit only.
        c = camera[token]
        cam_from_ego = (matrix('cal', c['calibrated_sensor_token'], True) @ matrix('pose', c['ego_pose_token'], True)
                        @ matrix('pose', l['ego_pose_token']))
        xyz_l = np.fromfile(root / manifest.filename(l, 'LIDAR_TOP'), dtype='<f4').reshape(-1, 5)[:, :3]
        xyz = transform_xyz(xyz_l, matrix('cal', l['calibrated_sensor_token']))
        sector = xyz[front_sector(xyz)]
        intrinsic = np.asarray(cal[c['calibrated_sensor_token']]['camera_intrinsic'])
        _, visible = project_camera(sector, cam_from_ego, intrinsic, c['width'], c['height'])
        rays = np.asarray([[20, 20*np.tan(np.deg2rad(a)), 1] for a in (-15, 0, 15)])
        pixels, ray_visible = project_camera(rays, cam_from_ego, intrinsic, c['width'], c['height'])
        axis = ego_from_radar[:3, 0]
        radar_axis_deg = float(np.rad2deg(np.arctan2(axis[1], axis[0])))
        if not (len(sector) and visible.any() and ray_visible.all() and pixels[0, 0] > pixels[1, 0] > pixels[2, 0]
                and abs(radar_axis_deg) <= 15):
            raise ValueError(f'Frontal geometry check failed for {token}')
        alignment.append(dict(scene_name=scene[scene_token], sample_token=token, front_camera=c['token'],
                              width=c['width'], height=c['height'], camera_lidar_delta_us=c['timestamp']-l['timestamp'],
                              sector_points=len(sector), projected_points=int(visible.sum()),
                              radar_axis_deg=radar_axis_deg, projected_sector_boundary_u=pixels[:, 0].tolist()))
        marked.add(scene_token)
    ranking = select_pilot(frames)
    if len(marked) != 150:
        raise ValueError('Missing real alignment audit for some scenes')
    write_table(output/'pilot_ranking.csv', ranking)
    write_table(output/'radar_frame_counts.csv', frames)
    write_table(output/'front_alignment.csv', alignment)
    chosen = {r['scene_name'] for r in ranking if r['selected']}
    selections = [f['sample_token'] for f in frames if f['scene_name'] in chosen]
    summary = dict(scenes=sorted(chosen), sample_tokens=selections, pilot_frames=len(selections),
                   evidence_sha256={name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                                    for name in ('pilot_ranking.csv', 'radar_frame_counts.csv', 'front_alignment.csv')},
                   anchor_availability='sensor timestamps only; arrival/processing delay is not logged',
                   pilot_design='motion-rich diagnostic subset, full val is the population comparison',
                   clean_score_sha256=hashlib.sha256(gate_bytes).hexdigest(),
                   pilot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'manifest.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ['dataroot', 'clean-score', 'output']:
        ap.add_argument('--'+flag, type=Path, required=True)
    args = ap.parse_args()
    run(args.dataroot, args.clean_score, args.output)
