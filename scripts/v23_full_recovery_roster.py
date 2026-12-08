"""Inventory every current-scan keyframe without requiring future supervision."""
from bisect import bisect_right
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path


def recovery_windows(sensors, blocked):
    """Enumerate every keyframe, including scene ends; neither targets nor future sweeps are used."""
    grouped = defaultdict(lambda:defaultdict(list))
    for row in sensors.values():
        grouped[row["scene"]][row["channel"]].append(row)
    for scene, streams in sorted(grouped.items()):
        for stream in streams.values():
            stream.sort(key=lambda r:r["timestamp"])
        stamps = {k:[r["timestamp"] for r in v] for k,v in streams.items()}
        lidar = streams["LIDAR_TOP"]
        for i,a in enumerate(lidar):
            if not a["is_key_frame"]:
                continue
            state, history = "complete", []
            if i < 6:
                state = "no_history"
            else:
                for offset in (-6,-4,-2,0):
                    l = lidar[i+offset]
                    item = {"lidar":l["token"],"lidar_us":l["timestamp"],"offset":offset}
                    for channel,field in (("RADAR_FRONT","radar"),("CAM_FRONT","cam")):
                        j = bisect_right(stamps[channel],l["timestamp"]) - 1
                        if j < 0:
                            state = "no_causal_input"
                            break
                        other = streams[channel][j]
                        item[field],item[field+"_us"] = other["token"],other["timestamp"]
                    if state != "complete":
                        break
                    if any(item[k] in blocked for k in ("lidar","cam","radar")):
                        state = "quarantined_alias"
                        break
                    history.append(item)
            yield {"scene":scene,"anchor":a["token"],"anchor_us":a["timestamp"],
                   "status":state,"history":history if state=="complete" else []}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--split",default="val")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    audit = json.loads((args.manifest/"audit.json").read_bytes())
    names = set(json.loads((args.manifest/"split.json").read_bytes())[args.split])
    aliases = json.loads((args.manifest/"physical_aliases.json").read_bytes())
    blocked = {r["token"] for a in aliases if a["cross_split"] for r in a["records"]}
    with (args.manifest/"sensors.jsonl").open(encoding="utf8") as f:
        sensors = {r["token"]:r for r in map(json.loads,f) if r["scene"] in names}
    rows = list(recovery_windows(sensors,blocked))
    if len(rows) != audit["windows_by_split"][args.split]["anchors"]:
        raise ValueError("Roster did not enumerate every LiDAR keyframe")
    counts = dict(Counter(r["status"] for r in rows))
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"roster.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row)+"\n")
    result = dict(dataset=audit["dataset"],split=args.split,scenes=len(names),frames=len(rows),
                  status=counts,payload_size_verified=audit["payload_size_verified"],
                  inputs_sha256=audit["artifacts"]["sensors.jsonl"]["sha256"])
    (args.output/"counts.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()


