"""Train just the two missing original-PointNet weighted sampling arms on the frozen development cache."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from perception_lab.learning.ground_data import ground_targets
from perception_lab.learning.pointnet import ground_loss
from perception_lab.learning.terrain_sampling import terrain_training_rows
from perception_lab.learning.v33_pointnet import make_model
from v33_pointnet_train import PILOT, ROOT, evaluate, summary, write_csv, write_json
from v34_p3_terrain_train import sha, verify_and_load


class WeightedP0Frames(Dataset):
    def __init__(self, frames, sample_size, seed, weight):
        self.frames = frames
        self.sample_size = sample_size
        self.seed = seed
        self.weight = weight
        self.epoch = 0
        self.ledger = []

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        seq, frame, features, ids = self.frames[index]
        rows = terrain_training_rows(ids, self.sample_size, self.seed, self.epoch, (seq,frame), self.weight)
        targets = ground_targets(ids[rows], "expanded")
        import hashlib
        self.ledger.append(dict(epoch=self.epoch, sequence=seq, frame=frame, sampled=len(rows),
                                terrain=int((ids[rows]==72).sum()), ignored=int((targets<0).sum()),
                                roi_row_indices_sha256=hashlib.sha256(rows.astype("<i4").tobytes()).hexdigest()))
        return torch.from_numpy(features[rows,:4]), torch.from_numpy(targets)


def train(cache, pilot, seed, weight, out):
    out.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    model = make_model("P0").cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=pilot["lr"], weight_decay=pilot["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, pilot["epochs"], eta_min=pilot["final_lr"])
    dataset = WeightedP0Frames(cache["train"], pilot["sample_points"], seed, weight)
    loader = DataLoader(dataset, batch_size=pilot["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    best_score = -1
    records = []
    for epoch in range(1, pilot["epochs"]+1):
        dataset.epoch = epoch
        model.train()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        valid = positives = 0
        loss_sum = 0.
        for features, targets in loader:
            features, targets = features.cuda(), targets.cuda()
            optim.zero_grad(set_to_none=True)
            loss = ground_loss(model(features), targets)
            loss.backward()
            optim.step()
            count = int((targets>=0).sum())
            valid += count
            positives += int((targets==1).sum())
            loss_sum += loss.item()*count
        torch.cuda.synchronize()
        train_s = perf_counter()-start
        peak_mib = torch.cuda.max_memory_allocated()/2**20
        reserved_mib = torch.cuda.max_memory_reserved()/2**20
        start = perf_counter()
        val, _ = evaluate(cache["validation"], "P0", model)
        score = summary(val)["iou"]
        if not np.isfinite(loss_sum) or score is None or not np.isfinite(score):
            raise ValueError("Undefined training loss or validation metric")
        records.append(dict(epoch=epoch, train_bce=loss_sum/valid, lr=optim.param_groups[0]["lr"],
                            train_valid=valid, train_ground=positives, train_s=train_s,
                            validation_s=perf_counter()-start, train_peak_mib=peak_mib,
                            train_reserved_mib=reserved_mib, val_iou=score))
        if score > best_score:
            best_score = score
            checkpoint = dict(model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                              seed=seed, weight=weight, variant="P0", epoch=epoch, validation_iou=score,
                              parameters=sum(p.numel() for p in model.parameters()))
        scheduler.step()
    torch.save(checkpoint, out/"best.pt")
    model.load_state_dict(checkpoint["model_state"])
    write_csv(out/"epochs.csv", records)
    write_csv(out/"sampling.csv", dataset.ledger)
    scores = []
    for split in ("validation","diagnosis"):
        rows, masks = evaluate(cache[split], "P0", model, final=True)
        scores.extend(dict(split=split, **row) for row in rows)
        np.savez_compressed(out/f"{split}_masks.npz", **masks)
    write_csv(out/"per_frame.csv", scores)
    result = dict(seed=seed, weight=weight, variant="P0", parameters=checkpoint["parameters"],
                  best_epoch=checkpoint["epoch"], best_val_iou=best_score,
                  train_s=sum(r["train_s"] for r in records), validation_s=sum(r["validation_s"] for r in records),
                  peak_train_mib=max(r["train_peak_mib"] for r in records), checkpoint_sha256=sha(out/"best.pt"))
    write_json(out/"result.json",result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","cache","old-network","old-terrain"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.root/"protocol.json").read_bytes())
    if sha(a.root/"protocol.json") != sha(ROOT/"configs/v34_factorial.json"):
        raise ValueError("Frozen candidate contract differs")
    if plan["arms_to_train"] != [["P0",2],["P0",4]]:
        raise ValueError("Expected only the missing arms")
    out = a.root/"new_training"
    out.mkdir()
    pilot = json.loads(PILOT.read_bytes())
    torch.set_num_threads(2)
    legacy_plan = json.loads((ROOT/"configs/v34_p3_terrain_sampling.json").read_bytes())
    cache = verify_and_load(a.cache, a.old_network, legacy_plan, out)
    if sha(out/"cache_sha256.csv") != sha(a.old_terrain/"cache_sha256.csv"):
        raise ValueError("Different development cache from P3")
    write_json(out/"run.json",dict(argv=sys.argv, python=sys.executable, torch=str(torch.__version__),
               numpy=np.__version__, gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
               train_source_sha256=sha(Path(__file__)), protocol_sha256=sha(a.root/"protocol.json")))
    for variant, weight in plan["arms_to_train"]:
        for seed in plan["seeds"]:
            train(cache, pilot, seed, weight, out/f"{variant}_w{weight}_{seed}")


if __name__ == "__main__":
    main()
