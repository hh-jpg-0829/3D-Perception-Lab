"""Plan an Object-val evaluation from ZIP directories only. Never open a dataset member."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
from urllib.request import Request, urlopen
from zipfile import ZipFile


BUCKET = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
PACKAGES = {"velodyne": ("data_object_velodyne.zip", ".bin"),
            "image_2": ("data_object_image_2.zip", ".png"),
            "calib": ("data_object_calib.zip", ".txt"),
            "label_2": ("data_object_label_2.zip", ".txt")}


def central_directory(url):
    with urlopen(Request(url, method="HEAD"), timeout=30) as response:
        size, etag = int(response.headers["Content-Length"]), response.headers["ETag"]
    received = 0

    def metadata(start, stop):
        nonlocal received
        n = stop - start
        if not 0 <= start < stop <= size or n > 4 * 1024**2:
            raise ValueError("Unreasonable central-directory range")
        chunks = []
        position = start
        while position < stop:
            last = min(position + 192 * 1024, stop) - 1
            req = Request(url, headers={"Range": f"bytes={position}-{last}", "If-Match": etag,
                                        "Accept-Encoding": "identity"})
            with urlopen(req, timeout=45) as response:
                if (response.status != 206 or response.headers["ETag"] != etag
                        or response.headers["Content-Range"] != f"bytes {position}-{last}/{size}"):
                    raise ValueError("Archive changed or server ignored range")
                data = response.read(last - position + 1)
                if not data:
                    raise ValueError("Empty central-directory response")
                received += len(data)
                chunks.append(data)
                position += len(data)
        return b"".join(chunks)

    tail = metadata(size - 22, size)
    signature, disk, central_disk, _, _, directory_size, offset, comment = struct.unpack("<4s4H2IH", tail)
    if signature != b"PK\x05\x06" or disk or central_disk or comment:
        raise ValueError("Unsupported EOCD")
    preceding = metadata(size - 42, size - 22)
    end = size - 22
    if preceding.startswith(b"PK\x06\x07"):
        _, disk, start, disks = struct.unpack("<4sIQI", preceding)
        if disk or disks != 1:
            raise ValueError("Multi-disk archive")
        record = metadata(start, size - 42)
        if not record.startswith(b"PK\x06\x06"):
            raise ValueError("Missing ZIP64 EOCD")
        directory_size, offset = struct.unpack_from("<QQ", record, 40)
        end, tail = start, record + preceding + tail
    if offset + directory_size != end:
        raise ValueError("Inconsistent central directory offsets")
    central = metadata(offset, end)
    receipt = dict(url=url, etag=etag, archive_bytes=size, central_offset=offset, metadata_received_bytes=received,
                   directory_sha256=sha256(central).hexdigest())
    return ZipFile(BytesIO(central + tail)), receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.source_zip) as source:
        prefix = source.namelist()[0].split("/")[0] + "/"
        hashes = {}
        for name in ("train", "val", "test"):
            name_path = f"data/kitti/ImageSets/{name}.txt"
            blob = source.read(prefix + name_path)
            ids = blob.decode("ascii").split()
            expected = {"val": 3769, "train": 3712, "test": 7518}[name]
            if len(ids) != expected or len(set(ids)) != expected:
                raise ValueError(f"Unexpected author split {name}")
            hashes[name] = sha256(blob).hexdigest()
            if name == "val":
                val = ids
            if name == "train":
                train = ids
        if set(val) & set(train):
            raise ValueError("Validation and training IDs overlap")
        code_paths = ("tools/cfgs/kitti_models/pointpillar.yaml", "tools/cfgs/dataset_configs/kitti_dataset.yaml",
                      "pcdet/datasets/kitti/kitti_dataset.py", "pcdet/datasets/kitti/kitti_object_eval_python/eval.py",
                      "pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou.py")
        code_hashes = {p: sha256(source.read(prefix + p)).hexdigest() for p in code_paths}
    details, packages = [], {}
    for kind, (filename, suffix) in PACKAGES.items():
        with_directory, receipt = central_directory(BUCKET + filename)
        with with_directory as archive:
            for idx in val:
                member = f"training/{kind}/{idx}{suffix}"
                info = archive.getinfo(member)
                details.append(dict(id=idx, kind=kind, url=receipt["url"], member=member,
                                    compressed_bytes=info.compress_size, unpacked_bytes=info.file_size,
                                    expected_crc32=f"{info.CRC:08x}"))
        entries = [r for r in details if r["kind"] == kind]
        packages[kind] = dict(**receipt, count=len(entries),
                              selected_compressed_bytes=sum(r["compressed_bytes"] for r in entries),
                              selected_unpacked_bytes=sum(r["unpacked_bytes"] for r in entries))
        print(kind, packages[kind], flush=True)
    with (args.out / "object_val_manifest.csv").open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    receipt = dict(split_sha256=hashes, code_sha256=code_hashes, packages=packages, frames=len(val),
                   source_zip_sha256=sha256(args.source_zip.read_bytes()).hexdigest(),
                   weights_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
                   free_bytes=shutil.disk_usage(args.out).free, dataset_members_downloaded=0)
    (args.out / "inventory.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
