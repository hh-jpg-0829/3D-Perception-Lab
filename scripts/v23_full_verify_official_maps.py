"""Verify the four frozen nuScenes map masks without decoding their pixels."""

import argparse
import hashlib
import json
from pathlib import Path
from struct import unpack_from
from zlib import crc32


MAP_TABLE_SHA256 = "6b1d504987d0630e7e32affb7ae0d99fe9b427c757a315ec2f56fb09ebd1bfce"

# The hashes agree with the archived score lock and official copies.
# Each tuple contains the compressed size, width, height, and SHA-256.
MAPS = {
    "maps/36092f0b03a857c6a3403e25b4b7aab3.png": (
        1537492, 29795, 21181,
        "05ca03d0ba4bba61d84b4bdb6144abb93ec8923554fe116af4aa859f21af5652",
    ),
    "maps/37819e65e09e5547b8a3ceaefba56bb2.png": (
        1410125, 28083, 29229,
        "55de71c4a70289eba0cbf2c75f8d2f81580e94c422d8d9a7e6b0740ca2f7a289",
    ),
    "maps/53992ee3023e5494b90c316c183be829.png": (
        1060975, 15856, 20250,
        "bbbd05286eea0835844548922834781309e0542a75a12f38bf247b04a04c85f3",
    ),
    "maps/93406b464a165eaba6d9de76ca09f5da.png": (
        1784272, 32286, 36871,
        "0f125aa902db06fd2ba17cbddd10c602124f59991b9b4061c13e281f2e476373",
    ),
}


def checked_bytes(path, size, expected_hash):
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Size or SHA-256 differs for {path}")
    return data


def verify_png(data, width, height):
    if data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError("Invalid PNG signature or IHDR")
    if unpack_from(">IIBBBBB", data, 16) != (width, height, 8, 0, 0, 0, 0):
        raise ValueError("PNG dimensions or format differ from the frozen mask")

    position = 8
    saw_image_data = False
    while position + 12 <= len(data):
        length, kind = unpack_from(">I4s", data, position)
        end = position + 8 + length
        if end + 4 > len(data) or crc32(data[position + 4:end]) != unpack_from(">I", data, end)[0]:
            raise ValueError("PNG chunk is truncated or has an invalid CRC")
        position = end + 4
        saw_image_data |= kind == b"IDAT"
        if kind == b"IEND" and length == 0 and position == len(data) and saw_image_data:
            return
    raise ValueError("Missing image data or complete IEND")


def verify_maps(root):
    metadata = checked_bytes(root / "v1.0-trainval" / "map.json", 3606, MAP_TABLE_SHA256)
    if {entry["filename"] for entry in json.loads(metadata)} != MAPS.keys():
        raise ValueError("Unexpected map files in the frozen metadata")

    hashes = {}
    for name, (size, width, height, expected_hash) in MAPS.items():
        verify_png(checked_bytes(root / name, size, expected_hash), width, height)
        hashes[name] = expected_hash
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Extracted nuScenes Full data root")
    args = parser.parse_args()
    try:
        hashes = verify_maps(args.root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Map verification failed: {error}\n")
    print(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
