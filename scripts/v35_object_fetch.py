"""Fetch only the authorized KITTI Object validation members, with a persistent transfer cap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import ssl
import struct
from threading import Lock
from time import sleep
from urllib.parse import urlparse
from urllib.request import getproxies, proxy_bypass
import zlib

import numpy as np
from pip._vendor import urllib3
from fetch_kitti_subset import publish
from v35_detector_inventory import central_directory, PACKAGES


CAP = 11 * 1024**3
CHUNK = 2 * 1024**2


class Transfers:
    def __init__(self, path, overhead):
        self.lock = Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS http (id INTEGER PRIMARY KEY, kind TEXT, start INTEGER, budget INTEGER, received INTEGER)")
        self.db.execute("INSERT INTO http(kind,start,budget,received) VALUES ('metadata',0,?,?)", (overhead,overhead))
        self.db.commit()
        self.used = self.db.execute("SELECT SUM(budget) FROM http").fetchone()[0]

    def reserve(self, kind, start, n):
        with self.lock:
            if self.used + n > CAP:
                raise RuntimeError("11 GiB download cap")
            row = self.db.execute("INSERT INTO http(kind,start,budget) VALUES (?,?,?)", (kind,start,n))
            self.db.commit()
            self.used += n
            return row.lastrowid

    def finish(self, request, n):
        with self.lock:
            old, = self.db.execute("SELECT budget FROM http WHERE id=?", (request,)).fetchone()
            self.db.execute("UPDATE http SET budget=?,received=? WHERE id=?", (n,n,request))
            self.db.commit()
            self.used += n - old


def make_jobs(rows, packages):
    jobs = []
    metadata = 0
    for kind, package in packages.items():
        archive, receipt = central_directory(package["url"])
        metadata += receipt["metadata_received_bytes"]
        if receipt["directory_sha256"] != package["directory_sha256"] or receipt["etag"] != package["etag"]:
            raise ValueError("ZIP changed after approval")
        with archive:
            entries = sorted(archive.infolist(), key=lambda e: e.header_offset)
            shift = receipt["central_offset"] - archive.start_dir
            wanted = {r["member"]:r for r in rows if r["kind"] == kind}
            group = []
            for i, entry in enumerate(entries):
                begin = entry.header_offset + shift
                end = entries[i+1].header_offset + shift if i+1 < len(entries) else receipt["central_offset"]
                if entry.filename not in wanted or (group and end-group[0][0]>4*1024**2):
                    if group:
                        jobs.append((kind, group))
                    group = []
                if entry.filename in wanted:
                    group.append((begin, end, wanted[entry.filename]))
            if group:
                jobs.append((kind, group))
    # Process all four modalities early enough for a streaming inference consumer.
    jobs.sort(key=lambda j: min(int(r["id"]) for _,_,r in j[1]))
    if sum(len(g) for _,g in jobs) != len(rows):
        raise ValueError("Incomplete HTTP plan")
    return jobs, metadata


def valid(blob, r):
    if len(blob) != int(r["unpacked_bytes"]) or f"{zlib.crc32(blob):08x}" != r["expected_crc32"]:
        raise ValueError("Invalid length/CRC: " + r["member"])
    if r["kind"] == "velodyne" and (not blob or len(blob)%16 or not np.isfinite(np.frombuffer(blob,"<f4")).all()):
        raise ValueError("Invalid scan: " + r["id"])
    if r["kind"] == "image_2" and not blob.startswith(bytes.fromhex("89504e470d0a1a0a")):
        raise ValueError("Invalid PNG")


def run(args):
    rows = list(csv.DictReader((args.plan/"object_val_manifest.csv").open(encoding="utf8")))
    if (set(r["kind"] for r in rows) != set(PACKAGES) or len(rows)!=15076
            or len({r["id"] for r in rows})!=3769 or len({r["member"] for r in rows}) != len(rows)):
        raise ValueError("Unexpected approved inventory")
    for r in rows:
        if r["member"] != f"training/{r['kind']}/{r['id']}{PACKAGES[r['kind']][1]}" or not r["id"].isdecimal():
            raise ValueError("Unexpected path")
    plan = json.loads((args.plan/"inventory.json").read_bytes())
    args.log.mkdir(parents=True, exist_ok=True)
    jobs, lookup_bytes = make_jobs(rows,plan["packages"])
    # Conservatively budget the successful inventory lookup and the original interrupted preflight too.
    ledger = Transfers(args.log/"network.sqlite3",lookup_bytes + 2*sum(p["metadata_received_bytes"] for p in plan["packages"].values()))
    proxy = getproxies().get("https")
    host = urlparse(next(iter(plan["packages"].values()))["url"]).hostname
    options = dict(maxsize=args.workers,block=True,ssl_context=ssl.create_default_context())
    pool = urllib3.ProxyManager(proxy, **options) if proxy and not proxy_bypass(host) else urllib3.PoolManager(**options)

    def fetch(job):
        kind, group = job
        out = []
        def record(blob, r):
            valid(blob, r)
            out.append(dict(**r, sha256=sha256(blob).hexdigest()))
        if all((args.data/r["member"]).exists() for _,_,r in group):
            for _,_,r in group:
                record((args.data/r["member"]).read_bytes(),r)
            return out
        p = plan["packages"][kind]
        begin, end = group[0][0], group[-1][1]
        body = bytearray()
        errors = 0
        while begin + len(body) < end:
            start = begin + len(body)
            stop = min(start + CHUNK, end)
            key = ledger.reserve(kind,start,stop-start)
            response = None
            count = 0
            try:
                response = pool.request("GET",p["url"],headers={"Range":f"bytes={start}-{stop-1}",
                    "If-Match":p["etag"], "Accept-Encoding":"identity"},preload_content=False,
                    retries=False,redirect=False,timeout=urllib3.Timeout(connect=10,read=35))
                if (response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{p['archive_bytes']}"
                        or response.headers.get("ETag") != p["etag"]):
                    raise ValueError(f"Unexpected response {response.status} for {kind}/{start}")
                while count < stop-start:
                    chunk = response.read(min(131072,stop-start-count),decode_content=False)
                    if not chunk:
                        break
                    body.extend(chunk)
                    count += len(chunk)
                if not count:
                    raise OSError("Empty response")
                ledger.finish(key,count)
                errors = 0
            except (OSError,urllib3.exceptions.HTTPError) as error:
                errors += 1
                if errors > 5:
                    raise
                print("Retry",kind,start,count,str(error),flush=True)
                sleep(errors)
            finally:
                if response is not None:
                    if count != stop-start:
                        response.close()
                    response.release_conn()
        for offset, limit, r in group:
            base = offset-begin
            fields = struct.unpack_from("<4s5H3I2H",body,base)
            name_len, extra = fields[-2:]
            if fields[0]!=b"PK\x03\x04" or body[base+30:base+30+name_len].decode("ascii")!=r["member"]:
                raise ValueError("Unexpected local ZIP header")
            first = base+30+name_len+extra
            last = first+int(r["compressed_bytes"])
            if last > limit-begin:
                raise ValueError("Overlapping ZIP member")
            blob = bytes(body[first:last])
            if fields[3] == 8:
                blob = zlib.decompress(blob,-15)
            elif fields[3] != 0:
                raise ValueError("Unsupported compression")
            record(blob,r)
            path = args.data/r["member"]
            if path.exists():
                valid(path.read_bytes(),r)
            else:
                publish(path,blob)
        return out

    receipts = []
    print(len(jobs),"limited member-range groups",args.workers,"workers",flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for i, completed in enumerate(executor.map(fetch,jobs),1):
            receipts.extend(completed)
            if i%200 == 0:
                print(i,len(receipts),ledger.used,flush=True)
    with (args.log/"verified.csv").open("x",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=receipts[0]); writer.writeheader(); writer.writerows(receipts)
    print("verified files",len(receipts),"conservative transferred bytes",ledger.used,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("--workers",type=int,default=24)
    run(p.parse_args())
