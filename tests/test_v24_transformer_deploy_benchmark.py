import hashlib

import numpy as np
import pytest
from scripts import v24_transformer_deploy_benchmark as b


def test_npz_must_match_registered_file_and_each_tensor(tmp_path):
    path = tmp_path/"window.npz"
    data = np.arange(4, dtype=np.float32)
    np.savez(path, times=data)
    digest = b.engine.file_hash(path)
    p = dict(provided_sha256=[digest], input_names=["times"],
             input_sha256={"provided_0":{"times":hashlib.sha256(data.tobytes()).hexdigest()}})
    arrays, observed = b.checked_input(path, p)
    assert observed == digest and np.array_equal(arrays["times"], data)
    for bad in (dict(p, provided_sha256=[]), dict(p, provided_sha256=[digest]*2),
                dict(p, input_names=["future_label"]), dict(p, input_sha256={"provided_0":{"times":"wrong"}})):
        with pytest.raises(ValueError):
            b.checked_input(path, bad)


def create_runs(tmp_path):
    runs = []
    for n, name in enumerate(b.BACKENDS):
        out = tmp_path / name
        out.mkdir()
        rows = [dict(index=b.latency.WARMUP+i, wall_ms=n+1., cuda_span_ms=n+.5) for i in range(b.latency.MEASURED)]
        b.latency.write_csv(out/"timing.csv", rows)
        b.write(out/"timing.json", dict(backend=name, precision="fp32", paired={"npz_sha256":"common"},
            stats={"wall":b.latency.statistics([n+1.]*b.latency.MEASURED), "torch_peak_allocated_mib":20},
            raw_sha256=b.engine.file_hash(out/"timing.csv")))
        runs.append(out)
    return runs


def test_batch_one_comparison_recomputes_latency_and_rejects_unpaired_input(tmp_path):
    runs = create_runs(tmp_path)
    rows = b.compare(runs)
    assert [r["wall_p50_ms"] for r in rows] == [1,2,3]
    assert rows[1]["windows_per_second"] == 500
    with pytest.raises(ValueError, match="one native"):
        b.compare([runs[0]]*3)
    path = runs[1]/"timing.json"
    receipt = b.read(path)
    receipt["paired"]["npz_sha256"] = "different"
    import json
    path.write_text(json.dumps(receipt), encoding="utf8")
    with pytest.raises(ValueError, match="Different observed input"):
        b.compare(runs)


def test_comparison_rejects_changed_raw_samples(tmp_path):
    runs = create_runs(tmp_path)
    with (runs[0]/"timing.csv").open("a", encoding="utf8") as f:
        f.write("extra")
    with pytest.raises(ValueError, match="changed"):
        b.compare(runs)
