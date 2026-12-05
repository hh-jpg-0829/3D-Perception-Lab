import importlib.util
from pathlib import Path

import numpy as np


source=Path(__file__).resolve().parents[1]/"scripts/v33_ground_eval.py"
spec=importlib.util.spec_from_file_location("v33_ground_benchmark_tests",source)
benchmark=importlib.util.module_from_spec(spec)
# The stable project's tests must not require the optional native wheel or psutil.
# psutil is only required for real process memory measurements.
spec.loader.exec_module(benchmark)


def test_labels_and_boundaries_have_identical_denominators_across_methods():
    ids=np.array([0,1,40,48,70,72,10])
    pred=np.array([1,0,1,1,1,0,0],dtype=bool)
    x=np.array([-10.,0.,4.999,5.,19.999,20.,35.])
    by={(row["subset"],row["definition"]):row for row in benchmark.confusion(pred,ids,x)}
    assert [by["all","strict"][k] for k in ("tp","fp","fn","tn","ignored")]==[1,2,0,2,2]
    assert [by["all","expanded"][k] for k in ("tp","fp","fn","tn","ignored")]==[2,1,1,1,2]
    for key,expected in (("near",3),("mid",2),("far",2)):
        assert sum(by[key,"expanded"][k] for k in ("tp","fp","fn","tn","ignored"))==expected
    assert by["far","expanded"]["terrain_n"]==1
    assert by["far","expanded"]["terrain_tp"]==0
