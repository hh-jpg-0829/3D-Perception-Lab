import numpy as np

from scripts.v23_full_low_free_diagnosis import segment_intersections


def test_clearance_box_counts_only_positive_length_segments():
    origin = np.array([0.5, 0.5, 1.84])
    endpoints = np.array([[0.5,0.5,1.0], [0.5,0.5,2.0], [0.5,0.5,1.8],
                          [50.,0.5,1.79], [0.5,0.5,0.1], origin])
    np.testing.assert_array_equal(
        segment_intersections(endpoints,origin,[0,0,.3],[2,2,1.8]),
        [True,False,False,False,True,False])


def test_parallel_segments_respect_half_open_horizontal_boundary():
    for x, expected in [(0.,True),(2.,False)]:
        origin=np.array([x,1.,1.84])
        assert segment_intersections(np.array([[x,1.,0.0]]),origin,[0,0,.3],[2,2,1.8])[0] == expected
