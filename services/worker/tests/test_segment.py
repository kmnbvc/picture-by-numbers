import numpy as np

from pbs_spike.geometry import polygon_iou
from pbs_spike.segment import segment
from pbs_spike.synth import draw_canonical, find_fonts, generate_regions


def test_segment_recovers_generated_regions():
    w, h = 900, 1200
    regions = generate_regions(w, h, grid=(4, 5), num_colors=12, seed=11)
    canvas, _ = draw_canonical(regions, w, h, find_fonts(), seed=11)

    result = segment(canvas, min_region_area=1500)
    detected = result["regions"]
    assert len(detected) == len(regions)

    ious = []
    for region in detected:
        ious.append(max(polygon_iou(region.polygon, np.asarray(r["polygon"])) for r in regions))
    assert float(np.mean(ious)) > 0.85

    raster = result["label_raster"]
    assert set(np.unique(raster[:, :, 0]).tolist()) == set(range(len(regions) + 1))
