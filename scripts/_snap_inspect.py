import json
import sys

sys.path.insert(0, "calib")
from calib_overlay import render_overlay

for name in ("clean_raw", "clean_snapped", "noisy_4", "noisy_4_snapped",
             "noisy_8", "noisy_8_snapped"):
    p = f"out/_rob_{name}_cal.json"
    try:
        cal = json.load(open(p))
    except Exception as e:
        print(name, "missing", e)
        continue
    q = cal.get("quality", {})
    print(f"{name:18s} valid={q.get('valid')} med_px={q.get('med_px', -1):.2f} "
          f"n_pts={q.get('n_points')} span={cal.get('span_deg', 0):.1f} "
          f"vspan={cal.get('vspan_deg', 0):.1f} suspect={q.get('suspect_labels')}")
    render_overlay(cal, "calib/frame_85s.jpg", None,
                   f"out/_rob_{name}_ov.jpg", scale=0.5)
