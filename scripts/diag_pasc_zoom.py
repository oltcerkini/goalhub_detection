"""Diagnostic: wide-tile vs zoomed perspective-crop player detection on PASC.

Reads one (or more) frames from the PASC clip, runs the pipeline's tiled player
detector at 1280, then renders a broadcast-style zoomed perspective view of the
play area (like the follow-cam, FOV 50, 1920x1080), runs the same detector on
that view, maps the crop boxes back to equirect px, and writes a side-by-side
sheet for visual comparison + counts.
"""
import sys
import cv2
import numpy as np

sys.path.insert(0, ".")
from equirect import normalize_frame  # noqa: E402
from spherical_tiling import (build_grid, tile_equirect, merge_to_equirect,  # noqa: E402
                              equirect_to_perspective, tile_pixel_to_equirect)
from ultralytics import YOLO  # noqa: E402

VIDEO = ("assets/yt_downloads/PASC U11 Red Dragons vs Deep Run Valley - "
         "2nd Half - VR180 [M_9XLrqoXdM].mkv")
SPAN, VSPAN, FOV = 180.0, 120.0, 60.0
FW, FH, ZFOV = 1920, 1080, 50.0


def load_frame(video, t_s, span=SPAN):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000.0)
    ok, raw = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("frame read failed")
    content, meta = normalize_frame(raw, span=span)
    return content, meta


def tile_dets(model, img, span, vspan, fov, conf=0.25):
    grid = build_grid(span, fov, vspan)
    dets = []
    for timg, yaw, pitch, f, tid in tile_equirect(img, grid, span, vspan=vspan):
        r = model.predict(timg, imgsz=1280, conf=conf, verbose=False)[0]
        if r.boxes is None:
            continue
        for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                           r.boxes.conf.cpu().numpy(),
                           r.boxes.xyxy.cpu().numpy()):
            if c == 0:
                dets.append({"tile_id": tid, "yaw": yaw, "pitch": pitch, "fov": f,
                             "bbox": tuple(map(float, b)), "conf": float(s)})
    merged, _ = merge_to_equirect(dets, span, img.shape[1], img.shape[0],
                                  criterion="center", vspan=vspan)
    return merged


def zoom_dets(model, img, yaw, pitch, span, vspan, conf=0.25):
    W, H = img.shape[1], img.shape[0]
    view = equirect_to_perspective(img, yaw, pitch, ZFOV, FW, FH,
                                   h_span_deg=span, v_span_deg=vspan)
    r = model.predict(view, imgsz=1280, conf=conf, verbose=False)[0]
    out = []
    if r.boxes is None:
        return view, out
    for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int),
                       r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
        if c != 0:
            continue
        x0, y0, x1, y1 = map(float, b)
        # map corners back to equirect px (use centre + edges of box)
        pts = []
        for u, v in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
            ex, ey = tile_pixel_to_equirect(u, v, yaw, pitch, ZFOV, span, W, H,
                                            out_w=FW, out_h=FH, vspan=vspan)
            pts.append((float(ex), float(ey)))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append({"bbox": [min(xs), min(ys), max(xs), max(ys)],
                    "conf": float(s), "view_bbox": [x0, y0, x1, y1]})
    return view, out


def draw(img, boxes, color, label=None):
    vis = img.copy()
    for i, b in enumerate(boxes):
        bb = b["bbox"] if isinstance(b, dict) else b
        x0, y0, x1, y1 = map(int, bb)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        if label:
            c = b.get("conf", 0)
            cv2.putText(vis, f"{label}{i}:{c:.2f}", (x0, max(12, y0 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return vis


def main():
    model = YOLO("yolo26l_vr180.pt")
    times = [float(x) for x in sys.argv[1:]] or [669.0]
    for t in times:
        content, meta = load_frame(VIDEO, t)
        H, W = content.shape[:2]
        wide = tile_dets(model, content, SPAN, VSPAN, FOV)
        # aim zoom at the play: median ground point of wide detections
        if wide:
            gx = np.median([(m["bbox"][0] + m["bbox"][2]) / 2 for m in wide])
            gy = np.median([m["bbox"][3] for m in wide])
            yaw = (gx / W - 0.5) * SPAN
            pitch = (0.5 - gy / H) * VSPAN - 8.0
        else:
            yaw, pitch = 0.0, -12.0
        view, z = zoom_dets(model, content, yaw, pitch, SPAN, VSPAN)
        # how many wide detections fall inside the zoom view bounds (equirect px)
        def _in_view(m):
            bx = (m["bbox"][0] + m["bbox"][2]) / 2
            by = m["bbox"][3]
            u, v = None, None
            # project equirect -> view via inverse check: use view corners bbox
            return bx, by
        # zoom view equirect footprint from its 4 corners
        cpts = [tile_pixel_to_equirect(u, v, yaw, pitch, ZFOV, SPAN, W, H,
                                       out_w=FW, out_h=FH, vspan=VSPAN)
                for u, v in [(0, 0), (FW, 0), (FW, FH), (0, FH)]]
        cx0 = min(p[0] for p in cpts); cx1 = max(p[0] for p in cpts)
        cy0 = min(p[1] for p in cpts); cy1 = max(p[1] for p in cpts)
        in_view = [m for m in wide
                   if cx0 <= (m["bbox"][0] + m["bbox"][2]) / 2 <= cx1
                   and cy0 <= m["bbox"][3] <= cy1]
        print(f"t={t:.1f}s wide={len(wide)} wide_in_view={len(in_view)} "
              f"zoom={len(z)} aim yaw={yaw:.1f} pitch={pitch:.1f}")
        # draw wide detections on equirect crop around play + on zoom view
        vis_w = draw(content, wide, (0, 0, 255))
        # crop the equirect around the play region for legibility
        x0 = int(max(0, gx - 600)); x1 = int(min(W, gx + 600))
        y0 = int(max(0, gy - 320)); y1 = int(min(H, gy + 160))
        vis_w = vis_w[y0:y1, x0:x1]
        cv2.imwrite(f"out/_diag_wide_{int(t)}.jpg", vis_w)

        vz = [{"bbox": b["view_bbox"], "conf": b["conf"]} for b in z]
        vis_v = draw(view, vz, (0, 255, 0), "Z")
        cv2.imwrite(f"out/_diag_zoom_{int(t)}.jpg", vis_v)

        # projected zoom boxes onto the equirect crop (red=crop-mapped boxes)
        vis_p = content.copy()
        for b in z:
            bb = b["bbox"]
            cv2.rectangle(vis_p, (int(bb[0]), int(bb[1])),
                          (int(bb[2]), int(bb[3])), (0, 255, 0), 2)
        vis_p = vis_p[y0:y1, x0:x1]
        cv2.imwrite(f"out/_diag_zoomproj_{int(t)}.jpg", vis_p)


if __name__ == "__main__":
    main()
