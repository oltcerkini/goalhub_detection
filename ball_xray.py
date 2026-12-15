"""Internal "x-ray" representation for ball detection (never shown in output).

3-channel uint8 image built from one BGR frame:
  ch0  top-hat: small bright blobs (ball-sized) stay bright; big white things
       (lines, shirts) are suppressed by the morphological opening
  ch1  white-mask: bright, low-saturation pixels (blurred)
  ch2  grayscale context

A ball model trained on this input must be fed the same transform at inference;
the rendered output video stays normal.
"""
import cv2
import numpy as np


def xray3(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    top = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
    top = np.clip(top.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    wm = ((s < 70) & (v > 150)).astype(np.uint8) * 255
    wm = cv2.GaussianBlur(wm, (0, 0), 1.0)
    return np.dstack([top, wm, g])
