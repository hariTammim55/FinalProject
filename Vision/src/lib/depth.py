"""Pembanding jarak: Z dari PnP (marker) vs Z dari sensor depth RealSense.

Depth hanya melihat permukaan kubus, jadi yang dibandingkan adalah permukaan tiap marker.
Untuk setiap piksel di dalam kotak marker (diperkecil, tanpa piksel kosong):
    Z_pnp   = Z titik potong sinar kamera piksel itu dengan bidang sisi kubus (pose PnP)
    Z_depth = nilai depth piksel itu
    dZ      = median(Z_depth - Z_pnp)    (keduanya Z sepanjang sumbu optik kamera, meter)
Per piksel (bukan median depth vs pusat marker) agar sisi yang miring tidak membuat bias.
Lihat cara membaca hasil di DepthCheck.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

SHRINK = 0.6          # kotak marker diperkecil ke 60% agar tepi yang noisy tidak ikut
MIN_PIXELS = 30       # piksel depth valid minimum per marker
MIN_FACING = 0.35     # cos sudut minimum antara normal sisi dan arah pandang (~70 derajat)


@dataclass
class DepthCheck:
    """Hasil satu frame.

    dz      median dZ semua marker (m). ~0 -> PnP cocok dengan depth.
    spread  simpangan dZ antar marker (m). Besar -> noise depth / pose goyang.
    ratio   median Z_depth / Z_pnp. Konstan != 1 di berbagai jarak -> ukuran stiker
            sebenarnya = marker_size * ratio (PnP salah skala).
    per_face  sisi -> median dZ (m). Satu sisi beda jauh -> stiker sisi itu bermasalah.
    """
    dz: float
    spread: float
    ratio: float
    n_markers: int
    per_face: dict


def compare_depth(layout, ids, corners, pose, depth_m, K, dist):
    """Bandingkan pose PnP dengan depth (H, W) dalam meter (sudah di-align ke gambar warna).
    Return DepthCheck, atau None bila tidak ada marker dengan depth valid."""
    if depth_m is None or pose is None:
        return None
    R = cv2.Rodrigues(pose.rvec)[0]
    t = pose.tvec.reshape(3)
    rows = []   # (sisi, dZ, rasio)
    for marker_id, c in zip(ids, corners):
        if marker_id not in layout:
            continue
        face = layout.face_of[marker_id]
        center_cam = R @ layout[marker_id].mean(axis=0) + t
        normal_cam = R @ layout.normals[face]
        if -normal_cam @ (center_cam / np.linalg.norm(center_cam)) < MIN_FACING:
            continue  # sisi terlalu miring terhadap kamera -> depth tidak andal
        pixels, z_depth = marker_pixels(depth_m, c)
        if pixels is None:
            continue
        # sinar kamera tiap piksel (x, y, 1) -> potong bidang sisi: n . (s*ray) = n . P0
        rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        rays = np.column_stack([rays, np.ones(len(rays))])
        z_pnp = (normal_cam @ center_cam) / (rays @ normal_cam)
        rows.append((face, float(np.median(z_depth - z_pnp)), float(np.median(z_depth / z_pnp))))
    if not rows:
        return None
    dz = np.array([r[1] for r in rows])
    per_face = {}
    for face, d, _ in rows:
        per_face.setdefault(face, []).append(d)
    return DepthCheck(dz=float(np.median(dz)), spread=float(dz.std()),
                      ratio=float(np.median([r[2] for r in rows])), n_markers=len(rows),
                      per_face={f: float(np.median(v)) for f, v in per_face.items()})


def marker_pixels(depth_m, corners):
    """Piksel (N,2) float dan depth-nya (N,) di dalam kotak marker yang diperkecil,
    hanya yang depth-nya valid; (None, None) bila terlalu sedikit."""
    pts = corners.reshape(4, 2)
    center = pts.mean(axis=0)
    inner = (center + (pts - center) * SHRINK).round().astype(np.int32)
    x, y, w, h = cv2.boundingRect(inner)
    H, W = depth_m.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return None, None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, inner - [x0, y0], 1)
    vs, us = np.nonzero(mask)
    z = depth_m[vs + y0, us + x0]
    valid = z > 0
    if valid.sum() < MIN_PIXELS:
        return None, None
    return np.column_stack([us + x0, vs + y0])[valid].astype(np.float64), z[valid].astype(np.float64)


class DepthAverage:
    """Rata-rata bergerak beberapa frame terakhir (angka per frame cukup noisy)."""

    def __init__(self, n=30):
        self.items = deque(maxlen=n)

    def add(self, check):
        if check is not None:
            self.items.append(check)

    def clear(self):
        self.items.clear()

    def mean(self):
        """(dZ, rasio, jumlah frame) rata-rata, atau None."""
        if not self.items:
            return None
        return (float(np.mean([c.dz for c in self.items])),
                float(np.mean([c.ratio for c in self.items])), len(self.items))
