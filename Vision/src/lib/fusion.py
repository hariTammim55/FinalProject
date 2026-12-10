"""Fusion RGB + depth: pose 6D kubus dari optimasi gabungan (Levenberg-Marquardt).

Mulai dari pose PnP (RGB), lalu cari rvec, tvec yang meminimalkan sekaligus:
  1) error reproyeksi sudut marker ArUco           (piksel / PIXEL_SIGMA)
  2) jarak titik depth ke bidang sisi kubus         (meter  / sigma depth)
Titik depth = piksel di dalam kotak marker (diperkecil) yang di-back-project dengan depth-nya,
lalu dibandingkan dengan bidang stiker tempat marker itu (point-to-plane).

Bobot: depth tiap marker dihitung seolah DEPTH_SAMPLES_PER_MARKER pengukuran independen
(noise depth antar piksel saling berkorelasi, jadi ratusan piksel != ratusan pengukuran).
Residual memakai bobot Huber agar piksel depth yang salah (jari, tepi, pantulan) tidak dominan.

Hasil: rotasi tetap ditentukan terutama oleh sudut marker (RGB), posisi -- terutama Z --
ikut ditarik ke depth yang tidak bergantung pada ukuran cetak stiker.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .depth import MIN_FACING, marker_pixels
from .pose import CubePose

PIXEL_SIGMA = 1.5              # px: ketidakpastian sudut marker (deteksi + pemasangan stiker)
DEPTH_SIGMA = 0.0015           # m: ketidakpastian depth rata-rata satu marker (~40 cm, D435)
DEPTH_SAMPLES_PER_MARKER = 4   # bobot efektif depth per marker (lihat docstring modul)
MAX_POINTS_PER_MARKER = 60     # piksel depth yang dipakai per marker (dicuplik rata)
HUBER = 2.0                    # ambang Huber (dalam satuan sigma)
MAX_ITERATIONS = 15


@dataclass
class FusedPose(CubePose):
    """CubePose hasil fusion. error = error reproyeksi (px) pada pose gabungan."""
    depth_rms: float = 0.0        # RMS jarak titik depth ke bidang sisi (m)
    n_depth_points: int = 0
    n_depth_markers: int = 0
    iterations: int = 0


def depth_points(layout, ids, corners, pose, depth_m, K, dist):
    """Titik depth 3D (frame kamera) + normal dan jarak bidang stikernya (frame kubus).
    Return (P (N,3), normals (N,3), offsets (N,), sigma (N,), n_marker)."""
    R = cv2.Rodrigues(pose.rvec)[0]
    t = pose.tvec.reshape(3)
    P, normals, offsets, sigmas, n_markers = [], [], [], [], 0
    for marker_id, c in zip(ids, corners):
        if marker_id not in layout:
            continue
        corners_cube = layout[marker_id]
        normal = layout.normals[layout.face_of[marker_id]]
        center_cam = R @ corners_cube.mean(axis=0) + t
        if -(R @ normal) @ (center_cam / np.linalg.norm(center_cam)) < MIN_FACING:
            continue  # sisi terlalu miring -> depth tidak andal
        pixels, z = marker_pixels(depth_m, c)
        if pixels is None:
            continue
        step = max(1, len(z) // MAX_POINTS_PER_MARKER)
        pixels, z = pixels[::step], z[::step]
        rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        P.append(np.column_stack([rays, np.ones(len(rays))]) * z[:, None])
        normals.append(np.repeat(normal[None], len(z), axis=0))
        offsets.append(np.full(len(z), normal @ corners_cube.mean(axis=0)))
        sigmas.append(np.full(len(z), DEPTH_SIGMA * np.sqrt(len(z) / DEPTH_SAMPLES_PER_MARKER)))
        n_markers += 1
    if not P:
        return None
    return (np.concatenate(P), np.concatenate(normals), np.concatenate(offsets),
            np.concatenate(sigmas), n_markers)


def fuse_pose(layout, ids, corners, pose, depth_m, K, dist):
    """Pose gabungan RGB + depth. Return FusedPose, atau None bila depth tidak valid
    (pakai pose RGB saja)."""
    if pose is None or depth_m is None:
        return None
    data = depth_points(layout, ids, corners, pose, depth_m, K, dist)
    if data is None:
        return None
    P, normals, offsets, sigmas, n_depth_markers = data
    object_pts, image_pts = [], []
    for marker_id, c in zip(ids, corners):
        if marker_id in layout:
            object_pts.append(layout[marker_id])
            image_pts.append(c.reshape(4, 2))
    object_pts, image_pts = np.concatenate(object_pts), np.concatenate(image_pts)

    def residuals(rvec, tvec):
        projected = cv2.projectPoints(object_pts, rvec, tvec, K, dist)[0].reshape(-1, 2)
        r_pixel = ((projected - image_pts) / PIXEL_SIGMA).ravel()
        R = cv2.Rodrigues(rvec)[0]
        X = (P - tvec.reshape(1, 3)) @ R          # titik depth ke frame kubus: R^T (P - t)
        r_depth = (np.einsum("ij,ij->i", X, normals) - offsets) / sigmas
        return np.concatenate([r_pixel, r_depth])

    def apply(rvec, tvec, delta):
        """Update kecil: rotasi di frame kamera exp(d_omega) R, translasi + d_t."""
        R = cv2.Rodrigues(delta[:3])[0] @ cv2.Rodrigues(rvec)[0]
        return cv2.Rodrigues(R)[0], tvec + delta[3:].reshape(3, 1)

    rvec, tvec = pose.rvec.astype(float).copy(), pose.tvec.astype(float).copy()
    lam, iterations = 1e-3, 0
    r = residuals(rvec, tvec)
    for iterations in range(1, MAX_ITERATIONS + 1):
        w = np.minimum(1.0, HUBER / np.maximum(np.abs(r), 1e-12))   # bobot Huber (IRLS)
        J = np.empty((len(r), 6))
        for k in range(6):                     # Jacobian numerik (6 parameter saja)
            delta = np.zeros(6)
            delta[k] = 1e-6
            J[:, k] = (residuals(*apply(rvec, tvec, delta)) - r) / 1e-6
        JW = J * w[:, None]
        A, g = JW.T @ J, JW.T @ r
        cost = float(w @ r ** 2)
        while True:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            new_rvec, new_tvec = apply(rvec, tvec, step)
            new_r = residuals(new_rvec, new_tvec)
            if float(w @ new_r ** 2) < cost:
                rvec, tvec, r, lam = new_rvec, new_tvec, new_r, max(lam / 10, 1e-9)
                break
            lam *= 10
            if lam > 1e6:
                break
        if lam > 1e6 or np.abs(step).max() < 1e-8:
            break

    n_pixel = 2 * len(image_pts)
    projected = r[:n_pixel].reshape(-1, 2) * PIXEL_SIGMA
    error = float(np.linalg.norm(projected, axis=1).mean())
    depth_rms = float(np.sqrt(np.mean((r[n_pixel:] * sigmas) ** 2)))
    return FusedPose(rvec, tvec, error, pose.n_markers, depth_rms, len(P), n_depth_markers,
                     iterations)
