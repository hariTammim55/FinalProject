"""Estimasi pose: per marker dan seluruh kubus (PnP)."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CubePose:
    rvec: np.ndarray      # (3,1) rotasi Rodrigues kubus -> kamera
    tvec: np.ndarray      # (3,1) posisi pusat kubus di frame kamera (m)
    error: float          # error reproyeksi rata-rata (px)
    n_markers: int

    def quaternion(self):
        """Quaternion (w, x, y, z) rotasi kubus -> kamera."""
        return rotation_to_quaternion(cv2.Rodrigues(self.rvec)[0])


def rotation_to_quaternion(R):
    """Matriks rotasi 3x3 -> quaternion (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def quaternion_to_rpy(q):
    """Quaternion (w, x, y, z) -> (roll, pitch, yaw) derajat.

    roll = sumbu Y, pitch = sumbu X, yaw = sumbu Z; R = Rz(yaw) Rx(pitch) Ry(roll)."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * y - x * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * x + y * z), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z - x * y), 1 - 2 * (x * x + z * z))
    return np.degrees([roll, pitch, yaw])


@dataclass
class WorldFrame:
    """Frame global = pose kubus saat tombol 'a' ditekan (kamera dianggap diam).

    Titik nol = pusat kubus saat itu; sumbu = sumbu kubus saat itu
    (layout.FRAME_TEXT: atas=+Z, kanan=-Y, kiri=-X seperti dilihat kamera)."""
    R: np.ndarray         # (3,3) rotasi global -> kamera
    t: np.ndarray         # (3,) titik nol global di frame kamera (m)

    @classmethod
    def from_pose(cls, pose):
        return cls(cv2.Rodrigues(pose.rvec)[0], pose.tvec.reshape(3).astype(float))

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["R_camera"], float), np.array(d["t_camera_m"], float))

    def to_dict(self):
        return {"R_camera": self.R.round(9).tolist(), "t_camera_m": self.t.round(9).tolist(),
                "note": "pose kubus saat tombol 'a' (frame kamera); posisi global = R^T (t - t0)"}

    def transform(self, pose):
        """Pose kubus di frame global: (posisi (3,) m, quaternion (w, x, y, z))."""
        position = self.R.T @ (pose.tvec.reshape(3) - self.t)
        rotation = self.R.T @ cv2.Rodrigues(pose.rvec)[0]
        return position, rotation_to_quaternion(rotation)


def marker_object_points(size_m):
    """4 sudut marker di frame marker sendiri (TL, TR, BR, BL), pusat (0,0,0), Z keluar."""
    s = size_m / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)


def estimate_marker_pose(corners, size_m, K, dist):
    """Pose satu marker -> (rvec, tvec) atau None."""
    ok, rvec, tvec = cv2.solvePnP(marker_object_points(size_m), corners.reshape(4, 2), K, dist,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return (rvec, tvec) if ok else None


def estimate_cube_pose(layout, ids, corners, K, dist):
    """Pose kubus dari semua marker yang ada di layout (butuh >= 2 marker).
    layout: Layout atau dict id -> titik (4,3). Return CubePose atau None."""
    object_pts, image_pts = [], []
    for marker_id, c in zip(ids, corners):
        if marker_id in layout:
            object_pts.append(layout[marker_id])
            image_pts.append(c.reshape(4, 2))
    if len(object_pts) < 2:
        return None
    object_pts, image_pts = np.concatenate(object_pts), np.concatenate(image_pts)
    ok, rvec, tvec = cv2.solvePnP(object_pts, image_pts, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    projected, _ = cv2.projectPoints(object_pts, rvec, tvec, K, dist)
    error = float(np.linalg.norm(projected.reshape(-1, 2) - image_pts, axis=1).mean())
    return CubePose(rvec, tvec, error, len(object_pts) // 4)


def errors_per_face(layout, ids, corners, pose, K, dist):
    """Error reproyeksi rata-rata (px) per sisi untuk pose kubus yang sudah dihitung."""
    errors = {}
    for marker_id, c in zip(ids, corners):
        if marker_id in layout:
            projected, _ = cv2.projectPoints(layout[marker_id], pose.rvec, pose.tvec, K, dist)
            e = np.linalg.norm(projected.reshape(-1, 2) - c.reshape(4, 2), axis=1).mean()
            errors.setdefault(layout.face_of[marker_id], []).append(e)
    return {face: float(np.mean(v)) for face, v in errors.items()}
