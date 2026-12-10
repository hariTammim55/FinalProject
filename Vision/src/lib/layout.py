"""Layout kubus: JSON <-> koordinat 3D marker, memutar stiker, menetapkan acuan frame.

Format JSON (dibuat lib.board):
    markers[]: id, face, position (top/left/right/bottom), center, corners (TL,TR,BR,BL)
    faces[]:   face, ids, normal, right, up, charuco_corners
    'sticker' (opsional) = label asli stiker bila stiker terpasang di sisi lain.
"""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import axis_name, face_normal

# Konvensi frame acuan (tombol 'a'): sumbu kubus untuk sisi atas / kanan / kiri
# seperti dilihat kamera. Ubah di sini saja; render & teks mengikuti.
FRAME_TOP = np.array([0, 0, 1.0])     # atas  = +Z
FRAME_RIGHT = np.array([0, -1.0, 0])  # kanan = -Y
FRAME_LEFT = np.array([-1.0, 0, 0])   # kiri  = -X
FRAME_TEXT = "atas=+Z, kanan=-Y, kiri=-X"


def load_config(path):
    with open(path) as f:
        return json.load(f)


def save_config(config, path):
    with open(path, "w") as f:
        json.dump(config, f, indent=1)


@dataclass
class Layout:
    """Koordinat 3D sudut marker (meter, frame kubus) + info sisi."""
    points: dict                                     # id -> array (4,3)
    face_of: dict                                    # id -> nama sisi
    normals: dict = field(default_factory=dict)      # sisi -> normal (3,)
    up_dirs: dict = field(default_factory=dict)      # sisi -> arah marker "top" (3,)

    def __bool__(self):
        return bool(self.points)

    def __contains__(self, marker_id):
        return marker_id in self.points

    def __getitem__(self, marker_id):
        return self.points[marker_id]


def load_layout(config, marker_size_m=None, faces=()):
    """config JSON -> Layout. marker_size_m beda dari JSON -> semua titik diskalakan.
    faces = daftar nama sisi yang dipakai (kosong = semua)."""
    scale = (marker_size_m / config["marker_size_m"]) if marker_size_m else 1.0
    points = {m["id"]: np.array(m["corners"], dtype=np.float64) * scale
              for m in config["markers"] if not faces or m["face"] in faces}
    face_of = {m["id"]: m["face"] for m in config["markers"]}
    normals = {m["face"]: face_normal(m["center"]) for m in config["markers"]}
    up_dirs = {}
    for m in config["markers"]:
        if m["position"] == "top":
            v = np.array(m["center"]) - normals[m["face"]] * np.abs(m["center"]).max()
            up_dirs[m["face"]] = v / np.linalg.norm(v)
    return Layout(points, face_of, normals, up_dirs)


def rotate_config(config, rotations, note):
    """Putar stiker: rotations = {nama sisi di config: matriks G 3x3}. Titik p -> G p.
    Stiker yang tidak ada di 'rotations' dibuang. Return config baru (dict)."""
    new = {k: v for k, v in config.items() if k not in ("markers", "faces")}
    new["note"] = note
    rotate = lambda pts, G: (np.array(pts) @ G.T).round(6).tolist()
    normals = {m["face"]: face_normal(np.mean([q["center"] for q in config["markers"]
                                               if q["face"] == m["face"]], axis=0))
               for m in config["markers"]}
    new["markers"] = []
    for m in config["markers"]:
        face = m["face"]
        if face not in rotations:
            continue
        G = rotations[face]
        new["markers"].append({**m, "sticker": m.get("sticker", face),
                               "face": axis_name(G @ normals[face]),
                               "center": rotate(m["center"], G),
                               "corners": rotate(m["corners"], G)})
    if "faces" in config:
        new["faces"] = []
        for fc in config["faces"]:
            if fc["face"] not in rotations:
                continue
            G = rotations[fc["face"]]
            new["faces"].append({**fc, "sticker": fc.get("sticker", fc["face"]),
                                 "face": axis_name(G @ np.array(fc["normal"])),
                                 "normal": rotate(fc["normal"], G), "right": rotate(fc["right"], G),
                                 "up": rotate(fc["up"], G),
                                 "charuco_corners": rotate(fc["charuco_corners"], G)})
    return new


def reference_rotation(rvec):
    """Rotasi Q agar, pada pose kamera rvec: sisi atas/kanan/kiri gambar = FRAME_TOP/RIGHT/LEFT.
    Return (Q, None) atau (None, pesan_gagal)."""
    R = cv2.Rodrigues(rvec)[0]
    axes = [s * e for e in np.eye(3) for s in (1, -1)]
    top = min(axes, key=lambda n: (R @ n)[1])                # y kamera ke bawah -> paling negatif
    sides = [n for n in axes if abs(n @ top) < 0.5 and (R @ n)[2] < 0]  # menghadap kamera
    if len(sides) < 2:
        return None, ("putar kubus agar 1 rusuk vertikal menghadap kamera "
                      "(sisi atas, kiri, kanan terlihat).")
    right = max(sides, key=lambda n: (R @ n)[0])
    left = min(sides, key=lambda n: (R @ n)[0])
    # Q memetakan sumbu terlihat -> sumbu konvensi: Q@top=FRAME_TOP, Q@right=FRAME_RIGHT, ...
    Q = np.outer(FRAME_TOP, top) + np.outer(FRAME_RIGHT, right) + np.outer(FRAME_LEFT, left)
    if np.linalg.det(Q) < 0:
        return None, "sisi kiri/kanan tidak bersebelahan."
    return Q, None


def set_reference(config, rvec, out_path):
    """Putar seluruh layout dengan reference_rotation(rvec), simpan. Return config baru / None."""
    Q, error = reference_rotation(rvec)
    if Q is None:
        print("Acuan gagal:", error)
        return None
    new = rotate_config(config, {m["face"]: Q for m in config["markers"]},
                        f"frame dari tombol 'a': {FRAME_TEXT}")
    save_config(new, out_path)
    print(f"Acuan tersimpan: {out_path}")
    for fc in new.get("faces", []):
        print(f"  stiker {fc['sticker']} -> sisi {fc['face']}")
    return new
