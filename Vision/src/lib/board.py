"""Desain kubus ChArUco: 6 sisi, tiap sisi papan ChArUco 3x3.

Default sama dengan PDF charuco_3x3_16.6mm_4x4_50.pdf:
    DICT_4X4_50, kotak 16.6 mm, marker 13 mm, sudut papan hitam.
    Tiap sisi 4 marker di kotak putih (bentuk plus):
        ID 4k+0 = top, 4k+1 = left, 4k+2 = right, 4k+3 = bottom
"""
from dataclasses import dataclass

import cv2
import numpy as np

DPI = 600

# nama sisi, arah normal, arah "kanan" gambar, arah "atas" gambar (frame kubus)
FACES = [
    ("+X", (1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ("-X", (-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ("+Y", (0, 1, 0), (1, 0, 0), (0, 0, -1)),
    ("-Y", (0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ("+Z", (0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ("-Z", (0, 0, -1), (-1, 0, 0), (0, 1, 0)),
]
# urutan ID ChArUco OpenCV untuk 3x3: kotak putih baris demi baris (posisi, baris, kolom)
MARKER_POSITIONS = [("top", 0, 1), ("left", 1, 0), ("right", 1, 2), ("bottom", 2, 1)]


@dataclass
class CubeSize:
    square_mm: float = 16.6
    marker_mm: float = 13.0
    cube_mm: float = 50.0


@dataclass
class FaceImage:
    face: str
    ids: np.ndarray
    image: np.ndarray     # papan 3x3 grayscale @ DPI
    filename: str


def to_cube_frame(u, v, normal, right, up, half):
    """Titik (u=kanan, v=atas) di bidang sisi -> koordinat frame kubus."""
    return (np.array(normal) * half + np.array(right) * u + np.array(up) * v).round(6).tolist()


def board_size_px(size):
    """Lebar papan 3x3 dalam piksel @DPI."""
    return round(3 * size.square_mm / 25.4 * DPI)


def generate_cube(size=CubeSize()):
    """-> (config JSON layout, daftar FaceImage)."""
    sq, mk, half = size.square_mm / 1000, size.marker_mm / 1000, size.cube_mm / 2000
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    config = {
        "type": "charuco",
        "dictionary": "DICT_4X4_50",
        "cube_size_m": size.cube_mm / 1000,
        "board_squares": [3, 3],
        "square_size_m": sq,
        "marker_size_m": mk,
        "frame": "pusat kubus, sumbu sama dengan cube.xml MuJoCo",
        "corner_order": "TL, TR, BR, BL (konvensi ArUco)",
        "faces": [],
        "markers": [],
    }
    px = board_size_px(size)
    images = []
    for k, (face, normal, right, up) in enumerate(FACES):
        ids = np.arange(4 * k, 4 * k + 4)
        board = cv2.aruco.CharucoBoard((3, 3), sq, mk, dictionary, ids)
        image = board.generateImage((px, px), marginSize=0, borderBits=1)
        images.append(FaceImage(face, ids, image, f"face{k + 1}_{face}_ID{ids[0]}-{ids[-1]}.png"))

        # 4 sudut catur dalam (titik ChArUco), urutan OpenCV: baris atas dulu
        chess = [to_cube_frame(cu * sq, cv * sq, normal, right, up, half)
                 for cv in (0.5, -0.5) for cu in (-0.5, 0.5)]
        config["faces"].append({"face": face, "ids": ids.tolist(), "normal": list(normal),
                                "right": list(right), "up": list(up), "charuco_corners": chess})

        s = mk / 2
        for (position, row, col), marker_id in zip(MARKER_POSITIONS, ids):
            cu, cv = (col - 1) * sq, (1 - row) * sq  # pusat kotak, pusat papan = (0,0)
            corners = [(cu - s, cv + s), (cu + s, cv + s), (cu + s, cv - s), (cu - s, cv - s)]
            config["markers"].append({
                "id": int(marker_id), "face": face, "position": position,
                "center": to_cube_frame(cu, cv, normal, right, up, half),
                "corners": [to_cube_frame(x, y, normal, right, up, half) for x, y in corners],
            })
    return config, images


def save_face_images(images, folder):
    """Simpan PNG per sisi dengan info DPI agar ukuran fisiknya benar."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for img in images:
        Image.fromarray(img.image).save(folder / img.filename, dpi=(DPI, DPI))
