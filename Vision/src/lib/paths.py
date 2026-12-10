"""Semua lokasi folder dan file workspace Vision (satu-satunya tempat path ditulis).

Vision/
    src/lib/         package Python (modul bersama, import sebagai "src.lib")
    src/             script CLI (pixi run ...)
    cube/layout/     JSON layout kubus (standard, mounted, reference)
    cube/print/      PDF + PNG stiker siap cetak
    cube/guide/      gambar panduan pemasangan
    data/recordings/ rekaman kamera per sesi (color, depth, poses.jsonl, meta.json)
    data/yolo/       dataset YOLO-pose (data.yaml, images, labels)
    assets/textures/ tekstur asli kubus merah-putih
    models/          bobot model (yolo11n-pose.pt)
    archive/         file lama
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # Vision/ (src/lib/paths.py)

CUBE_DIR = ROOT / "cube"
LAYOUT_DIR = CUBE_DIR / "layout"
PRINT_DIR = CUBE_DIR / "print"
FACES_DIR = PRINT_DIR / "faces"
GUIDE_DIR = CUBE_DIR / "guide"

DATA_DIR = ROOT / "data"
RECORDINGS_DIR = DATA_DIR / "recordings"
YOLO_DIR = DATA_DIR / "yolo"
TEXTURES_DIR = ROOT / "assets" / "textures"
MODELS_DIR = ROOT / "models"

BOARD_STANDARD = LAYOUT_DIR / "charuco_cube_board.json"             # pixi run generate
BOARD_MOUNTED = LAYOUT_DIR / "charuco_cube_board_mounted.json"      # tombol k di pixi run app
BOARD_REFERENCE = LAYOUT_DIR / "charuco_cube_board_reference.json"  # tombol a di pixi run app

FACES_PDF = PRINT_DIR / "charuco_cube_A4.pdf"
NET_PDF = PRINT_DIR / "charuco_cube_net_A4.pdf"
PREVIEW_IMAGE = GUIDE_DIR / "camera_preview.png"               # layout standar
CALIBRATION_PREVIEW = GUIDE_DIR / "calibration_preview.png"     # preview setelah kalibrasi


def default_board():
    """Board yang dipakai bila --board tidak diisi.
    Prioritas: hasil tombol 'a' > hasil kalibrasi stiker > layout standar."""
    for path in (BOARD_REFERENCE, BOARD_MOUNTED, BOARD_STANDARD):
        if path.exists():
            return path
    return BOARD_STANDARD
