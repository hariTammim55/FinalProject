#!/usr/bin/env python3
"""Buat kubus ChArUco: 6 sisi papan 3x3 + JSON layout + PDF siap cetak.

Output:
    cube/layout/charuco_cube_board.json      layout 3D marker + sudut catur di frame kubus
    cube/print/faces/faceN_<face>_IDa-b.png  satu PNG per sisi (skala asli, 600 dpi)
    cube/print/charuco_cube_A4.pdf           6 sisi dalam 1 halaman A4
    cube/print/charuco_cube_net_A4.pdf       jaring-jaring kubus, A4 landscape

Jalankan:
    pixi run generate
    pixi run generate --square-mm 16.6 --marker-mm 13 --cube-mm 50
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # Vision/ -> import src.lib

from src.lib import paths  # noqa: E402
from src.lib.board import CubeSize, generate_cube, save_face_images  # noqa: E402
from src.lib.layout import save_config  # noqa: E402
from src.lib.printing import make_faces_pdf, make_net_pdf  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--square-mm", type=float, default=16.6)
    parser.add_argument("--marker-mm", type=float, default=13.0)
    parser.add_argument("--cube-mm", type=float, default=50.0)
    args = parser.parse_args()
    size = CubeSize(args.square_mm, args.marker_mm, args.cube_mm)

    config, images = generate_cube(size)
    for folder in (paths.LAYOUT_DIR, paths.PRINT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    save_config(config, paths.BOARD_STANDARD)
    save_face_images(images, paths.FACES_DIR)
    make_faces_pdf(images, size, paths.FACES_PDF)
    make_net_pdf(images, size, paths.NET_PDF)

    print(f"Selesai -> {paths.CUBE_DIR}")
    print(f"  papan {3 * size.square_mm:.1f} mm, kotak {size.square_mm} mm, marker {size.marker_mm} mm")
    print(f"  Cetak PDF dengan skala 100% (jangan 'Fit to page'), lalu ukur marker = {size.marker_mm} mm.")


if __name__ == "__main__":
    main()
