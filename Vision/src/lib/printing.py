"""PDF siap cetak: 6 papan terpisah (A4) dan jaring-jaring kubus (A4 landscape)."""
import cv2
import numpy as np

from .board import DPI, board_size_px

# jaring-jaring kubus (dilihat dari LUAR kubus, semua papan tegak): sisi -> (kolom, baris)
#            [+Y]
#    [-X]  [+Z]  [+X]  [-Z]
#            [-Y]
NET_LAYOUT = {"+Y": (1, 0), "-X": (0, 1), "+Z": (1, 1), "+X": (2, 1), "-Z": (3, 1), "-Y": (1, 2)}


def mm(value):
    """Milimeter -> piksel @DPI."""
    return round(value / 25.4 * DPI)


def _save_pdf(page, path):
    from PIL import Image

    Image.fromarray(page).save(path, resolution=DPI)


def _draw_ruler(page, x, y):
    """Penggaris 50 mm untuk mengecek skala cetak."""
    cv2.line(page, (x, y), (x + mm(50), y), 0, 3)
    for t in range(51):
        h = mm(4) if t % 10 == 0 else mm(2.5) if t % 5 == 0 else mm(1.5)
        cv2.line(page, (x + mm(t), y), (x + mm(t), y - h), 0, 2)
    cv2.putText(page, "0", (x - mm(1), y + mm(5)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 2)
    cv2.putText(page, "50 mm", (x + mm(48), y + mm(5)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 2)


def make_faces_pdf(images, size, path):
    """6 sisi di 1 halaman A4 (2 kolom x 3 baris) + garis potong + penggaris 50 mm."""
    px = board_size_px(size)
    W, H = mm(210), mm(297)
    page = np.full((H, W), 255, np.uint8)
    gap = mm(25)
    x0, y0 = (W - 2 * px - gap) // 2, mm(30)
    for k, img in enumerate(images):
        x = x0 + (k % 2) * (px + gap)
        y = y0 + (k // 2) * (px + gap + mm(10))
        page[y:y + px, x:x + px] = img.image
        # garis potong tipis 1 mm di luar papan (abu-abu, tidak mengganggu deteksi)
        cv2.rectangle(page, (x - mm(1), y - mm(1)), (x + px + mm(1), y + px + mm(1)), 160, 1)
        cv2.putText(page, f"{img.face}  ID {img.ids[0]}-{img.ids[-1]}  (atas={img.ids[0]})",
                    (x, y - mm(3)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3, cv2.LINE_AA)

    title = (f"Kubus ChArUco 3x3 - 4x4_50 - kotak {size.square_mm}mm - marker {size.marker_mm}mm"
             f" - kubus {size.cube_mm:.0f}mm")
    cv2.putText(page, title, (mm(10), mm(12)), cv2.FONT_HERSHEY_SIMPLEX, 1.7, 0, 3, cv2.LINE_AA)
    cv2.putText(page, "Cetak 100% (BUKAN Fit to page). Ukur penggaris di bawah = 50 mm.",
                (mm(10), mm(19)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 2, cv2.LINE_AA)
    _draw_ruler(page, mm(10), H - mm(20))
    _save_pdf(page, path)


def make_net_pdf(images, size, path):
    """Jaring-jaring kubus skala asli di A4 landscape: acuan tempel stiker,
    atau dicetak di kertas stiker, digunting satu bagian lalu dilipat ke kubus."""
    px = board_size_px(size)
    W, H = mm(297), mm(210)
    page = np.full((H, W), 255, np.uint8)
    cell = mm(size.cube_mm)
    x0, y0 = (W - 4 * cell) // 2, mm(35)
    offset = (cell - px) // 2
    for img in images:
        col, row = NET_LAYOUT[img.face]
        x, y = x0 + col * cell, y0 + row * cell
        page[y + offset:y + offset + px, x + offset:x + offset + px] = img.image
    for img in images:  # garis lipat/potong abu-abu + label di luar sel
        col, row = NET_LAYOUT[img.face]
        x, y = x0 + col * cell, y0 + row * cell
        cv2.rectangle(page, (x, y), (x + cell, y + cell), 150, 2)
        label = f"{img.face} (ID {img.ids[0]}-{img.ids[-1]})"
        if img.face == "+Z":   # tengah jaring: label di area kosong kiri bawah
            label += "  <- tengah (menghadap Anda)"
            pos = (x0 + mm(2), y0 + 2 * cell + mm(8))
        elif row == 1:         # -X, +X, -Z: label di atas sel
            pos = (x + mm(2), y - mm(3))
        else:                  # +Y, -Y: label di kanan sel
            pos = (x + cell + mm(2), y + cell // 2)
        cv2.putText(page, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3, cv2.LINE_AA)

    lines = [
        f"Jaring kubus ChArUco {size.cube_mm:.0f} mm - cetak 100% A4 LANDSCAPE (bukan Fit to page)",
        "Dilihat dari LUAR kubus. Semua tulisan/papan tegak = marker 'atas' (ID kecil) di atas.",
        "Pegang kubus: +Z menghadap Anda, +Y di atas, +X di kanan, -X di kiri, -Y di bawah, -Z di belakang.",
    ]
    for k, text in enumerate(lines):
        cv2.putText(page, text, (mm(10), mm(10 + 7 * k)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3,
                    cv2.LINE_AA)
    _save_pdf(page, path)
