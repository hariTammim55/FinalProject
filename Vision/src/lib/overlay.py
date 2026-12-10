"""Overlay teks dan input tombol di jendela OpenCV."""
import cv2
import numpy as np

GREEN, RED, YELLOW, ORANGE = (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 165, 255)


def put_label(image, text, pos, color=GREEN):
    """Teks kecil dengan latar hitam agar terbaca di gambar apa pun."""
    (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = pos
    cv2.rectangle(image, (x - 3, y - h - 4), (x + w + 3, y + baseline + 2), (0, 0, 0), -1)
    cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_markers(image, ids, corners):
    if ids:
        cv2.aruco.drawDetectedMarkers(image, corners, np.array(ids).reshape(-1, 1))


def read_key():
    """Tombol yang ditekan (huruf kecil) atau '' ; ESC -> 'q'."""
    k = cv2.waitKey(1) & 0xFF
    return "q" if k == 27 else (chr(k).lower() if k != 255 else "")
