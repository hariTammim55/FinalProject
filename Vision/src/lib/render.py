"""Render sintetis kubus ChArUco seperti dilihat kamera + preview layout."""
import cv2
import numpy as np

from . import paths
from .detection import detect_markers, make_detector
from .layout import FRAME_LEFT, FRAME_RIGHT, FRAME_TEXT, FRAME_TOP, load_config, load_layout
from .pose import estimate_cube_pose

PREVIEW_TITLE = (f"Tampilan kamera yang benar: {FRAME_TEXT}",
                 "Panah hijau = arah marker 'atas' (ID terkecil di tiap sisi)")


def corner_camera(direction=None, distance=0.35, up=FRAME_TOP):
    """Pose kamera (R, t) yang melihat pusat kubus dari 'direction' (frame kubus),
    dengan sumbu 'up' kubus menghadap ke atas di gambar.
    Default: pojok antara sisi atas, kanan, kiri konvensi frame (FRAME_*)."""
    if direction is None:
        direction = 0.9 * FRAME_TOP + FRAME_RIGHT + FRAME_LEFT
    position = np.array(direction, float) / np.linalg.norm(direction) * distance
    z = -position / np.linalg.norm(position)
    y = -np.array(up, float)
    y -= z * (y @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    R = np.stack([x, y, z])
    return R, -R @ position


def render_cube(config, face_images, R, t, K, image_size=(1000, 800), labels=True):
    """Gambar BGR kubus. face_images: dict label stiker -> papan grayscale."""
    W, H = image_size
    half = config["cube_size_m"] / 2
    rvec = cv2.Rodrigues(R)[0]
    project = lambda P: cv2.projectPoints(np.array(P, dtype=float), rvec, t, K, None)[0].reshape(-1, 2)
    canvas = np.full((H, W, 3), 235, np.uint8)
    for fc in config["faces"]:
        n = np.array(fc["normal"], float)
        if (R @ (n * half) + t) @ (R @ n) >= 0:
            continue  # sisi membelakangi kamera
        board = face_images[fc.get("sticker", fc["face"])]
        r, u = np.array(fc["right"]), np.array(fc["up"])
        s = config["square_size_m"] * 1.5
        board_px = project([n * half - r * s + u * s, n * half + r * s + u * s,
                            n * half + r * s - u * s, n * half - r * s - u * s]).astype(np.float32)
        w = board.shape[0]
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, w], [0, w]]), board_px)
        face_px = project([n * half + (a * r + b * u) * half
                           for a, b in [(-1, 1), (1, 1), (1, -1), (-1, -1)]]).astype(np.int32)
        cv2.fillConvexPoly(canvas, face_px, (255, 255, 255))
        warped = cv2.warpPerspective(board, M, (W, H), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(board, 255), M, (W, H)) > 0
        canvas[mask] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[mask]
        cv2.polylines(canvas, [face_px], True, (90, 90, 90), 2)
        if labels:  # label sisi + panah arah marker "atas"
            c0, c1, text_pos = project([n * half, n * half + u * half * 0.9, n * half * 1.9])
            ids = fc["ids"]
            cv2.putText(canvas, f"{fc['face']}  (ID {ids[0]}-{ids[-1]})",
                        (int(text_pos[0]) - 90, int(text_pos[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2, cv2.LINE_AA)
            cv2.arrowedLine(canvas, tuple(c0.astype(int)), tuple(c1.astype(int)), (0, 160, 0), 4,
                            tipLength=0.25)
    return canvas


def load_face_images():
    """Papan tiap stiker, dikunci dengan label stiker standar (+X, -X, ...)."""
    standard = load_config(paths.BOARD_STANDARD)
    return {fc["face"]: cv2.imread(str(next(paths.FACES_DIR.glob(f"face{k + 1}_*.png"))), 0)
            for k, fc in enumerate(standard["faces"])}


def render_preview(config, out_path=None, title=PREVIEW_TITLE):
    """Render kubus dari pojok (FRAME_TEXT: atas/kanan/kiri), simpan ke out_path (bila ada),
    lalu deteksi ulang gambarnya untuk mengecek JSON dan PNG stiker konsisten.
    Kembalikan (gambar, ids terdeteksi, CubePose atau None)."""
    W, H = 1000, 800
    K = np.array([[1400, 0, W / 2], [0, 1400, H / 2 + 40], [0, 0, 1.]])
    R, t = corner_camera()
    image = render_cube(config, load_face_images(), R, t, K, (W, H))
    cv2.putText(image, title[0], (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(image, title[1], (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 0), 2, cv2.LINE_AA)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), image)

    ids, corners = detect_markers(make_detector(config["dictionary"]), image)
    pose = estimate_cube_pose(load_layout(config), ids, corners, K, np.zeros(5))
    return image, ids, pose
