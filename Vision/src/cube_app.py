#!/usr/bin/env python3
"""Aplikasi kubus ChArUco: tampilan kamera (pose 6D), kalibrasi stiker, dan preview
dalam satu jendela. Cukup dijalankan sekali, pindah mode dengan tombol.

Jalankan:
    pixi run app
    pixi run app --webcam 0
    pixi run app --faces +Z,-Y,-X        # pose hanya dari marker di sisi ini
    pixi run app --board cube/layout/charuco_cube_board.json

Mode:
    KAMERA     pose kubus (posisi + quaternion) dari semua marker yang terlihat
    KALIBRASI  cari posisi stiker yang dipasang acak (voting), hasil ->
               cube/layout/charuco_cube_board_mounted.json, lalu otomatis ke PREVIEW
    PREVIEW    render kubus dari layout yang sedang dipakai (atas=+Z, kanan=-Y, kiri=-X)

Tombol:
    k      mulai kalibrasi stiker (k lagi = batal, s = simpan sekarang)
    p      preview layout sekarang (p lagi = kembali ke kamera)
    a      (KAMERA) jadikan pose sekarang acuan GLOBAL: sumbu atas=+Z, kanan=-Y, kiri=-X,
           pusat kubus saat itu = titik nol (X=Y=Z=0, quat=[1 0 0 0]).
           Kamera jangan dipindah setelah ini (kalau dipindah, tekan a lagi).
    d      (KAMERA) diagnosa error reproyeksi besar + ringkasan depth (dicetak di terminal)
    f      (KAMERA) FUSION on/off: pose dari optimasi gabungan sudut ArUco + depth
           (src/lib/fusion.py). Off = pose dari RGB (PnP) saja.
    q/ESC  keluar

Pembanding depth (RealSense, mode KAMERA): tombol d mencetak perbandingan jarak permukaan
tiap marker menurut PnP dengan sensor depth (src/lib/depth.py). dZ ~ 0 -> PnP sudah benar;
skala != 1 konsisten di berbagai jarak -> ukuran stiker sebenarnya = 13 mm x skala.

Board awal dipilih otomatis: _reference.json > _mounted.json > charuco_cube_board.json
Urutan pertama kali: k (kalibrasi) -> cek preview -> p -> pegang kubus di posisi acuan -> a
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # Vision/ -> import src.lib

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.lib import paths  # noqa: E402
from src.lib.calibration import StickerCalibrator  # noqa: E402
from src.lib.depth import DepthAverage, compare_depth  # noqa: E402
from src.lib.camera import Camera, add_camera_args  # noqa: E402
from src.lib.detection import detect_markers, make_detector  # noqa: E402
from src.lib.diagnostics import diagnose  # noqa: E402
from src.lib.fusion import fuse_pose  # noqa: E402
from src.lib.layout import load_config, load_layout, save_config, set_reference  # noqa: E402
from src.lib.overlay import GREEN, ORANGE, RED, YELLOW, draw_markers, put_label, read_key  # noqa: E402
from src.lib.pose import (WorldFrame, errors_per_face, estimate_cube_pose,  # noqa: E402
                      estimate_marker_pose, quaternion_to_rpy)
from src.lib.render import render_preview  # noqa: E402

WINDOW = "Kubus ChArUco"
CAMERA, CALIBRATE, PREVIEW = "KAMERA", "KALIBRASI", "PREVIEW"
HELP = {
    CAMERA: "[k] kalibrasi  [p] preview  [a] set acuan  [d] diagnosa  [f] fusion  [q] keluar",
    CALIBRATE: "[k] batal  [s] simpan sekarang  [q] keluar",
    PREVIEW: "[p] kembali ke kamera  [k] kalibrasi  [q] keluar",
}


def draw_pose_info(view, pose, face_errors, world):
    """world=None -> pose relatif kamera; world=WorldFrame -> pose global (titik nol tombol a)."""
    cx, cy, cz = pose.tvec.flatten() * 1000
    if world is None:
        (x, y, z), q, name = (cx, cy, cz), pose.quaternion(), "KAMERA"
    else:
        position, q, name = *world.transform(pose), "GLOBAL"
        x, y, z = position * 1000
    if hasattr(pose, "depth_rms"):
        name += " (fusion)"
    w, qx, qy, qz = q
    put_label(view, f"{name}  X={x:+.1f} Y={y:+.1f} Z={z:+.1f} mm", (10, 25))
    put_label(view, f"quat(w,x,y,z)=[{w:+.3f} {qx:+.3f} {qy:+.3f} {qz:+.3f}]", (10, 47))
    roll, pitch, yaw = quaternion_to_rpy(q)
    put_label(view, f"RPY  roll={roll:+.1f} pitch={pitch:+.1f} yaw={yaw:+.1f} deg", (10, 69))
    put_label(view, f"marker={pose.n_markers} err={pose.error:.2f}px", (10, 91))
    put_label(view, "  ".join(f"{f}:{e:.1f}" for f, e in sorted(face_errors.items())), (10, 113),
              GREEN if max(face_errors.values()) < 2 else RED)
    if world is None:
        put_label(view, "belum ada titik nol global: tekan 'a'", (10, 135), ORANGE)
    else:
        put_label(view, f"dari kamera: X={cx:+.1f} Y={cy:+.1f} Z={cz:.1f} mm", (10, 135), YELLOW)


def fit_to(image, size):
    """Skala image agar muat di size=(w, h) tanpa distorsi, sisanya abu-abu."""
    W, H = size
    scale = min(W / image.shape[1], H / image.shape[0])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), 235, np.uint8)
    y0, x0 = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return canvas


class CubeApp:
    def __init__(self, args, cam):
        self.args, self.cam = args, cam
        self.marker_size = args.marker_mm / 1000 if args.marker_mm else None
        self.faces = [f.strip() for f in args.faces.split(",") if f.strip()]
        self.mode = CAMERA
        self.calib = None
        self.preview_image = None
        self.last = ([], [], None)   # ids, corners, pose frame terakhir (mode KAMERA)
        self.depth_avg = DepthAverage(30)
        self.fusion = args.fusion
        self.use_board(args.board)

    # ---------- layout ----------
    def use_board(self, path, config=None):
        self.board_path = Path(path)
        self.config = config or load_config(self.board_path)
        self.layout = load_layout(self.config, self.marker_size or self.config["marker_size_m"],
                                  self.faces)
        self.detector = make_detector(self.config["dictionary"])
        if hasattr(self, "depth_avg"):
            self.depth_avg.clear()
        origin = self.config.get("world_origin")
        self.world = WorldFrame.from_dict(origin) if origin else None
        print(f"Board: {self.board_path}  ({len(self.layout.points)} marker, "
              f"sisi: {self.faces or 'semua'})")

    # ---------- mode ----------
    def start_calibration(self):
        # stiker selalu dicari relatif ke layout standar (label stiker = nama sisi standar)
        standard = load_config(paths.BOARD_STANDARD)
        self.calib = StickerCalibrator(load_layout(standard), reference=self.args.reference,
                                       min_votes=self.args.votes)
        self.calib_base = standard
        self.mode = CALIBRATE
        print("\n== KALIBRASI: putar kubus pelan-pelan, tampilkan sisi baru bersama sisi "
              "yang sudah diketahui")

    def finish_calibration(self):
        result = self.calib.result_config(self.calib_base)
        save_config(result, paths.BOARD_MOUNTED)
        print(f"Tersimpan: {paths.BOARD_MOUNTED}  ({len(self.calib.solved)} stiker)")
        for sticker in sorted(self.calib.solved):
            print(f"  stiker {sticker} -> sisi {self.calib.mounted_face(sticker)}")
        print("Acuan + titik nol global lama tidak berlaku lagi: "
              "pegang kubus di posisi acuan lalu tekan 'a'.")
        self.calib = None
        self.use_board(paths.BOARD_MOUNTED, result)
        self.show_preview(save_to=paths.CALIBRATION_PREVIEW,
                          title=("Hasil kalibrasi: " + paths.BOARD_MOUNTED.name,
                                 "Label = sisi di frame layout; panah hijau = arah marker 'atas'"))

    def set_global_origin(self, pose, ids, corners):
        """Tombol a: putar sumbu layout (layout.FRAME_TEXT) lalu jadikan
        pose kubus sekarang titik nol global; keduanya disimpan di _reference.json."""
        base = {k: v for k, v in self.config.items() if k != "world_origin"}  # buang titik nol lama
        new_config = set_reference(base, pose.rvec, paths.BOARD_REFERENCE)
        if not new_config:
            return
        layout = load_layout(new_config, self.marker_size or new_config["marker_size_m"], self.faces)
        new_pose = estimate_cube_pose(layout, ids, corners, self.cam.K, self.cam.dist)
        if new_pose is None:
            print("Titik nol global gagal: pose tidak terhitung ulang.")
            return
        if self.fusion:   # titik nol konsisten dengan pose yang ditampilkan
            new_pose = fuse_pose(layout, ids, corners, new_pose, getattr(self.cam, "depth", None),
                                 self.cam.K, self.cam.dist) or new_pose
        new_config["world_origin"] = WorldFrame.from_pose(new_pose).to_dict()
        save_config(new_config, paths.BOARD_REFERENCE)
        x, y, z = new_pose.tvec.flatten() * 1000
        print(f"Titik nol global = pusat kubus di kamera X={x:+.1f} Y={y:+.1f} Z={z:.1f} mm")
        self.use_board(paths.BOARD_REFERENCE, new_config)

    def show_preview(self, save_to=None, title=None):
        kwargs = {"title": title} if title else {}
        image, ids, pose = render_preview(self.config, save_to, **kwargs)
        print(f"Preview {self.board_path.name}: ID terdeteksi {sorted(ids)}, "
              + (f"err={pose.error:.2f}px" if pose else "pose gagal")
              + (f"  -> {save_to}" if save_to else ""))
        self.preview_image = image
        self.mode = PREVIEW

    # ---------- per frame ----------
    def draw_camera(self, view, ids, corners):
        keep = [k for k, i in enumerate(ids) if i in self.layout]   # buang marker di luar layout
        ids, corners = [ids[k] for k in keep], [corners[k] for k in keep]
        self.last = (ids, corners, None)
        if not ids:
            put_label(view, "tidak ada marker", (10, 25), RED)
            return
        K, dist, size = self.cam.K, self.cam.dist, self.marker_size or self.config["marker_size_m"]
        draw_markers(view, ids, corners)
        for c in corners:
            marker_pose = estimate_marker_pose(c, size, K, dist)
            if marker_pose:
                cv2.drawFrameAxes(view, K, dist, *marker_pose, size * 0.5, 1)
        rgb_pose = estimate_cube_pose(self.layout, ids, corners, K, dist)
        pose = rgb_pose
        if rgb_pose:
            fused = self.fuse(ids, corners, rgb_pose)
            pose = fused or rgb_pose
            cv2.drawFrameAxes(view, K, dist, pose.rvec, pose.tvec, 0.04, 2)
            draw_pose_info(view, pose, errors_per_face(self.layout, ids, corners, pose, K, dist),
                           self.world)
            self.update_depth_stats(ids, corners, rgb_pose)   # pembanding: depth vs RGB murni
            self.draw_fusion_info(view, rgb_pose, fused)
        put_label(view, f"ID terbaca: {sorted(ids)}", (10, view.shape[0] - 34), YELLOW)
        self.last = (ids, corners, pose)

    def fuse(self, ids, corners, rgb_pose):
        """Pose fusion RGB + depth bila mode FUSION aktif dan depth valid, selain itu None."""
        if not self.fusion:
            return None
        return fuse_pose(self.layout, ids, corners, rgb_pose, getattr(self.cam, "depth", None),
                         self.cam.K, self.cam.dist)

    def draw_fusion_info(self, view, rgb_pose, fused):
        """Baris FUSION: status + seberapa jauh pose gabungan bergeser dari pose RGB."""
        if not self.fusion:
            put_label(view, "FUSION: off (pose dari RGB saja)  [f] untuk on", (10, 157), YELLOW)
            return
        if fused is None:
            put_label(view, "FUSION: on, depth tidak valid -> pakai RGB", (10, 157), ORANGE)
            return
        dx, dy, dz = (fused.tvec - rgb_pose.tvec).flatten() * 1000
        R_diff = cv2.Rodrigues(rgb_pose.rvec)[0].T @ cv2.Rodrigues(fused.rvec)[0]
        angle = np.degrees(np.linalg.norm(cv2.Rodrigues(R_diff)[0]))
        put_label(view, f"FUSION: on  geser dari RGB dX={dx:+.1f} dY={dy:+.1f} dZ={dz:+.1f} mm"
                  f" rot={angle:.2f} deg", (10, 157))

    def update_depth_stats(self, ids, corners, pose):
        """Kumpulkan selisih depth sensor - PnP (tidak ditampilkan; dicetak lewat tombol d)."""
        if getattr(self.cam, "depth", None) is None:
            return
        self.depth_avg.add(compare_depth(self.layout, ids, corners, pose, self.cam.depth,
                                         self.cam.K, self.cam.dist))

    def print_depth_summary(self):
        avg = self.depth_avg.mean()
        if avg is None:
            print("Depth: belum ada data.")
            return
        dz, ratio, n = avg
        size = (self.marker_size or self.config["marker_size_m"]) * 1000
        print(f"Depth ({n} frame): dZ rata2 = {dz * 1000:+.1f} mm, skala = {ratio:.4f} "
              f"-> bila skala ini konsisten di berbagai jarak, marker sebenarnya "
              f"~{size * ratio:.2f} mm (JSON {size:.2f} mm)")

    def draw_calibration(self, view, ids, corners):
        self.calib.update(ids, corners, self.cam.K, self.cam.dist)
        draw_markers(view, ids, corners)
        for k, sticker in enumerate(self.calib.stickers):
            pos = (10, 25 + 22 * k)
            if sticker in self.calib.solved:
                put_label(view, f"stiker {sticker}: di sisi {self.calib.mounted_face(sticker)}"
                          + ("  (acuan)" if sticker == self.args.reference else ""), pos)
            else:
                put_label(view, f"stiker {sticker}: belum ({self.calib.vote_count(sticker)}"
                          f"/{self.calib.min_votes})", pos, ORANGE)
        put_label(view, "putar kubus: tampilkan sisi baru bersama sisi yang sudah diketahui",
                  (10, view.shape[0] - 34), YELLOW)

    def step(self, image):
        """Proses satu frame kamera + satu tombol. Return False untuk keluar."""
        ids, corners = detect_markers(self.detector, image)
        if self.mode == PREVIEW:
            view = fit_to(self.preview_image, (image.shape[1], image.shape[0]))
        else:
            view = image.copy()
            if self.mode == CALIBRATE:
                self.draw_calibration(view, ids, corners)
            else:
                self.draw_camera(view, ids, corners)
        put_label(view, f"{self.mode} | {self.board_path.name}", (view.shape[1] - 360, 25), YELLOW)
        put_label(view, HELP[self.mode], (10, view.shape[0] - 12), YELLOW)
        cv2.imshow(WINDOW, view)

        if self.mode == CALIBRATE and self.calib.done:
            self.finish_calibration()
            return True
        key = read_key()
        if key == "q":
            return False
        if self.mode == CALIBRATE:
            if key == "s":
                self.finish_calibration()
            elif key == "k":
                print("Kalibrasi dibatalkan.")
                self.calib, self.mode = None, CAMERA
        elif key == "k":
            self.start_calibration()
        elif key == "f":
            self.fusion = not self.fusion
            print("FUSION", "on (RGB + depth)" if self.fusion else "off (RGB saja)")
        elif key == "p":
            if self.mode == PREVIEW:
                self.mode = CAMERA
            else:
                self.show_preview()
        elif self.mode == CAMERA:
            ids, corners, pose = self.last
            if key == "a" and pose:
                self.set_global_origin(pose, ids, corners)
            elif key == "d" and ids:
                diagnose(self.layout, ids, corners, self.cam.K, self.cam.dist)
                self.print_depth_summary()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--board", type=Path, default=paths.default_board(),
                        help="file layout kubus awal (JSON)")
    parser.add_argument("--marker-mm", type=float, default=None,
                        help="ukuran sisi hitam marker (mm); kosong = dari JSON")
    parser.add_argument("--faces", default="",
                        help="hanya pakai marker di sisi ini untuk pose, mis. +Z,-Y (kosong = semua)")
    parser.add_argument("--reference", default="+X",
                        help="kalibrasi: label stiker acuan (sisinya dianggap benar)")
    parser.add_argument("--votes", type=int, default=15,
                        help="kalibrasi: frame konsisten sebelum stiker dianggap pasti")
    parser.add_argument("--fusion", action="store_true",
                        help="mulai dengan FUSION on (pose RGB + depth); tombol f = on/off")
    add_camera_args(parser)
    args = parser.parse_args()
    print(__doc__[__doc__.index("Tombol:"):])

    with Camera(args.width, args.height, args.webcam, depth=not args.no_depth) as cam:
        app = CubeApp(args, cam)
        try:
            while (image := cam.read()) is not None and app.step(image):
                pass
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
