"""Sumber gambar: Intel RealSense (default) atau webcam biasa."""
import cv2
import numpy as np


class Camera:
    """Ambil gambar BGR + matriks kamera K + koefisien distorsi.

    webcam=None -> RealSense (intrinsik dari pabrik). depth=True -> stream depth ikut
        dinyalakan dan di-align ke gambar warna; tiap read() mengisi self.depth
        (array float32 meter, ukuran sama dengan gambar warna, 0 = tidak ada data).
    webcam=<indeks> -> webcam biasa (intrinsik perkiraan kasar, FOV ~65 derajat), tanpa depth.
    """

    def __init__(self, width=1280, height=720, webcam=None, depth=True):
        self._pipeline = None
        self._align = None
        self.depth = None
        if webcam is None:
            import pyrealsense2 as rs
            self._pipeline = rs.pipeline()
            profile = None
            # depth resolusi sama dulu; bila tidak didukung, 848x480 (di-align ke warna)
            for depth_size in ([(width, height), (848, 480)] if depth else [None]):
                config = rs.config()
                config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
                if depth_size:
                    config.enable_stream(rs.stream.depth, *depth_size, rs.format.z16, 30)
                try:
                    profile = self._pipeline.start(config)
                    break
                except RuntimeError as e:
                    print(f"RealSense: depth {depth_size} gagal ({e})")
            if profile is None:   # depth tidak bisa sama sekali -> warna saja
                config = rs.config()
                config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
                profile = self._pipeline.start(config)
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
            self.dist = np.array(intr.coeffs, dtype=float)
            if any(s.stream_type() == rs.stream.depth for s in profile.get_streams()):
                self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
                self._align = rs.align(rs.stream.color)
        else:
            self._capture = cv2.VideoCapture(webcam)
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            focal = width / (2 * np.tan(np.radians(65) / 2))
            self.K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
            self.dist = np.zeros(5)

    @property
    def has_depth(self):
        return self._align is not None

    def read(self):
        """Satu frame BGR, atau None bila gagal. Depth (bila ada) -> self.depth."""
        if self._pipeline:
            frames = self._pipeline.wait_for_frames()
            if self._align is not None:
                frames = self._align.process(frames)
                depth_frame = frames.get_depth_frame()
                self.depth = (np.asanyarray(depth_frame.get_data()).astype(np.float32)
                              * self._depth_scale) if depth_frame else None
            return np.asanyarray(frames.get_color_frame().get_data()).copy()
        ok, image = self._capture.read()
        return image if ok else None

    def close(self):
        if self._pipeline:
            self._pipeline.stop()
        else:
            self._capture.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def add_camera_args(parser):
    """Argumen CLI kamera yang sama untuk semua skrip."""
    parser.add_argument("--webcam", type=int, default=None, help="indeks webcam (kosong = RealSense)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-depth", action="store_true",
                        help="RealSense tanpa stream depth (pembanding depth mati)")
