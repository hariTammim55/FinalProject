"""Detektor marker ArUco."""
import cv2


def make_detector(dictionary_name="DICT_4X4_50"):
    """ArucoDetector dengan parameter yang tahan bayangan dan marker kecil."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # sudut lebih presisi
    params.adaptiveThreshWinSizeMin = 3                             # lebih tahan bayangan
    params.adaptiveThreshWinSizeMax = 33
    params.adaptiveThreshWinSizeStep = 6
    params.minMarkerPerimeterRate = 0.02                            # marker kecil tetap terbaca
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_markers(detector, image_bgr):
    """Deteksi marker -> (ids: list[int], corners: list[array 1x4x2]). Kosong bila tidak ada."""
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return [], []
    return ids.flatten().tolist(), list(corners)
