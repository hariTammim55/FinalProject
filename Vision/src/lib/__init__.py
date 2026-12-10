"""lib: pose 6D kubus ChArUco dari kamera RealSense / webcam.

Modul:
    paths        lokasi folder data + pilihan file board otomatis
    camera       ambil gambar + intrinsik kamera
    detection    detektor marker ArUco
    geometry     rotasi simetri kubus, nama sumbu
    layout       baca/tulis JSON layout kubus, putar layout, set acuan
    pose         PnP per marker / per kubus, error reproyeksi
    diagnostics  cari penyebab error reproyeksi besar
    calibration  logika voting posisi stiker yang dipasang acak
    board        desain papan ChArUco 3x3 untuk 6 sisi
    printing     PDF A4 siap cetak + jaring-jaring kubus
    render       render sintetis tampilan kamera
    overlay      teks overlay + tombol di jendela OpenCV
"""
