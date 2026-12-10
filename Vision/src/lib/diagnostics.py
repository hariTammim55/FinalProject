"""Cari penyebab error reproyeksi besar."""
import itertools

import numpy as np

from .geometry import axis_name, cube_rotations
from .pose import estimate_cube_pose


def diagnose(layout, ids, corners, K, dist):
    """Dicetak ke terminal:
    (1) error tiap stiker bila dihitung SENDIRI (besar -> kalibrasi/cetak/stiker melengkung)
    (2) posisi stiker paling cocok: tiap stiker dicoba di 6 sisi x 4 rotasi relatif
        terhadap stiker acuan (sisi dengan marker terbanyak)."""
    face_of, normals, up_dirs = layout.face_of, layout.normals, layout.up_dirs

    def fit_error(lay, ids_=ids, corners_=corners):
        pose = estimate_cube_pose(lay, ids_, corners_, K, dist)
        return pose.error if pose else np.inf

    visible = [(i, c) for i, c in zip(ids, corners) if i in layout]
    stickers = sorted({face_of[i] for i, _ in visible})
    print(f"\n=== DIAGNOSA  stiker terlihat: {stickers}  err awal = {fit_error(layout):.2f}px")

    print("(1) error per stiker jika dihitung sendiri (harus < 1-2 px):")
    for face in stickers:
        ids_f = [i for i, _ in visible if face_of[i] == face]
        corners_f = [c for i, c in visible if face_of[i] == face]
        e = fit_error(layout, ids_f, corners_f) if len(ids_f) >= 2 else float("nan")
        print(f"    {face}: {e:.2f}px  ({len(ids_f)} marker)"
              + ("  <-- besar: cek kalibrasi kamera / ukuran cetak / stiker rata?" if e > 3 else ""))
    if len(stickers) < 2:
        print("Hanya 1 stiker terlihat -> putar kubus agar 2-3 sisi terlihat sekaligus.")
        return

    counts = {f: sum(face_of[i] == f for i, _ in visible) for f in stickers}
    anchor = max(stickers, key=counts.get)
    others = [f for f in stickers if f != anchor]
    rotations = cube_rotations()
    best = (np.inf, None)
    for combo in itertools.product(range(24), repeat=len(others)):
        choice = dict(zip(others, combo))
        new_faces = [axis_name(rotations[g] @ normals[f]) for f, g in choice.items()] + [anchor]
        if len(set(new_faces)) < len(new_faces):  # dua stiker tidak boleh di sisi yang sama
            continue
        trial = {i: (p @ rotations[choice[face_of[i]]].T if face_of[i] in choice else p)
                 for i, p in layout.points.items() if face_of[i] in stickers}
        e = fit_error(trial)
        if e < best[0]:
            best = (e, choice)
    e, choice = best
    print(f"(2) posisi stiker paling cocok (acuan = stiker {anchor}), err = {e:.2f}px:")
    for face in stickers:
        G = rotations[choice[face]] if face in choice else np.eye(3)
        on_face, up = axis_name(G @ normals[face]), axis_name(G @ up_dirs[face])
        ok = on_face == face and up == axis_name(up_dirs[face])
        print(f"    stiker {face}: terpasang di sisi {on_face}, marker atas menghadap {up}"
              + ("  OK" if ok else
                 f"  <-- SALAH (seharusnya sisi {face}, atas -> {axis_name(up_dirs[face])})"))
    if e > 3:
        print("    Error masih besar -> masalah bukan posisi stiker: cek kalibrasi kamera,"
              " ukuran marker (--marker-mm), stiker rata & di tengah sisi.")
