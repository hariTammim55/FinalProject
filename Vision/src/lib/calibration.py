"""Logika kalibrasi stiker yang dipasang acak (tanpa kamera/GUI, mudah diuji).

Stiker acuan dianggap benar. Untuk tiap frame yang memperlihatkan stiker yang sudah
diketahui + stiker baru, ke-24 posisi stiker baru (6 sisi x 4 rotasi) dicoba;
yang error-nya terkecil (< max_error) mendapat 1 suara. Setelah min_votes suara,
posisi stiker dianggap pasti.
"""
from collections import Counter

import numpy as np

from .geometry import axis_name, cube_rotations
from .layout import rotate_config
from .pose import estimate_cube_pose


class StickerCalibrator:
    def __init__(self, layout, reference="+X", min_votes=15, max_error=3.0):
        self.layout = layout
        self.reference = reference
        self.min_votes = min_votes
        self.max_error = max_error
        self.rotations = cube_rotations()
        self.stickers = sorted(set(layout.face_of.values()))
        self.solved = {reference: np.eye(3)}          # stiker -> G (layout asli -> terpasang)
        self.votes = {f: Counter() for f in self.stickers}

    @property
    def done(self):
        return len(self.solved) == len(self.stickers)

    def mounted_face(self, sticker):
        """Sisi tempat stiker terpasang (None bila belum pasti)."""
        if sticker not in self.solved:
            return None
        return axis_name(self.solved[sticker] @ self.layout.normals[sticker])

    def vote_count(self, sticker):
        return self.votes[sticker].most_common(1)[0][1] if self.votes[sticker] else 0

    def update(self, ids, corners, K, dist):
        """Proses satu frame. Return daftar stiker yang baru saja menjadi pasti."""
        layout, face_of = self.layout, self.layout.face_of
        visible = [(i, c) for i, c in zip(ids, corners) if i in layout]
        seen = Counter(face_of[i] for i, _ in visible)
        known = [f for f in seen if f in self.solved]
        unknown = [f for f in seen if f not in self.solved and seen[f] >= 2]
        if not (known and unknown):
            return []
        fixed = {i: layout[i] @ self.solved[face_of[i]].T for i, _ in visible if face_of[i] in known}
        used_faces = {self.mounted_face(f) for f in self.solved}
        newly_solved = []
        for sticker in unknown:
            results = []
            for g, G in enumerate(self.rotations):
                if axis_name(G @ layout.normals[sticker]) in used_faces:
                    continue
                trial = dict(fixed)
                trial.update({i: layout[i] @ G.T for i, _ in visible if face_of[i] == sticker})
                ids_t = [i for i, _ in visible if i in trial]
                corners_t = [c for i, c in visible if i in trial]
                pose = estimate_cube_pose(trial, ids_t, corners_t, K, dist)
                if pose:
                    results.append((pose.error, g))
            if not results:
                continue
            error, g = min(results)
            if error >= self.max_error:
                continue
            self.votes[sticker][g] += 1
            g_top, n = self.votes[sticker].most_common(1)[0]
            if n >= self.min_votes:
                self.solved[sticker] = self.rotations[g_top]
                used_faces.add(self.mounted_face(sticker))
                newly_solved.append(sticker)
                print(f"stiker {sticker} -> sisi {self.mounted_face(sticker)} "
                      f"(suara {n}/{sum(self.votes[sticker].values())})")
        return newly_solved

    def result_config(self, config):
        """config JSON baru sesuai posisi stiker yang sudah pasti."""
        return rotate_config(config, self.solved,
                             "layout hasil kalibrasi [k] di pixi run app (stiker dipasang acak)")
