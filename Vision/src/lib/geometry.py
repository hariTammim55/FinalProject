"""Geometri kubus: rotasi simetri dan nama sumbu."""
import itertools

import numpy as np


def cube_rotations():
    """24 rotasi simetri kubus (matriks permutasi bertanda, det = +1)."""
    rotations = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            G = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs)):
                G[row, col] = sign
            if np.linalg.det(G) > 0:
                rotations.append(G)
    return rotations


def axis_name(v):
    """Vektor -> nama sumbu terdekat, mis. [0, -0.9, 0.1] -> '-Y'."""
    axis = int(np.argmax(abs(v)))
    return ("+" if v[axis] > 0 else "-") + "XYZ"[axis]


def face_normal(point):
    """Normal sisi dari titik di permukaan kubus (sumbu dengan |nilai| terbesar)."""
    point = np.asarray(point, dtype=float)
    axis = int(np.argmax(abs(point)))
    return np.eye(3)[axis] * np.sign(point[axis])
