"""How far apart two sets of cameras of the same images are.

    python compare_cameras.py <a/sparse/0/images.bin> <b/sparse/0/images.bin>

The two models have their own scale, origin and orientation, so the camera
centres of the first are first aligned to the second's (a similarity, least
squares); what is left is the difference: centres as a share of the orbit's
radius, viewing directions in degrees.
"""

import struct
import sys

import numpy as np


def read(path):
    """{image name: (world-to-camera rotation, camera centre)} of an images.bin."""
    data = open(path, "rb").read()
    (count,) = struct.unpack_from("<Q", data, 0)
    o, out = 8, {}
    for _ in range(count):
        q = np.array(struct.unpack_from("<4d", data, o + 4))
        t = np.array(struct.unpack_from("<3d", data, o + 36))
        end = data.index(b"\0", o + 64)
        name = data[o + 64 : end].decode()
        (points,) = struct.unpack_from("<Q", data, end + 1)
        o = end + 9 + 24 * points
        w, x, y, z = q / np.linalg.norm(q)
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        out[name] = (r, -r.T @ t)
    return out


def compare(a, b):
    stem = lambda n: n.rsplit(".", 1)[0]
    a, b = {stem(n): v for n, v in a.items()}, {stem(n): v for n, v in b.items()}
    names = sorted(set(a) & set(b))
    A, B = np.array([a[n][1] for n in names]), np.array([b[n][1] for n in names])
    ac, bc = A - A.mean(0), B - B.mean(0)
    u, s, vt = np.linalg.svd(bc.T @ ac / len(A))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    rot = u @ d @ vt
    scale = np.trace(np.diag(s) @ d) / (ac**2).sum(1).mean()
    moved = (scale * (rot @ ac.T)).T
    centres = np.linalg.norm(moved - bc, axis=1) / np.linalg.norm(bc, axis=1).mean() * 100
    angles = np.array([np.degrees(np.arccos(np.clip((np.trace(a[n][0] @ rot.T @ b[n][0].T) - 1) / 2, -1, 1))) for n in names])
    return names, centres, angles


if __name__ == "__main__":
    names, centres, angles = compare(read(sys.argv[1]), read(sys.argv[2]))
    print(f"{len(names)} shared cameras; centres differ by {centres.mean():.2f}% of the orbit radius (max {centres.max():.2f}%, at {names[centres.argmax()]}); rotations by {angles.mean():.2f} deg (median {np.median(angles):.2f}, max {angles.max():.2f} at {names[angles.argmax()]})")
