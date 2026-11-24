"""Agreement between the maps of the two walks of each site.

usage: python map_agreement.py <dataset folder>
"""
import argparse
import numpy as np
import small_gicp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from forent import walk_dir

SIZES = (5, 10, 20)  # region side (m)
MIN_SCANS, MAX_DIST = 3, 8.0  # map points used: scans that hit the voxel, distance to the trajectory (m)
MIN_POINTS, MIN_INLIERS = 3000, 0.3  # regions used: points in each map, matched share
POINT = np.dtype([('xyz', '<f4', 3), ('reflectivity', '<f4'), ('scans', '<u2')])


def load(root, seq):
    d = walk_dir(root, seq)
    with open(d / 'map.pcd', 'rb') as f:
        while not f.readline().startswith(b'DATA'):
            pass
        points = np.frombuffer(f.read(), POINT)
    xyz = points['xyz'][points['scans'] >= MIN_SCANS].astype(float)
    path = np.loadtxt(d / 'trajectory.csv', delimiter=',', skiprows=1, usecols=(1, 2))
    return xyz[cKDTree(path).query(xyz[:, :2])[0] <= MAX_DIST]


def downsample(xyz, voxel):
    return small_gicp.voxelgrid_sampling(xyz, voxel).points()[:, :3]


def gicp(target, source, T, voxel, max_dist):
    return small_gicp.align(target, source, init_T_target_source=T, registration_type='GICP',
                            downsampling_resolution=voxel, max_correspondence_distance=max_dist, num_threads=8)


def apply(T, xyz):
    return xyz @ T[:3, :3].T + T[:3, 3]


def align(A, B):
    """Transform placing B on A: coarse GICP from 24 headings, the best one refined."""
    a, b = downsample(A, 0.5), downsample(B, 0.5)
    tries = []
    for yaw in range(0, 360, 15):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
        T[:3, 3] = A.mean(0) - T[:3, :3] @ B.mean(0)
        T = gicp(a, b, T, 0.5, 4.0).T_target_source
        tries.append(gicp(a, b, T, 0.5, 1.0))
    best = max(tries, key=lambda r: r.num_inliers)
    return gicp(A, B, best.T_target_source, 0.1, 0.3).T_target_source


def displacements(a, b, size):
    """Displacement (m) of each region's centre under its own GICP."""
    lo = np.minimum(a.min(0), b.min(0))[:2]
    ia, ib = [np.floor((x[:, :2] - lo) / size).astype(int) for x in (a, b)]
    out = []
    for cell in np.unique(ia, axis=0):
        A, B = a[(ia == cell).all(1)], b[(ib == cell).all(1)]
        if min(len(A), len(B)) < MIN_POINTS:
            continue
        r = gicp(A, B, np.eye(4), 0.1, 0.3)
        if r.num_inliers >= MIN_INLIERS * len(B):
            centre = B.mean(0)
            out.append(np.linalg.norm(apply(r.T_target_source, centre) - centre))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    a = ap.parse_args()

    results = {size: [] for size in SIZES}
    for site in range(1, 9):
        A, B = load(a.root, f'site_{site}_1'), load(a.root, f'site_{site}_2')
        B = apply(align(A, B), B)
        A, B = downsample(A, 0.05), downsample(B, 0.05)
        for size in SIZES:
            results[size] += displacements(A, B, size)
    for size, d in results.items():
        print(f'{size} x {size} m: {len(d)} regions, median {np.median(d) * 100:.1f} cm, '
              f'95th percentile {np.percentile(d, 95) * 100:.1f} cm')


if __name__ == '__main__':
    main()
