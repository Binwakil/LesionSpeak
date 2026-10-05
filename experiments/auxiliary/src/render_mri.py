"""Fixed MRI-only rendering. This module has no segmentation input or access path.

v3: same geometry/orientation code as v2; only plane fractions and tile size change.
Layout 2x2 at 168 px chosen by the prespecified training-mask rule in
design_coverage.py (audits/design_coverage.json).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np
from PIL import Image

POLICY = {
    "id": "lesionspeak_mri_only_montage_v3_2x2_168",
    "oblique_resampling": "axis_aligned_RAS_at_canonical_voxel_sizes_linear_zero_fill",
    "orientation": "canonical_RAS",
    "extent": "planes_with_any_nonzero_MRI_voxel",
    "fractions": [0.2, 0.4, 0.6, 0.8],
    "rounding": "floor_of_fraction_times_extent_span",
    "order": "superior_to_inferior",
    "display": "RAS_slice.T[::-1,::-1]",
    "normalization": "1st_99th_percentile_nonzero_slice_voxels",
    "padding": "centered_square_zero",
    "tile_pixels": 168,
    "grid": [2, 2],
    "resize": "bilinear",
    "output": "336x336_RGB_PNG_no_annotations",
}
TILE = POLICY["tile_pixels"]
GRID = POLICY["grid"][0]
POLICY_HASH = hashlib.sha256(json.dumps(POLICY, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def canonical_volume(path):
    source = nib.load(str(path))
    if len(source.shape) != 3:
        raise ValueError('Only genuine 3D MRI volumes are supported')
    if not np.isfinite(source.affine).all() or abs(np.linalg.det(source.affine[:3,:3])) < 1e-10:
        raise ValueError('Invalid affine')
    can = nib.as_closest_canonical(source)
    if not np.isfinite(np.asanyarray(can.dataobj)).all():
        raise ValueError('Nonfinite MRI intensities')
    affine = can.affine[:3,:3]
    if not np.allclose(affine, np.diag(np.diag(affine)), atol=1e-4, rtol=0):
        can = resample_to_output(can, voxel_sizes=nib.affines.voxel_sizes(can.affine),
                                 order=1, mode='constant', cval=0)
    if nib.aff2axcodes(can.affine) != ('R','A','S'):
        raise ValueError('Canonicalization failed')
    vol = np.asanyarray(can.dataobj)
    if not np.isfinite(vol).all():
        raise ValueError('Nonfinite MRI intensities')
    return source, can, vol


def select_planes(vol):
    occupied = np.flatnonzero(np.any(vol != 0, axis=(0,1)))
    if not len(occupied):
        raise ValueError('Empty MRI volume')
    lo, hi = int(occupied[0]), int(occupied[-1])
    planes = sorted([lo + int(np.floor(f*(hi-lo))) for f in POLICY['fractions']], reverse=True)
    if len(set(planes)) != len(POLICY['fractions']):
        raise ValueError('Extent too short for distinct planes')
    return planes, (lo, hi)


def radiological(plane):
    return plane.T[::-1, ::-1]


def pad_square(plane):
    h, w = plane.shape
    n = max(h,w)
    result = np.zeros((n,n), dtype=plane.dtype)
    result[(n-h)//2:(n-h)//2+h, (n-w)//2:(n-w)//2+w] = plane
    return result


def normalize(plane):
    nonzero = plane[plane != 0]
    if not len(nonzero):
        return np.zeros(plane.shape, dtype=np.uint8)
    lo,hi = np.percentile(nonzero,[1,99])
    if hi <= lo:
        lo,hi = float(plane.min()),float(plane.max())
    if hi <= lo:
        return np.zeros(plane.shape,dtype=np.uint8)
    result = ((np.clip(plane.astype(np.float32),lo,hi)-lo)/(hi-lo)*255).astype(np.uint8)
    result[plane == 0] = 0
    return result


def render_mri(path):
    source, can, vol = canonical_volume(path)
    planes,extent = select_planes(vol)
    tiles = [np.asarray(Image.fromarray(pad_square(normalize(radiological(vol[:,:,z])))).resize(
        (TILE,TILE), Image.Resampling.BILINEAR)) for z in planes]
    montage = np.vstack([np.hstack(tiles[i:i+GRID]) for i in range(0,GRID*GRID,GRID)])
    metadata = {'policy_hash': POLICY_HASH, 'source_sha256': sha256_file(path),
                'source_orientation': ''.join(nib.aff2axcodes(source.affine)),
                'source_shape': list(source.shape), 'source_affine': source.affine.tolist(),
                'canonical_shape': list(can.shape), 'canonical_affine': can.affine.tolist(),
                'selected_planes': planes, 'extent': list(extent)}
    return Image.fromarray(montage).convert('RGB'), metadata
