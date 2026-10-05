"""Training-only contour/hint construction, separate from MRI-only selection.

Labels are spatially restricted to the already selected planes. Class descriptors
remain privileged segmentation information; their presence does not prove visible
contrast-specific evidence in the supplied MRI sequence.
"""
from __future__ import annotations

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from PIL import Image, ImageFilter

from render_mri import GRID, TILE, pad_square, radiological

LABELS = {
    'GLI': {1:'necrotic tumour core',2:'peritumoral edematous or infiltrated tissue',3:'enhancing tumour'},
    'MEN': {1:'non-enhancing tumour core',2:'surrounding non-enhancing FLAIR hyperintensity',3:'enhancing tumour'},
    'MET': {1:'non-enhancing tumour core',2:'surrounding non-enhancing FLAIR hyperintensity',3:'enhancing tumour'},
    'WMH': {1:'white matter hyperintensity'},
}
SEQUENCES = {'t1n':'T1-weighted native', 't1c':'T1-weighted post-contrast',
             't2w':'T2-weighted', 't2f':'T2 FLAIR'}
NEUTRAL_PROMPT = ('<image>\nYou are given a 2x2 montage of four axial brain MRI slices '
                  'ordered from superior to inferior. Generate a concise radiology-style '
                  'finding describing visible abnormalities.')
# v3 primary: sequence identity (routinely available acquisition metadata) is part
# of the base instruction for every condition; only segmentation-derived cues vary.
SEQUENCE_PROMPT = ('<image>\nYou are given a 2x2 montage of four axial {sequence} brain MRI '
                   'slices ordered from superior to inferior. Generate a concise radiology-style '
                   'finding describing visible abnormalities.')
KINDS = ['FT', 'FT-neutral', 'Lat', 'Class', 'LA', 'Contour-NoHint', 'Contour-Lat', 'Contour-LA']
HINTS = {'FT': None, 'FT-neutral': None, 'Contour-NoHint': None,
         'Lat': 'lat', 'Contour-Lat': 'lat', 'Class': 'class', 'LA': 'lat+class', 'Contour-LA': 'lat+class'}


def prompt(sequence, kind='FT', attributes=None):
    if sequence not in SEQUENCES:
        raise ValueError('Unknown sequence')
    if kind not in HINTS:
        raise ValueError('Unknown condition')
    if kind == 'FT-neutral':
        return NEUTRAL_PROMPT
    base = SEQUENCE_PROMPT.format(sequence=SEQUENCES[sequence])
    hint = HINTS[kind]
    if hint is None:
        return base
    parts = []
    if 'lat' in hint:
        parts.append('laterality: ' + attributes['laterality'])
    if 'class' in hint:
        parts.append('classes: ' + ', '.join(attributes['classes']))
    return base + '\n[LESION: ' + '; '.join(parts) + ']'


def derive_guidance(mask_path, cohort, image_metadata, plain_image):
    if cohort not in LABELS:
        raise ValueError('Unknown cohort')
    source = nib.load(str(mask_path))
    if list(source.shape)!=image_metadata['source_shape'] or not np.allclose(
            source.affine, image_metadata['source_affine'], atol=1e-4, rtol=0):
        raise ValueError('Source image/segmentation grid mismatch')
    expected = {0,1,2} if cohort=='WMH' else {0,1,2,3}
    if not set(np.unique(np.asanyarray(source.dataobj))) <= expected:
        raise ValueError('Unexpected source label encoding')
    can = nib.as_closest_canonical(source)
    if list(can.shape)!=image_metadata['canonical_shape'] or not np.allclose(
            can.affine, image_metadata['canonical_affine'], atol=1e-4, rtol=0):
        can = resample_from_to(can, (tuple(image_metadata['canonical_shape']),
                               np.asarray(image_metadata['canonical_affine'])),
                               order=0, mode='constant', cval=0)
    data = np.asanyarray(can.dataobj)
    expected = {0,1,2} if cohort=='WMH' else {0,1,2,3}
    if not set(np.unique(data)) <= expected:
        raise ValueError('Unexpected label encoding')
    # WMH label 2 means other pathology, not WMH or tumour edema.
    target = np.isin(data, list(LABELS[cohort]))
    planes = image_metadata['selected_planes']
    sampled = target[:,:,planes]
    mid = sampled.shape[0]//2
    left,right = int(sampled[:mid].sum()),int(sampled[mid:].sum())
    if not left+right:
        laterality = 'no annotated target on sampled planes'
    elif left > 1.5*right:
        laterality = 'left predominant'
    elif right > 1.5*left:
        laterality = 'right predominant'
    else:
        laterality = 'bilateral without hemispheric predominance'
    classes = [text for label,text in LABELS[cohort].items() if np.any(data[:,:,planes]==label)]
    canvas = np.asarray(plain_image).copy()
    for i,z in enumerate(planes):
        tile = Image.fromarray(pad_square(radiological(target[:,:,z])).astype('uint8')*255).resize(
            (TILE,TILE),Image.Resampling.NEAREST)
        binary = np.asarray(tile)>0
        eroded = np.asarray(tile.filter(ImageFilter.MinFilter(3)))>0
        edge = Image.fromarray(((binary & ~eroded)*255).astype('uint8')).filter(ImageFilter.MaxFilter(3))
        region = canvas[(i//GRID)*TILE:(i//GRID+1)*TILE,(i%GRID)*TILE:(i%GRID+1)*TILE]
        region[np.asarray(edge)>0] = [0,255,0]
    attrs = {'laterality':laterality,'left_target_voxels':left,'right_target_voxels':right,
             'classes':classes or ['no annotated target on sampled planes'],
             'target_visible_in_sampled_planes':bool(left+right),
             'sampled_target_voxels':left+right,'volume_target_voxels':int(target.sum()),
             'scope':'sampled_planes; class labels are privileged multi-sequence annotations'}
    return attrs,Image.fromarray(canvas)
