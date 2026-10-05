"""Verify generated manifests independently of the input-builder control flow."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np
from PIL import Image

REV=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    registry=json.loads((REV/'private/source_registry.json').read_text())
    renders=json.loads((REV/'private/render_registry.json').read_text())
    guidance=json.loads((REV/'private/trainval_guidance.json').read_text())
    complete=json.loads((REV/'manifests/input_build_complete.json').read_text())
    source={r['id']:r for r in registry};render={r['id']:r for r in renders};guide={r['id']:r for r in guidance}
    assert len(source)==len(registry) and len(registry)>0
    assert len(render)==len(renders)==len(registry) and set(render)==set(source)
    assert set(guide)=={r['id'] for r in registry if r['split'] in ('train','val')}
    assert len(guide)==len(guidance)==sum(r['split'] in ('train','val') for r in registry)
    assert digest(REV/'private/source_registry.json')==complete['registry_sha256']
    for record in renders:
        assert record['policy_hash']==complete['policy_hash']
        assert digest(record['image'])==record['png_sha256']
        with Image.open(record['image']) as im:
            assert im.size==(336,336) and im.mode=='RGB'
        assert len(set(record['selected_planes']))==9
        assert record['selected_planes']==sorted(record['selected_planes'],reverse=True)
    for cid,g in guide.items():
        assert digest(g['contour_image'])==g['contour_sha256']
        with Image.open(g['contour_image']) as im: overlay=np.asarray(im)
        with Image.open(render[cid]['image']) as im: plain=np.asarray(im)
        different=np.any(overlay!=plain,axis=2)
        assert np.all(overlay[different]==[0,255,0])
    neutral=None
    for name,manifest_info in complete['manifest_hashes'].items():
        path=REV/'manifests'/name;assert digest(path)==manifest_info['sha256']
        records=json.loads(path.read_text());split,kind=path.stem.split('_',1)
        expected={r['id'] for r in registry if r['split']==split}
        assert len(records)==len(expected)==manifest_info['records']
        assert {r['id'] for r in records}==expected
        for rec in records:
            assert set(rec)=={'id','image','conversations'}
            cid=rec['id'];human,target=rec['conversations']
            assert human['from']=='human' and target['from']=='gpt'
            assert target['value']==source[cid]['reference']
            expected_image=guide[cid]['contour_image'] if kind.startswith('Contour') else render[cid]['image']
            assert rec['image']==expected_image
            text=human['value'];assert text.count('<image>')==1
            prefix=text.split('\n[LESION:')[0]
            if neutral is None:neutral=prefix
            assert prefix==neutral
            if kind in ('FT','Contour-NoHint'):
                assert text==neutral and '[LESION:' not in text
            else:
                suffix=text.split('\n[LESION:')[1]
                if kind=='Lat':assert 'sequence:' not in suffix and 'classes:' not in suffix
                if kind in ('Mod','Contour-Mod'):assert 'laterality:' not in suffix and 'classes:' not in suffix
    assert neutral is not None
    for forbidden in ['T1','T2','FLAIR','left','right','GLI','MEN','MET','WMH']:
        assert forbidden not in neutral
    # Independent image-only plane reconstruction across all cohort/split strata.
    chosen={}
    for r in registry:
        chosen.setdefault((r['cohort'],r['split']),r)
        original=nib.as_closest_canonical(nib.load(r['source_mri']))
        a=original.affine[:3,:3]
        if not np.allclose(a,np.diag(np.diag(a)),atol=1e-4,rtol=0):
            chosen[('oblique',r['id'])]=r
    for r in chosen.values():
        original=nib.as_closest_canonical(nib.load(r['source_mri']))
        a=original.affine[:3,:3]
        if not np.allclose(a,np.diag(np.diag(a)),atol=1e-4,rtol=0):
            original=resample_to_output(original,voxel_sizes=nib.affines.voxel_sizes(original.affine),
                                        order=1,mode='constant',cval=0)
        vol=np.asanyarray(original.dataobj)
        np.testing.assert_allclose(original.affine,render[r['id']]['canonical_affine'])
        indices=np.where(np.any(vol!=0,axis=(0,1)))[0]
        expected=sorted([int(indices[0]+np.floor(f*(indices[-1]-indices[0]))) for f in np.arange(1,10)/10],reverse=True)
        assert expected==render[r['id']]['selected_planes']
    summary={'status':'PASS','plain_images_verified':len(render),'trainval_overlays_verified':len(guide),
             'manifest_records_verified':sum(v['records'] for v in complete['manifest_hashes'].values()),
             'independent_plane_checks':len(chosen),
             'primary_prompt_unique_count':1,'test_guidance_records':len(set(guide)&{r['id'] for r in registry if r['split']=='test'}),
             'limits':'Does not validate clinical hint semantics or prove reference statements visible; these are technical consistency checks only.'}
    (REV/'audits/input_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
