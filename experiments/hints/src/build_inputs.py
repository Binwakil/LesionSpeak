"""Render MRI montage inputs, then build training guidance without opening test masks.

Use --resume only with matching input/source/code hashes. All model manifests have
only id, image, conversations. The registry is never used directly by a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from render_mri import POLICY, POLICY_HASH, render_mri, sha256_file
from lesion_guidance import derive_guidance, prompt

REV=Path(__file__).resolve().parents[1]
KINDS=['FT','Lat','Mod','LA','Contour-NoHint','Contour-Mod']


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)


def render_one(task):
    row,resume,codehash=task
    cid=row['id']; name=hashlib.sha256(cid.encode()).hexdigest()[:24]
    dst=REV/'rendered_images/plain'/f'{name}.png'
    sidecar=REV/'private/render_records'/f'{name}.json'
    if resume and dst.exists() and sidecar.exists():
        old=json.loads(sidecar.read_text())
        if (old['id']==cid and old['code_hash']==codehash and old['policy_hash']==POLICY_HASH
            and old['source_sha256']==sha256_file(row['source_mri'])
            and old['png_sha256']==sha256_file(dst)):
            return old
        raise RuntimeError('Existing render does not match current provenance: '+cid)
    if dst.exists() or sidecar.exists():
        raise RuntimeError('Existing or incomplete render; inspect before rebuilding: '+cid)
    image,meta=render_mri(row['source_mri'])
    dst.parent.mkdir(parents=True,exist_ok=True)
    temp=dst.with_suffix('.tmp');image.save(temp,format='PNG');temp.replace(dst)
    result={'id':cid,'image':str(dst),'png_sha256':sha256_file(dst),'code_hash':codehash,**meta}
    dump(sidecar,result)
    return result


def guidance_one(task):
    from PIL import Image
    row,meta=task
    if row['split'] not in ('train','val'):
        raise ValueError('Test segmentation access is forbidden in input building')
    with Image.open(meta['image']) as im:
        attrs,contour=derive_guidance(row['evaluation_segmentation'],row['cohort'],meta,im.convert('RGB'))
    dst=REV/'rendered_images/contour_trainval'/Path(meta['image']).name
    dst.parent.mkdir(parents=True,exist_ok=True)
    contour.save(dst)
    return {'id':row['id'],'attributes':attrs,'contour_image':str(dst),
            'contour_sha256':sha256_file(dst),'segmentation_sha256':sha256_file(row['evaluation_segmentation'])}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    registry_path=REV/'private/source_registry.json'
    rows=json.loads(registry_path.read_text())
    if (REV/'manifests/input_build_complete.json').exists():
        raise SystemExit('Completed input build exists; verify before replacing.')
    codehash=sha256_file(Path(__file__).with_name('render_mri.py'))
    dump(REV/'configs/input_policy.json',{'policy':POLICY,'policy_hash':POLICY_HASH,
                                       'renderer_sha256':codehash,'registry_sha256':sha256_file(registry_path)})
    rendered=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,rec in enumerate(pool.map(render_one,((r,args.resume,codehash) for r in rows)),1):
            rendered.append(rec)
            if i%100==0:print(f'Plain MRI renders: {i}/{len(rows)}',flush=True)
    meta={r['id']:r for r in rendered}
    dump(REV/'private/render_registry.json',rendered)
    eligible=[r for r in rows if r['split'] in ('train','val')]
    guided=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,rec in enumerate(pool.map(guidance_one,((r,meta[r['id']]) for r in eligible)),1):
            guided.append(rec)
            if i%100==0:print(f'Train/validation guidance: {i}/{len(eligible)}',flush=True)
    guidance={r['id']:r for r in guided};dump(REV/'private/trainval_guidance.json',guided)
    manifest_hashes={}
    for split in ['train','val','test']:
        kinds=KINDS if split=='train' else ['FT']
        for kind in kinds:
            result=[]
            for row in rows:
                if row['split']!=split:continue
                cid=row['id'];g=guidance.get(cid)
                image=g['contour_image'] if kind.startswith('Contour') else meta[cid]['image']
                result.append({'id':cid,'image':image,'conversations':[
                    {'from':'human','value':prompt(row['sequence'],kind,g['attributes'] if g else None)},
                    {'from':'gpt','value':row['reference']}]})
            path=REV/'manifests'/f'{split}_{kind}.json';dump(path,result)
            manifest_hashes[path.name]={'sha256':sha256_file(path),'records':len(result)}
    coverage={}
    for split in ['train','val']:
        for cohort in ['GLI','MEN','MET','WMH']:
            selected=[r for r in eligible if r['split']==split and r['cohort']==cohort]
            visible=sum(guidance[r['id']]['attributes']['target_visible_in_sampled_planes'] for r in selected)
            coverage[f'{split}/{cohort}']={'records':len(selected),'target_on_sampled_planes':visible}
    summary={'policy_hash':POLICY_HASH,'plain_images':len(rendered),'guided_trainval_images':len(guided),
             'test_masks_opened_by_builder':0,'coverage_trainval_only':coverage,
             'manifest_hashes':manifest_hashes,'registry_sha256':sha256_file(registry_path),
             'guidance_code_sha256':sha256_file(Path(__file__).with_name('lesion_guidance.py')),
             'status':'built; independent manifest and visual audit pending'}
    dump(REV/'audits/input_build.json',summary)
    dump(REV/'manifests/input_build_complete.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
