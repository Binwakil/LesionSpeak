"""Fixed validation-only visual and metadata controls; no test data/masks."""
import copy,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image
from lesion_guidance import prompt
REV=Path(__file__).resolve().parents[1]


def cross_patient_permutation(patient_ids,seed):
    """One-to-one randomized assignment forbidding any same-patient donor."""
    patients=np.asarray(patient_ids)
    if patients.ndim!=1 or not len(patients):raise ValueError('Nonempty patient list required')
    rng=np.random.default_rng(seed);cost=rng.random((len(patients),len(patients)))
    forbidden=patients[:,None]==patients[None,:];cost[forbidden]=1e9
    recipient,donor=linear_sum_assignment(cost)
    if forbidden[recipient,donor].any():raise ValueError('No cross-patient permutation exists in stratum')
    if not np.array_equal(recipient,np.arange(len(patients))):raise RuntimeError('Invalid assignment order')
    return donor.tolist()


def main():
    out=REV/'manifests/validation_controls';out.mkdir(exist_ok=False)
    rows=json.loads((REV/'manifests/val_FT.json').read_text())
    registry={r['id']:r for r in json.loads((REV/'private/source_registry.json').read_text()) if r['split']=='val'}
    guidance={r['id']:r['attributes'] for r in json.loads((REV/'private/trainval_guidance.json').read_text()) if r['id'] in registry}
    strata=defaultdict(list)
    for i,row in enumerate(rows):strata[(registry[row['id']]['cohort'],registry[row['id']]['sequence'])].append(i)
    mapping={};audit=[]
    for j,(stratum,indices) in enumerate(sorted(strata.items())):
        donors=cross_patient_permutation([registry[rows[i]['id']]['patient_root'] for i in indices],20260926+j)
        for k,donor in enumerate(donors):mapping[indices[k]]=indices[donor]
        audit.append({'cohort':stratum[0],'sequence':stratum[1],'records':len(indices),'seed':20260926+j})
    blank=REV/'rendered_images/blank_control.png'
    if blank.exists():raise RuntimeError('Blank control already exists')
    Image.new('RGB',(336,336),(0,0,0)).save(blank)
    neutral_rows=json.loads((REV/'manifests/val_FT-neutral.json').read_text())
    assert [r['id'] for r in neutral_rows]==[r['id'] for r in rows]
    manifests={name:copy.deepcopy(rows) for name in ['blank','shuffled','full_hint_retained']}
    manifests.update({name:copy.deepcopy(neutral_rows) for name in ['blank_neutral','shuffled_neutral']})
    provenance=[]
    for i,row in enumerate(rows):
        cid=row['id'];donor=rows[mapping[i]]
        for name in ['blank','blank_neutral']:manifests[name][i]['image']=str(blank)
        for name in ['shuffled','shuffled_neutral']:manifests[name][i]['image']=donor['image']
        manifests['full_hint_retained'][i]['conversations'][0]['value']=prompt(registry[cid]['sequence'],'LA',guidance[cid])
        provenance.append({'recipient_id':cid,'donor_id':donor['id'],'recipient_patient':registry[cid]['patient_root'],'donor_patient':registry[donor['id']]['patient_root']})
    hashes={}
    for name,records in manifests.items():
        p=out/(name+'.json');p.write_text(json.dumps(records,indent=2)+'\n');hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (REV/'private/validation_shuffle_mapping.json').write_text(json.dumps(provenance,indent=2)+'\n')
    summary={'status':'built, not yet evaluated','records_per_control':len(rows),'split':'validation','shuffle':'one-to-one random-cost matching within cohort and sequence; all donors different patients','strata':audit,'same_patient_donors':sum(p['recipient_patient']==p['donor_patient'] for p in provenance),'manifest_hashes':hashes,'blank_image_sha256':hashlib.sha256(blank.read_bytes()).hexdigest(),'interpretation':'Blank is out-of-distribution; full-hint retained is privileged segmentation-informed reference, not primary inference.'}
    (REV/'audits/validation_controls.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['strata','manifest_hashes']},indent=2))

if __name__=='__main__':main()
