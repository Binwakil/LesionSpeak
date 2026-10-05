import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
from render_mri import render_mri
from lesion_guidance import derive_guidance, prompt, BASE_PROMPT


class RenderingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vol = np.zeros((30,24,25),dtype=np.float32)
        self.vol[2:28,2:22,2:23] = np.arange(26*20*21,dtype=np.float32).reshape(26,20,21)+1
        self.affine = np.eye(4)
        self.path = self.save('ras.nii',self.vol,self.affine)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self,name,data,affine):
        p=self.root/name
        nib.save(nib.Nifti1Image(data,affine),p)
        return p

    def test_reoriented_same_anatomy_is_pixel_identical(self):
        a,meta=render_mri(self.path)
        lps=np.diag([-1.,-1.,1.,1.]);lps[:2,3]=[29,23]
        b,other=render_mri(self.save('lps.nii',self.vol[::-1,::-1,:],lps))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(meta['selected_planes'],other['selected_planes'])
        self.assertEqual(a.size,(336,336))
        self.assertEqual(a.mode,'RGB')

    def test_nonfinite_and_blank_inputs_fail(self):
        for data in [np.zeros_like(self.vol),np.full_like(self.vol,np.nan)]:
            with self.assertRaises(ValueError):render_mri(self.save('bad.nii',data,self.affine))

    def test_mri_renderer_has_no_guidance_argument(self):
        self.assertEqual(list(inspect.signature(render_mri).parameters),['path'])
        a,_=render_mri(self.path)
        self.save('unrelated_mask.nii',np.ones_like(self.vol),self.affine)
        b,_=render_mri(self.path)
        np.testing.assert_array_equal(a,b)

    def test_ras_high_x_is_patient_right_and_enhancement_is_label3(self):
        image,meta=render_mri(self.path)
        mask=np.zeros_like(self.vol);mask[20:26,7:15,2:23]=3
        attrs,contour=derive_guidance(self.save('seg.nii',mask,self.affine),'GLI',meta,image)
        self.assertEqual(attrs['laterality'],'right predominant')
        self.assertEqual(attrs['classes'],['enhancing tumour'])
        self.assertFalse(np.array_equal(image,contour))
        # Radiological convention puts high-x (patient right) on image-left.
        green=np.all(np.asarray(contour)[:112,:112]==[0,255,0],axis=-1)
        self.assertLess(np.nonzero(green)[1].mean(),56)

    def test_wmh_other_pathology_does_not_generate_tumour_hints(self):
        image,meta=render_mri(self.path)
        mask=np.zeros_like(self.vol);mask[20:26,7:15,2:23]=2
        attrs,contour=derive_guidance(self.save('wmh.nii',mask,self.affine),'WMH',meta,image)
        self.assertFalse(attrs['target_visible_in_sampled_planes'])
        np.testing.assert_array_equal(image,contour)
        self.assertNotIn('edema',' '.join(attrs['classes']))

    def test_masks_outside_sampled_planes_cannot_change_hint(self):
        image,meta=render_mri(self.path)
        z=next(z for z in range(25) if z not in meta['selected_planes'])
        mask=np.zeros_like(self.vol);mask[4:9,5:10,z]=3
        attrs,contour=derive_guidance(self.save('outside.nii',mask,self.affine),'GLI',meta,image)
        self.assertFalse(attrs['target_visible_in_sampled_planes'])
        np.testing.assert_array_equal(image,contour)

    def test_primary_prompt_is_identical_across_sequences(self):
        for seq in ['t1c','t1n','t2w','t2f']:
            self.assertEqual(prompt(seq),BASE_PROMPT)
            self.assertEqual(prompt(seq,'Contour-NoHint'),BASE_PROMPT)
        with self.assertRaises(ValueError):prompt('DWI')

    def test_oblique_image_and_mask_share_resampled_grid(self):
        angle=np.deg2rad(8)
        affine=np.eye(4)
        affine[:3,:3]=[[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
        mask=np.zeros_like(self.vol);mask[20:26,7:15,2:23]=3
        image,meta=render_mri(self.save('oblique.nii',self.vol,affine))
        grid=np.asarray(meta['canonical_affine'])[:3,:3]
        np.testing.assert_allclose(grid,np.diag(np.diag(grid)))
        attrs,contour=derive_guidance(self.save('oblique_seg.nii',mask,affine),'GLI',meta,image)
        self.assertEqual(attrs['laterality'],'right predominant')
        self.assertEqual(attrs['classes'],['enhancing tumour'])
        self.assertTrue(attrs['target_visible_in_sampled_planes'])
        self.assertFalse(np.array_equal(image,contour))
        wrong=affine.copy();wrong[0,3]+=1
        with self.assertRaises(ValueError):
            derive_guidance(self.save('wrong_grid.nii',mask,wrong),'GLI',meta,image)


if __name__=='__main__':unittest.main()
