"""CPU-only checks for public inference inputs and checkpoint integrity."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesionspeak import inference


class InferenceInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def volume(self, array):
        path = self.directory / 'synthetic.nii.gz'
        nib.save(nib.Nifti1Image(array, np.eye(4)), path)
        return path

    def test_rendering_matches_fixed_four_plane_policy(self):
        voxels = np.arange(24 * 20 * 30, dtype=np.float32).reshape(24, 20, 30) + 1
        image, metadata = inference.prepare_mri(self.volume(voxels))
        self.assertEqual(image.size, (336, 336))
        self.assertEqual(image.mode, 'RGB')
        self.assertEqual(metadata['selected_planes'], [23, 17, 11, 5])
        self.assertNotIn(str(self.directory), json.dumps(metadata))

    def test_4d_or_blank_volumes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, '3D'):
            inference.prepare_mri(self.volume(np.ones((12, 12, 12, 2), dtype=np.float32)))
        with self.assertRaisesRegex(ValueError, 'Empty'):
            inference.prepare_mri(self.volume(np.zeros((12, 12, 12), dtype=np.float32)))

    def test_unknown_sequence_fails_before_model_load(self):
        from PIL import Image
        with self.assertRaisesRegex(ValueError, 'sequence'):
            inference.Predictor().predict_montage(Image.new('RGB', (336, 336)), 'unknown')

    def test_corrupt_or_wrong_checkpoint_rejected(self):
        data = b'synthetic checkpoint bytes, not real model weights'
        weights = self.directory / 'adapter_model.safetensors'
        weights.write_bytes(data)
        (self.directory / 'adapter_config.json').write_text(json.dumps(dict(
            peft_type='LORA', modules_to_save=['mm_projector'], r=32, lora_alpha=64,
            target_modules=['model.vision_tower.q_proj'])))
        spec = {'models': {'42': {'sha256': hashlib.sha256(data).hexdigest()}}}
        with patch.object(inference, 'registry', return_value=spec):
            inference.validate_adapter(self.directory, 42)
            weights.write_bytes(data + b'corruption')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                inference.validate_adapter(self.directory, 42)


if __name__ == '__main__':
    unittest.main()
