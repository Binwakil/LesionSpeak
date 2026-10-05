import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_data', ROOT / 'scripts/prepare_data.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / 'image.nii').touch()
        (self.base / 'mask.nii').touch()
        self.rows = [dict(id=f'example-{split}', patient_root=f'patient-{split}',
                          split=split, cohort='GLI', sequence='t2f',
                          source_mri='image.nii', reference='Synthetic test finding.',
                          evaluation_segmentation='mask.nii')
                     for split in ['train', 'val', 'test']]

    def test_test_mask_is_never_required_or_copied(self):
        self.rows[-1]['evaluation_segmentation'] = '/does/not/exist/test-mask.nii'
        result = prepare.validate_registry(self.rows, self.base)
        self.assertIsNone(result[-1]['evaluation_segmentation'])
        self.assertTrue(Path(result[0]['source_mri']).is_absolute())

    def test_patient_overlap_rejected(self):
        self.rows[1]['patient_root'] = self.rows[0]['patient_root']
        with self.assertRaisesRegex(ValueError, 'multiple partitions'):
            prepare.validate_registry(self.rows, self.base)

    def test_duplicate_ids_rejected(self):
        self.rows[1]['id'] = self.rows[0]['id']
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            prepare.validate_registry(self.rows, self.base)

    def test_missing_training_mask_rejected(self):
        del self.rows[0]['evaluation_segmentation']
        with self.assertRaisesRegex(ValueError, 'segmentation path required'):
            prepare.validate_registry(self.rows, self.base)

    def test_unknown_metadata_and_empty_reference_rejected(self):
        for field, value in [('cohort', 'unknown'), ('sequence', 'unknown'), ('reference', '')]:
            with self.subTest(field=field):
                rows = [dict(row) for row in self.rows]
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    prepare.validate_registry(rows, self.base)

    def test_extra_private_fields_are_not_propagated(self):
        self.rows[0]['unneeded_metadata'] = 'synthetic extra field'
        result = prepare.validate_registry(self.rows, self.base)
        self.assertNotIn('unneeded_metadata', result[0])


if __name__ == '__main__':
    unittest.main()
