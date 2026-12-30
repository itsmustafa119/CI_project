"""Offline integration tests using known reference bytes as a mock Kaggle cache.

No remote Kaggle call is made; tests verify the local decision logic and the
KaggleHub recovery/validation interface with a simulated cache directory.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock
import gzip
import shutil
import sys
import unittest
from src import data_setup as ds

class DataSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.local = self.base / 'local'
        self.cache = self.base / 'mock-kaggle-cache'
        self.local.mkdir()
        self.cache.mkdir()
        for name in ds.REFERENCE:
            shutil.copyfile(ds.DATA_DIR / (name+'.gz'), self.local / (name+'.gz'))
    def mock_kaggle(self, corruption=None):
        # Raw IDX files represent the format exposed by the Kaggle dataset.
        for name in ds.REFERENCE:
            dst = self.cache / name
            with gzip.open(ds.DATA_DIR / (name+'.gz'), 'rb') as src, dst.open('wb') as out:
                shutil.copyfileobj(src, out)
            if name==corruption:
                with dst.open('r+b') as f:
                    f.seek(-1, 2)
                    old=f.read(1)
                    f.seek(-1, 2)
                    f.write(bytes([old[0]^1]))
        fake = Mock()
        fake.dataset_download.return_value = str(self.cache)
        return fake
    def test_valid_local_never_downloads(self):
        with patch.object(ds, 'download_from_kaggle', side_effect=AssertionError('network called')):
            self.assertEqual(ds.ensure_data(self.local), 'local')
    def test_valid_local_raw_never_downloads(self):
        name='train-labels-idx1-ubyte'
        compressed=self.local/(name+'.gz')
        with gzip.open(compressed,'rb') as src, (self.local/name).open('wb') as out:
            shutil.copyfileobj(src,out)
        compressed.unlink()
        with patch.object(ds, 'download_from_kaggle', side_effect=AssertionError('network called')):
            self.assertEqual(ds.ensure_data(self.local), 'local')
        self.assertTrue(ds.verify_local(self.local))
    def test_missing_and_corrupt_recover_without_rewriting_valid(self):
        names=list(ds.REFERENCE)
        missing=self.local/(names[0]+'.gz'); missing.unlink()
        corrupt=self.local/(names[1]+'.gz'); corrupt.write_bytes(b'broken')
        valid=self.local/(names[2]+'.gz'); orig=valid.read_bytes()
        fake=self.mock_kaggle()
        with patch.dict(sys.modules, {'kagglehub':fake}):
            self.assertEqual(ds.ensure_data(self.local), 'kagglehub')
        fake.dataset_download.assert_called_once_with(ds.KAGGLE_DATASET)
        self.assertEqual(valid.read_bytes(),orig)
        self.assertTrue(ds.verify_local(self.local))
        with patch.object(ds, 'download_from_kaggle', side_effect=AssertionError('download again')):
            self.assertEqual(ds.ensure_data(self.local), 'local')
    def test_hash_mismatch_refuses_partial_replacement(self):
        names=list(ds.REFERENCE)
        absent=self.local/(names[0]+'.gz'); absent.unlink()
        bad=self.local/(names[1]+'.gz'); bad.write_bytes(b'broken')
        fake=self.mock_kaggle(corruption=names[1])
        with patch.dict(sys.modules, {'kagglehub':fake}):
            with self.assertRaisesRegex(ValueError,'does not contain a verified'):
                ds.ensure_data(self.local)
        self.assertFalse(absent.exists())
        self.assertEqual(bad.read_bytes(),b'broken')

if __name__ == '__main__':
    unittest.main(verbosity=2)
