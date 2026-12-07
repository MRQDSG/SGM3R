import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from point3r_sfm.sfm.local_extension import LocalMapExtension


class LocalExtensionTests(unittest.TestCase):
    def test_trigger_requires_both_stalls_and_respects_retry_interval(self):
        with tempfile.TemporaryDirectory() as temp:
            extension = LocalMapExtension(temp, 8)
            extension._build = Mock(return_value=(None, {'reason': 'no_validated_candidate'}))
            self.assertEqual(extension.maybe_extend(None, 24, None, None, False), (None, None))
            extension.observe_query(False)
            self.assertEqual(extension.maybe_extend(None, 32, None, None, False), (None, None))
            extension.observe_query(False)
            outcome, record = extension.maybe_extend(None, 40, None, None, False)
            self.assertIsNone(outcome)
            self.assertFalse(record['accepted'])
            self.assertEqual(record['query_failures'], 2)
            self.assertEqual(extension.maybe_extend(None, 48, None, None, False), (None, None))
            extension.observe_query(True)
            self.assertEqual(extension.maybe_extend(None, 56, None, None, False), (None, None))
            extension._build.assert_called_once()

    def test_new_registration_resets_stall_and_successful_extension_writes_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            extension = LocalMapExtension(temp, 8)
            model = Mock()
            extension._build = Mock(return_value=(model, {'reason': 'accepted'}))
            extension.observe_query(False)
            extension.observe_query(False)
            self.assertEqual(extension.maybe_extend(None, 40, None, None, False), (None, None))
            self.assertEqual(extension.maybe_extend(None, 48, None, None, True), (None, None))
            self.assertEqual(extension.maybe_extend(None, 56, None, None, False), (None, None))
            (saved, source), record = extension.maybe_extend(None, 64, None, None, False)
            self.assertIs(saved, model)
            self.assertEqual(source, Path(temp) / 'local_extension' / '000064' / 'model')
            model.write.assert_called_once_with(str(source))
            self.assertTrue(record['accepted'])
            self.assertEqual(extension.stalled_updates, 0)


if __name__ == '__main__':
    unittest.main()
