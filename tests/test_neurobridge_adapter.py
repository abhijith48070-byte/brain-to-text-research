import json
import tempfile
import unittest
from pathlib import Path
from intentcore.vocab import default_vocabulary
from neurobridge.adapters.intentcore_json import observation_from_calibrated_json, DecoderContractError

class DecoderAdapterTests(unittest.TestCase):
    def test_calibrated_payload_is_accepted(self):
        payload = {
            "calibrated": True, "session_id": "p01_s02", "calibration_id": "cal-v1",
            "slots": {
                "task": {"email": 0.8, "game": 0.1, "reservation": 0.1},
                "recipient": {"boss": 0.7, "professor": 0.1, "friend": 0.1, "family": 0.1},
                "purpose": {"leave": 0.7, "extension": 0.1, "meeting": 0.1, "thanks": 0.05, "apology": 0.05}
            }
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'decoder.json'
            path.write_text(json.dumps(payload))
            obs = observation_from_calibrated_json(path, default_vocabulary())
        self.assertEqual(obs.source, 'neural_decoder')
        self.assertEqual(obs.slots['task'].top()[0], 'email')

    def test_uncalibrated_payload_is_rejected(self):
        payload = {"calibrated": False, "session_id": "p01_s02", "calibration_id": "x",
                   "slots": {"task": {"email": 1.0}}}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'decoder.json'
            path.write_text(json.dumps(payload))
            with self.assertRaises(DecoderContractError):
                observation_from_calibrated_json(path, default_vocabulary())

if __name__ == '__main__':
    unittest.main()
