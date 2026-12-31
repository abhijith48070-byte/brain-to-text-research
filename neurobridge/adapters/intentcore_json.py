from __future__ import annotations
import json
from pathlib import Path
from intentcore.observation import Observation, SlotObservation
from intentcore.vocab import Vocabulary


class DecoderContractError(ValueError):
    pass


def observation_from_calibrated_json(path: str | Path, vocab: Vocabulary) -> Observation:
    """Load calibrated per-slot probabilities; never infer confidence from transcript text.

    Expected object: {"source":"neural_decoder", "calibrated":true,
    "session_id":"...", "calibration_id":"...", "slots":{"task":{"email":0.8,...}}}
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DecoderContractError(f"cannot read decoder output: {exc}") from exc
    if payload.get("calibrated") is not True:
        raise DecoderContractError("decoder output is not marked as calibrated; refusing to assign confidence")
    if not payload.get("session_id") or not payload.get("calibration_id"):
        raise DecoderContractError("session_id and calibration_id are required for traceability")
    slots = payload.get("slots")
    if not isinstance(slots, dict) or not slots:
        raise DecoderContractError("slots must be a non-empty mapping of slot -> class probabilities")
    try:
        obs = Observation({name: SlotObservation(name, probs) for name, probs in slots.items()},
                          source="neural_decoder")
        obs.validate(vocab)
    except Exception as exc:
        raise DecoderContractError(f"decoder output violates the IntentCore vocabulary: {exc}") from exc
    return obs
