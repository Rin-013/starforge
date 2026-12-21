"""Pure playback of already-smoothed, line-relative Starforge mouth weights."""
import hashlib
import math

from starforge.stage.inputs import StudioInputError, read_json

CHANNELS = ("aa", "ih", "ou", "ee", "oh")
ALIASES = dict(zip(CHANNELS, ("a", "i", "u", "e", "o")))


def validate_visemes(doc, *, audio_sha256, text, line_id=None, pointer="/visemes", warnings=None):
    def invalid(message, code="E_VISEMES_SCHEMA"):
        raise StudioInputError(code, pointer, message)
    if not isinstance(doc, dict) or doc.get("schema") != "starforge.visemes/1":
        invalid("Expected starforge.visemes/1 document.")
    if doc.get("timebase") != "line_relative_seconds" or doc.get("channels") != list(CHANNELS):
        invalid("Expected line-relative seconds and the five canonical mouth channels.")
    fps = doc.get("frames_fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or not 0 < fps <= 240:
        invalid("Viseme frame rate must be finite and positive, at most 240.")
    rows = doc.get("weights")
    if not isinstance(rows, list) or not rows:
        invalid("Viseme weights must contain at least one frame.")
    if any(not isinstance(row, list) or len(row) != 5 or
           any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in row)
           for row in rows):
        invalid("Each viseme frame must contain five finite weights in 0..1.")
    if doc.get("frame_count", len(rows)) != len(rows):
        invalid("Viseme frame_count differs from the weight array.")
    if doc.get("wav_sha256") != audio_sha256 or (doc.get('text_sha256') is not None and doc.get("text_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()):
        invalid("Visemes do not match this line's audio and text.", "E_QA_VISEMES_STALE")
    if doc.get('text_sha256') is None and warnings is not None:
        warnings.append(dict(code='W_VISEMES_TEXT_UNVERIFIED',severity='warning',path=pointer+'/text_sha256',message='Visemes were generated without a transcript; audio hash verified.',auto_fixable=False))
    if doc.get("line_id") not in (None, line_id):
        invalid("Visemes identify a different dialogue line.", "E_QA_VISEMES_STALE")
    return doc


def load_visemes(root, path, *, audio_path, text, line_id=None, pointer="/visemes", warnings=None):
    return validate_visemes(read_json(root, path, pointer),
                            audio_sha256=hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                            text=text, line_id=line_id, pointer=pointer, warnings=warnings)


def sample_visemes(doc, program_time, line_start):
    """Linear interpolation at source fps; never repeats the final mouth after the line."""
    t = program_time-line_start
    rows, fps = doc["weights"], doc["frames_fps"]
    if t < 0 or t >= len(rows)/fps:
        return {name: 0.0 for name in ALIASES.values()}
    position = t*fps
    left = min(int(position), len(rows)-1)
    right = min(left+1, len(rows)-1)
    fraction = position-left
    return {ALIASES[name]: rows[left][i]*(1-fraction)+rows[right][i]*fraction
            for i, name in enumerate(CHANNELS)}
