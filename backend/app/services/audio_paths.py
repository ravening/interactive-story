from pathlib import PurePosixPath

from app.models.story import BeatDefinition


def beat_audio_path(beat: BeatDefinition, voice: str) -> str | None:
    """
    Voice-specific relative path for a beat clip.

    The story keeps one ``audioKey`` per beat (``audio/kn-IN/intro.wav``); the voice
    segment is derived here so content never has to be rewritten per voice:
    ``audio/kn-IN/intro.wav`` -> ``audio/kn-IN/female/intro.wav``.
    """
    if not beat.audioKey:
        return None
    path = PurePosixPath(beat.audioKey)
    return str(path.parent / voice / path.name)
