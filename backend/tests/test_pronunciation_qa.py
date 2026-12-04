"""The pronunciation checker must tell a wrong word from a differently spelled one."""

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.pronunciation_qa import (  # noqa: E402
    LINE_NEEDS_LISTENING,
    WORD_MATCH_THRESHOLD,
    align_words,
    kannada_words,
    similarity,
    skeleton,
    skeleton_cer,
)


def test_vowel_length_is_not_a_pronunciation_error():
    # The model often writes a short vowel for a long one; a child hears the same word.
    assert similarity("ನೀರು", "ನಿರು") == 1.0
    assert similarity("ಮಳೆ", "ಮಾಳೆ") == 1.0


def test_anusvara_becoming_a_nasal_is_correct():
    # ಸಿಂಹ is said "simha", so Whisper writing ಸಿಮ್ಹ is the same sound, not a mistake.
    assert skeleton("ಸಿಂಹ") == skeleton("ಸಿಮ್ಹ")
    assert similarity("ಸಿಂಹ", "ಸಿಮ್ಹ") == 1.0


def test_a_wrong_consonant_is_caught():
    assert similarity("ಡಾಲಿ", "ದಾಲಿ") < WORD_MATCH_THRESHOLD
    assert similarity("ಕಲ್ಲುಗಳ", "ಕನ್ನುಗಳ") < WORD_MATCH_THRESHOLD


def test_skeleton_cer_scores_a_clean_line_as_zero():
    line = "ಚುಕ್ಕಿ ಖುಷಿಯಿಂದ ಮಿನುಗುತ್ತೆ"
    assert skeleton_cer(line, line) == 0.0
    assert 0.0 < skeleton_cer(line, "ಚುಕ್ಕಿ ಕುಶಿಯಿಂದ ಮಿನುಗುತ್ತೆ") < LINE_NEEDS_LISTENING


def test_skeleton_cer_flags_a_line_with_missing_words():
    assert skeleton_cer("ಮುನಿ ಕಾಡಿಗೆ ಹೋದ", "ಮುನಿ ಹೋದ") > LINE_NEEDS_LISTENING


def test_align_words_pairs_heard_words_with_the_intended_one():
    verdicts = align_words(kannada_words("ಮುನಿ ಕಾಡಿಗೆ ಹೋದ"), kannada_words("ಮುನಿ ಕಾಡಿಗೆ ಹೋದರು"))

    assert [verdict.intended for verdict in verdicts] == ["ಮುನಿ", "ಕಾಡಿಗೆ", "ಹೋದ"]
    assert verdicts[0].heard == "ಮುನಿ"
    assert not any(verdict.wrong for verdict in verdicts)


def test_align_words_reports_nothing_heard_for_a_dropped_word():
    verdicts = align_words(kannada_words("ಮುನಿ ಕಾಡಿಗೆ ಹೋದ"), kannada_words("ಮುನಿ ಕಾಡಿಗೆ"))

    dropped = next(verdict for verdict in verdicts if verdict.intended == "ಹೋದ")
    assert dropped.heard == ""
    assert dropped.wrong
