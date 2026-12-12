"""The TTS lexicon rewrites names wherever they appear in the shipped story text.

The beat to synthesise is found by the words it contains, not by its id.
"""

from pathlib import Path

from app.engine.kannada_pronunciation import (
    apply_tts_lexicon,
    number_to_kannada_word,
    prepare_kannada_for_tts,
    split_sentences,
)
from app.services.story_repository import StoryRepository

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content"
STORY_ID = "muni_and_the_lost_star"


def beat_text_using(story, locale, *phrases) -> str:
    """The text of the first beat that uses every one of `phrases`."""
    for beat in story.beats:
        text = locale.resolve_key(beat.textKey)
        if all(phrase in text for phrase in phrases):
            return text
    raise AssertionError(f"no beat in {story.storyId} uses {phrases}")


def test_lexicon_replaces_whole_tokens_only():
    text = apply_tts_lexicon("ಟ್ವಿಂಕಲ್ ನಕ್ಷತ್ರ ಮತ್ತು ಟ್ವಿ ಬಂತು", {"ಟ್ವಿ": "ಟ್ವೀ"})
    assert "ಟ್ವೀ ಬಂತು" in text
    # the same letters glued inside another word must survive untouched
    assert "ಟ್ವಿಂಕಲ್" in text


def test_phrase_key_wins_over_its_own_component_words():
    lexicon = {"ಮಿಣುಕು ಹುಳು": "ಮಿನುಗು ಹುಳು", "ಮಿಣುಕು": "ಮಿನುಗು"}
    assert apply_tts_lexicon("ಮಿಣುಕು ಹುಳು ಟ್ವಿ", lexicon) == "ಮಿನುಗು ಹುಳು ಟ್ವಿ"


def test_story_lexicon_applies_then_parent_overrides_win():
    story_lex = {"ಟ್ವಿ": "ಟ್ವೀ"}
    parent = {"ಟ್ವೀ": "ಟ್ವೀಸ್"}
    assert prepare_kannada_for_tts("ಟ್ವಿ ಬಂತು", parent, story_lex) == "ಟ್ವೀಸ್ ಬಂತು"


def test_lexicon_reaches_inflected_forms_but_not_other_words():
    lexicon = {"ಟ್ವಿ": "ಟ್ವೀ"}
    assert apply_tts_lexicon("ಟ್ವಿಯನ್ನು ಕರೆ", lexicon) == "ಟ್ವೀಯನ್ನು ಕರೆ"
    assert apply_tts_lexicon("ಟ್ವಿಯ ಜೊತೆ ಹೋಗು", lexicon) == "ಟ್ವೀಯ ಜೊತೆ ಹೋಗು"
    assert apply_tts_lexicon("ಟ್ವಿಗೆ ಹೇಳಿ", lexicon) == "ಟ್ವೀಗೆ ಹೇಳಿ"
    assert apply_tts_lexicon("ಟ್ವಿಂಕಲ್ ನಕ್ಷತ್ರ", lexicon) == "ಟ್ವಿಂಕಲ್ ನಕ್ಷತ್ರ"


def test_lexicon_reaches_verb_and_case_forms_in_stories():
    lexicon = {"ಮಿಣುಕು ಹುಳು": "ಮಿನುಗು ಹುಳು", "ಮಿಣುಕು": "ಮಿನುಗು"}
    assert apply_tts_lexicon("ಮಿಣುಕು ಹುಳುವನ್ನು ನೋಡು", lexicon) == "ಮಿನುಗು ಹುಳುವನ್ನು ನೋಡು"
    assert apply_tts_lexicon("ಮಿಣುಕುತ್ತಿದೆ", lexicon) == "ಮಿನುಗುತ್ತಿದೆ"
    assert apply_tts_lexicon("ತಂಗಿಗೆ ಸಹಾಯ ಮಾಡು", {"ತಂಗಿ": "ತಂಗೀ"}) == "ತಂಗೀಗೆ ಸಹಾಯ ಮಾಡು"


def test_number_words_are_real_kannada_numbers():
    assert number_to_kannada_word(13) == "ಹದಿಮೂರು"
    assert number_to_kannada_word(14) == "ಹದಿನಾಲ್ಕು"
    assert number_to_kannada_word(21) == "ಇಪ್ಪತ್ತು ಒಂದು"
    assert number_to_kannada_word(45) == "ನಲವತ್ತು ಐದು"
    assert number_to_kannada_word(100) == "ನೂರು"


def test_split_sentences_keeps_terminators_and_counts_ellipsis_once():
    parts = split_sentences("ಸಂಜೆ ಆಯ್ತು. ಮುನಿ ನೋಡ್ತಾ ಇತ್ತು! ಯಾರು ಬಂತು?")
    assert [(p.text, p.terminator) for p in parts] == [
        ("ಸಂಜೆ ಆಯ್ತು.", "."),
        ("ಮುನಿ ನೋಡ್ತಾ ಇತ್ತು!", "!"),
        ("ಯಾರು ಬಂತು?", "?"),
    ]
    counting = split_sentences("ಒಂದು... ಎರಡು... ಮೂರು!")
    assert [p.terminator for p in counting] == ["...", "...", "!"]
    assert split_sentences("ಒಂದು ವಾಕ್ಯ")[0].terminator == ""


def test_prepare_keeps_ellipsis_for_the_renderer_pause():
    prepared = prepare_kannada_for_tts("ಒಂದು... ಎರಡು... ಮೂರು!")
    assert "..." in prepared


def test_prepare_still_handles_digits_and_punctuation():
    prepared = prepare_kannada_for_tts("3 ಹಣ್ಣುಗಳು — ಟ್ವಿ ನೋಡುತ್ತಿದ್ದಾನೆ!", story_lexicon={"ಟ್ವಿ": "ಟ್ವೀ"})
    assert "ಮೂರು" in prepared
    assert "3" not in prepared
    assert "—" not in prepared
    assert "ಟ್ವೀ" in prepared


def test_story_locale_ships_pronunciation_lexicon():
    repo = StoryRepository(CONTENT_DIR)
    _, locale = repo.get_story(STORY_ID, "kn-IN")
    lexicon = locale.tts_lexicon()
    assert lexicon["ಮಿಣುಕು ಹುಳು"] == "ಮಿನುಗು ಹುಳು"
    # The firefly needs no respelling: ಚುಕ್ಕಿ is said correctly as written, unlike ಟ್ವಿಂಕಲ್.
    assert "ಚುಕ್ಕಿ" not in lexicon


def test_synthesis_prepared_text_uses_story_lexicon():
    repo = StoryRepository(CONTENT_DIR)
    story, locale = repo.get_story(STORY_ID, "kn-IN")
    text = beat_text_using(story, locale, "ಮಿಣುಕು ಹುಳು", "ಚುಕ್ಕಿ")

    prepared = prepare_kannada_for_tts(text, story_lexicon=locale.tts_lexicon())

    assert "ಮಿನುಗು ಹುಳು" in prepared
    assert "ಚುಕ್ಕಿ" in prepared
    assert "ಮಿಣುಕು" not in prepared
