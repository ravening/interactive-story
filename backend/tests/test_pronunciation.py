"""The TTS lexicon rewrites names wherever they appear in the shipped story text.

The beat to synthesise is found by the words it contains, not by its id.
"""

from pathlib import Path

from app.engine.kannada_pronunciation import apply_tts_lexicon, prepare_kannada_for_tts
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
