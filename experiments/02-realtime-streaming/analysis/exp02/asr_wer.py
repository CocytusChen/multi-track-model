"""Word-error scoring against the text supplied to the English TTS."""
from functools import lru_cache
import re
import unicodedata

NUMBER = re.compile(
    r"(?P<sign>(?<!\d)[+\-−])?(?:(?P<currency>[$€£])\s*)?"
    r"(?P<value>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|(?<!\w)\.[0-9]+)"
    r"(?P<suffix>(?:st|nd|rd|th)\b|\s*%)?"
)
PLACEHOLDER = re.compile(
    r"\b((?:chinese|japanese|korean|cyrillic|greek|arabic|hebrew|thai|devanagari|"
    r"bengali|tamil|telugu|gujarati|russian|unknown) letter)s?\b"
)
# Misaki 0.9.4's English eSpeak fallback renders these labels as one token.
PHONEME_PLACEHOLDER = re.compile(r"(?:ʧIniː?z|ʤ[æa]pəniː?z|tI)lɛ[Ttɾ]əɹ?")
NON_LATIN_SHARE = 0.05


@lru_cache(maxsize=1)
def number_lexicon():
    from misaki.en import Lexicon

    class NumberWords(Lexicon):
        """Use Kokoro's numeric expansion with word surfaces in place of IPA."""

        def __init__(self):
            pass

        def lookup(self, word, tag, stress, context):
            return word, 4

        def stem_s(self, word, tag, stress, context):
            return word, 4

    return NumberWords()


@lru_cache(maxsize=4096)
def expand_number(sign, currency, value, suffix):
    sign_word = "plus " if sign == "+" else ""
    ordinal = suffix if suffix in {"st", "nd", "rd", "th"} else ""
    number = ("-" if sign in {"-", "−"} else "") + value + ordinal
    lexicon = number_lexicon()
    spoken, _ = lexicon.get_number(number, currency, True, "")
    if currency and not lexicon.is_currency(value):
        spoken = lexicon.append_currency(spoken, currency)
    return f" {sign_word}{spoken}{' percent' if suffix == '%' else ''} "


def normalize_for_wer(text):
    """Expand written numbers with Misaki and canonicalize word spelling."""
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = NUMBER.sub(lambda m: expand_number(
        m["sign"], m["currency"], m["value"], (m["suffix"] or "").strip()), text)
    text = re.sub(r"\bper[\s-]+cent\b|%", " percent ", text)
    text = re.sub(r"[\W_]+", " ", text.replace("'", ""))
    return text.strip()


def tts_reference(row):
    """The manifest uses graphemes and the transcript uses tts_graphemes."""
    if row.get("spoken_form") is not None:
        return row["spoken_form"]
    return row.get("tts_graphemes", row.get("graphemes")) or ""


def exclusion_reasons(row, hypothesis=""):
    text = unicodedata.normalize("NFKC", tts_reference(row))
    graphemes = row.get("tts_graphemes", row.get("graphemes"))
    script_text = unicodedata.normalize("NFKC", graphemes or text)
    phonemes = row.get("tts_phonemes", row.get("phonemes"))
    letters = [c for c in script_text if c.isalpha()]
    reasons = []
    if letters and sum("LATIN" not in unicodedata.name(c, "") for c in letters) / len(letters) > NON_LATIN_SHARE:
        reasons.append("non_latin_script")
    spoken = normalize_for_wer(text)
    placeholder_words = set(PLACEHOLDER.findall(spoken)) | set(PLACEHOLDER.findall(normalize_for_wer(hypothesis)))
    literal_words = set(PLACEHOLDER.findall(normalize_for_wer(graphemes or row.get("text", ""))))
    if (placeholder_words - literal_words
            or phonemes and PHONEME_PLACEHOLDER.search(phonemes.translate(str.maketrans("", "", "ˈˌ")))):
        reasons.append("tts_placeholder")
    if (not spoken or phonemes is not None and not any(c.isalpha() for c in phonemes)
            or row.get("duration_s") == 0):
        reasons.append("empty_speech")
    return reasons


def word_error(reference, hypothesis):
    from analysis.exp02.asr_align import operations

    before = normalize_for_wer(reference).split()
    after = normalize_for_wer(hypothesis).split()
    errors = sum(kind != "match" for kind, _, _ in operations(before, after))
    return dict(errors=errors, reference_words=len(before), wer=errors / max(1, len(before)))
