"""Number-aware word alignment and projection onto B4's source-word slots."""
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import re
import unicodedata

from analysis.exp02.asr_wer import normalize_for_wer
from analysis.exp02.ood_asr import QUOTED


SMALL = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    range(20),
))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
    "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
    "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90,
    "hundredth": 100, "thousandth": 1000, "millionth": 10**6,
    "billionth": 10**9, "trillionth": 10**12,
}
SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
UNITS = set("""
meter meters metre metres centimeter centimeters centimetre centimetres millimeter millimeters
kilometer kilometers kilometre kilometres mile miles yard yards foot feet inch inches
ounce ounces pound pounds gram grams kilogram kilograms ton tons tonne tonnes
gallon gallons liter liters milliliter milliliters cup cups pint pints quart quarts
second seconds minute minutes hour hours day days week weeks month months year years
dollar dollars cent cents euro euros degree degrees fahrenheit celsius square cubic
gramme grammes byte bytes kilobyte kilobytes megabyte megabytes gigabyte gigabytes
bit bits kilobit kilobits megabit megabits gigabit gigabits
hectare hectares acre acres joule joules watt watts kilowatt kilowatts volt volts
unit units mph kph kmph mbps gbps kbps rpm
""".split())
UNIT_ALIASES = {"ft": "feet", "foot": "feet", "m": "meters", "meter": "meters", "metre": "meters",
                "metres": "meters", "km": "kilometers", "kilometer": "kilometers",
                "kilometre": "kilometers", "kilometres": "kilometers", "cm": "centimeters",
                "mm": "millimeters", "kg": "kilograms", "lb": "pounds", "lbs": "pounds",
                "oz": "ounces", "hr": "hours", "hrs": "hours", "min": "minutes", "sec": "seconds",
                "ml": "milliliters", "g": "grams", "mg": "milligrams", "l": "liters",
                "kb": "kilobytes", "mb": "megabytes", "gb": "gigabytes", "kph": "kmph"}
UNITS.update(UNIT_ALIASES, UNIT_ALIASES.values())
UNIT_NAMES = {unit: UNIT_ALIASES.get(unit, unit).removesuffix("s") for unit in UNITS}
UNIT_NAMES.update(inches="inch", gramme="gram", grammes="gram")
FUNCTION_FILLER = frozenset("""
a an the and or but nor if as than that whether while although though because so yet since
in on at by of to from for with without within into onto near over under above below between among
around across about against along before after during through until toward towards per upon off out
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself
it its itself they them their theirs themselves we us our ours ourselves who whom whose which what
this these those there here where when how some any all each every both such either neither
someone anyone everyone noone somebody anybody everybody nobody something anything everything nothing
am is are was were be been being have has had having do does did done can could may might must
shall should will would not no isnt arent wasnt werent havent hasnt hadnt dont doesnt didnt
cant couldnt mightnt mustnt shouldnt wont wouldnt im youre hes shes its were theyre ive youve
weve theyve ill youll hell shell well theyll id youd hed shed wed theyd
uh um hmm hm er ah oh uh-huh umm uhm ooh huh mm mmm uhuh erm
""".split())
FORMAT_INSTRUCTION = re.compile(
    r"(?:^|(?<=[.!?\n]))\s*(?:without (?:any )?commas\b|(?:markdown (?:bullets|lists?))\b"
    r"|(?:everything you write must|the (?:reply|response|answer) must)\s+parse as\b"
    r"|(?:write|put|use|format|include|give|respond|return|output|avoid)\b[^.!?\n]*?"
    r"\b(?:parse as|json|markdown|without (?:any )?commas|placeholders?|code fence|so that)\b)[^.!?\n]*",
    re.I,
)
LITERAL_INTRO = re.compile(
    r"\b(?:say|write|print|output|include|avoid|use|mention|repeat|begin|start|end|finish|letter|character|word|phrase)\b"
    r"[^.!?\n]*$", re.I,
)
CODE = re.compile(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*(?=\n|$)"
                  r"|(`+)(?!`)[^`\n]+?\2(?!`)|(?<!`)`{3,}[a-zA-Z][\w+-]*")
CODE_READINGS = {"json": {"jason"}, "req": {"rec", "wreck"}}
NUMBER_HOMOPHONES = {"won": "#:1", "ate": "#:8"}
DIGIT = re.compile(r"([+\-−]?)([$€£]?)(\d{1,3}(?:,\d{3})+|\d+)?(\.\d+)?(%|°|st|nd|rd|th)?$", re.I)
AFFIX = {"$": "dollar", "€": "euro", "£": "pound", "%": "percent", "°": "degree"}
SUFFIX = {
    "dollars": "dollar", "dollar": "dollar", "euros": "euro", "euro": "euro",
    "pounds": "pound", "pound": "pound", "rupees": "rupee", "rupee": "rupee",
    "percent": "percent",
}
CENTS = {"cent": ("dollar", "euro"), "cents": ("dollar", "euro"),
         "penny": ("pound",), "pence": ("pound",), "paisa": ("rupee",), "paise": ("rupee",)}
FRACTION = re.compile(r"(\d+)\s*/\s*([1-9]\d*)(?:rds?|ths?)?$", re.I)
RATIO = re.compile(r"(\d+):(\d+)$")
PLURAL_DIGIT = re.compile(r"([0-9])(?:['’]?s)$", re.I)
PLURAL_NUMBERS = {str(i): name + "s" for name, i in SMALL.items() if i < 10}
DENOMINATORS = {word: n for word, n in ORDINALS.items() if n >= 3}
DENOMINATORS.update(half=2, halves=2, quarter=4, quarters=4)
SYMBOLS = {"+": "plus", "-": "minus", "−": "minus", "±": "plus or minus", "×": "times",
           "÷": "divided by", "/": "slash", "*": "asterisk", "^": "caret", "=": "equals",
           "%": "percent", ">": "greater than", "<": "less than", "≤": "less than or equal to",
           "≥": "greater than or equal to", "≠": "not equal to", "&": "and", "@": "at",
           "$": "dollar", "€": "euro", "£": "pound"}
KEY_SYMBOLS = {symbol: SYMBOLS[symbol] for symbol in "*/&%+=@"} | {"#": "hash"}
SYMBOLS.update(KEY_SYMBOLS)
PRETTY = re.compile(r"^[\"“‘'([{]+|[\"”’')\]}.,;:!?]+$")
ALPHA = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*$", re.UNICODE)
DOTTED = re.compile(r"(?:[a-z]\.)+[a-z]?\.?$", re.I)
ACRONYM = re.compile(r"[A-Z]{2,}[s]?")
UNIT_ABBREVIATIONS = {"ml": "milliliters", "cm": "centimeters", "mm": "millimeters",
                      "km": "kilometers", "kg": "kilograms", "kbps": "kbps", "mbps": "mbps", "gbps": "gbps",
                      "mph": "mph", "kmph": "kmph", "kb": "kb", "mb": "mb", "gb": "gb"}
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
LEXEME = re.compile(r"(?i)(?:rs\.?(?=\d)|\d+:\d+|[$€£]?(?:\d+(?:,\d{3})*(?:\.\d+)?|(?<!\w)\.\d+)(?:%|°|st\b|nd\b|rd\b|th\b)?|[^\W\d_]+(?:['’][^\W\d_]+)*|\*+|[^\s])")
COMPOUNDS = {
    "allcaps": "all caps", "backtick": "back tick", "backticks": "back ticks",
    "ebook": "e book", "ebooks": "e books", "everyday": "every day", "homework": "home work",
    "hotdog": "hot dog", "hotdogs": "hot dogs", "lowercase": "lower case", "markdown": "mark down",
    "quarterof": "quarter of", "seastar": "sea star", "seastars": "sea stars", "uppercase": "upper case",
    "woodburning": "wood burning",
}
SPELLINGS = {
    "litre": "liter", "litres": "liters", "metre": "meter", "metres": "meters",
    "centimetre": "centimeter", "centimetres": "centimeters", "kilometre": "kilometer",
    "kilometres": "kilometers", "millimetre": "millimeter", "millimetres": "millimeters",
    "millilitre": "milliliter", "millilitres": "milliliters", "colour": "color",
    "colours": "colors", "favourite": "favorite", "favourites": "favorites",
    "centre": "center", "centres": "centers", "grey": "gray", "behaviour": "behavior",
    "neighbour": "neighbor", "neighbours": "neighbors", "honour": "honor",
    # A2r confusions, checked as spelling variants rather than ASR substitutions.
    "neighbouring": "neighboring", "centrepieces": "centerpieces",
    "theatre": "theater", "theatres": "theaters", "harbour": "harbor", "harbours": "harbors",
    "labour": "labor", "labours": "labors", "colouring": "coloring", "coloured": "colored",
    "catalogue": "catalog", "catalogues": "catalogs",
    "practise": "practice", "practises": "practices", "practising": "practicing", "practised": "practiced",
    "licence": "license", "licences": "licenses",
    # Common additional pairs from the same US/UK spelling families.
    "behaviours": "behaviors", "honours": "honors", "honoured": "honored", "honouring": "honoring",
    "flavour": "flavor", "flavours": "flavors", "flavoured": "flavored",
    "humour": "humor", "humours": "humors", "rumour": "rumor", "rumours": "rumors",
    "armour": "armor", "armoured": "armored", "odour": "odor", "odours": "odors",
    "defence": "defense", "defences": "defenses", "offence": "offense", "offences": "offenses",
    "travelled": "traveled", "travelling": "traveling", "traveller": "traveler", "travellers": "travelers",
    "cancelled": "canceled", "cancelling": "canceling", "labelled": "labeled", "labelling": "labeling",
    "modelled": "modeled", "modelling": "modeling", "jewellery": "jewelry", "aluminium": "aluminum",
    "manoeuvre": "maneuver", "manoeuvres": "maneuvers", "pyjamas": "pajamas",
    "analyse": "analyze", "analysed": "analyzed", "analysing": "analyzing",
    "paralyse": "paralyze", "paralysed": "paralyzed", "paralysing": "paralyzing", "paralyses": "paralyzes",
    "organisation": "organization", "organisations": "organizations", "organisational": "organizational",
    "realisation": "realization", "specialisation": "specialization",
    "capitalisation": "capitalization", "civilisation": "civilization",
}
SPELLINGS.update({
    root + uk: root + us
    for root in ("capital", "emphas", "organ", "summar", "normal", "optim", "real", "special",
                 "recogn", "apolog", "author", "custom", "memor", "priorit", "standard", "visual")
    for uk, us in (("ise", "ize"), ("ises", "izes"), ("ised", "ized"), ("ising", "izing"),
                   ("iser", "izer"), ("isers", "izers"))
})
SPELLING_FORMS = SPELLINGS.keys() | set(SPELLINGS.values())
SPELLING_INSTRUCTION = re.compile(
    r"\b(?:(?:(?:british|american|uk|us|canadian|australian|english)\s+)+(?:spellings?|orthography)"
    r"|(?:letter|character)[ -]counts?|(?:count|number)\s+of\s+(?:letters|characters)"
    r"|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)[ -]+(?:letters?|characters?)"
    r"|spell(?:ed|ing)?\s+(?:exactly|correctly|out|with|without|in))\b", re.I,
)
SYMBOL_LITERAL = re.compile(
    r"\b(?:(?:literal|symbol|glyph|character)(?:\s+for)?\s+"
    r"(?P<named>asterisk|slash|hash|ampersand|percent|per cent|plus|equals|at)\b"
    r"|(?:(?:literal|symbol|glyph|character)(?:\s+for)?|include|print|type|write|output)"
    r"\s+(?P<written>[*/#&%+=@]+)(?![\w*/#&%+=@]))", re.I,
)
SURFACE_PART = re.compile(r"[a-z]+|\*+|[/#&%+=@]", re.I)
SYMBOL_READINGS = {reading: {symbol, reading} for symbol, reading in KEY_SYMBOLS.items()}
SYMBOL_READINGS["and"].add("ampersand")
SYMBOL_READINGS["percent"].update(("per", "cent"))
MONTHS = set("january february march april may june july august september october november december".split())
NUMBER_PARTS = SMALL.keys() | TENS.keys() | ORDINALS.keys() | SCALES.keys() | {
    "a", "and", "hundred", "point", "oh", "minus", "negative", "positive", "plus", "slash", "per", "rs",
} | SUFFIX.keys() | CENTS.keys() | DENOMINATORS.keys() | {w + "s" for w in DENOMINATORS}
ORDINAL_BASES = {n: w for w, n in (SMALL | TENS | SCALES | {"hundred": 100}).items()}
KEY_CLASSES = ("value", "constraint_word", "unit_word", "content_noise", "function_filler")


@dataclass(frozen=True)
class Term:
    key: str
    start: int
    stop: int
    optional: bool = False


def under_thousand(words):
    if not words:
        return None
    base = 0
    if "hundred" in words:
        at = words.index("hundred")
        prefix = 1 if words[:at] == ["a"] else under_thousand(words[:at])
        if prefix is None or not 1 <= prefix <= 99:
            return None
        base = prefix * 100
        words = words[at + 1:]
        if not words:
            return base
        if words[0] == "and":
            words = words[1:]
    if len(words) == 1 and words[0] in SMALL.keys() | TENS.keys():
        return base + (SMALL | TENS)[words[0]]
    if len(words) == 2 and words[0] in TENS and SMALL.get(words[1], 0) in range(1, 10):
        return base + TENS[words[0]] + SMALL[words[1]]
    return None


def cardinal(words):
    total, start, previous = 0, 0, float("inf")
    for i, word in enumerate(words):
        if word not in SCALES:
            continue
        scale = SCALES[word]
        part = 1 if words[start:i] == ["a"] else under_thousand(words[start:i])
        if not part or scale >= previous:
            return None
        total += part * scale
        previous, start = scale, i + 1
    if total and start == len(words):
        return total
    if total and words[start] == "and":
        start += 1
    part = under_thousand(words[start:])
    return None if part is None else total + part


def numeric_key(value, kind=""):
    value = format(value, "f") if isinstance(value, Decimal) else str(value)
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return f"#{kind}:{'0' if value == '-0' else value}"


def written_number(word):
    if match := FRACTION.fullmatch(word):
        return numeric_key(Fraction(*map(int, match.groups())), "fraction")
    if match := RATIO.fullmatch(word):
        return numeric_key(":".join(str(int(part)) for part in match.groups()), "ratio")
    if match := PLURAL_DIGIT.fullmatch(word):
        return numeric_key(int(match[1]))
    match = DIGIT.fullmatch(word)
    if not match:
        return None
    sign, prefix, whole, decimal, post = match.groups()
    if not (whole or decimal):
        return None
    kind = AFFIX.get(prefix or post, "ordinal" if post else "")
    value = Decimal(("-" if sign in {"-", "−"} else "") + (whole or "0").replace(",", "") + (decimal or ""))
    return numeric_key(value, kind)


def spoken_quantity(words, *, article=False):
    if not words:
        return None
    if article and words == ["a"]:
        return 1
    if len(words) == 1 and words[0].startswith("#:"):
        return Decimal(words[0][2:])
    if len(words) > 1 and words[-1] in SCALES and (words[0].startswith("#:") or "point" in words):
        base = spoken_quantity(words[:-1], article=True)
        if base is not None:
            return base * SCALES[words[-1]]
    if "point" not in words:
        return cardinal(words)
    point = words.index("point")
    whole = cardinal(words[:point]) if point else 0
    digits = [0 if w == "oh" else SMALL.get(w, 10) for w in words[point + 1:]]
    if whole is not None and digits and all(d < 10 for d in digits):
        return Decimal(f"{whole}." + "".join(map(str, digits)))
    return None


def number_key(parts, pound_currency):
    if len(parts) == 1 and parts[0].startswith("#"):
        return parts[0]
    sign = -1 if parts[0] in {"minus", "negative"} else 1
    if sign == -1 or parts[0] in {"plus", "positive"}:
        parts = parts[1:]
    if not parts:
        return None
    if len(parts) == 2 and parts[-1] in SCALES and re.fullmatch(r"#(?:dollar|euro|pound|rupee):.+", parts[0]):
        kind, value = parts[0][1:].split(":")
        return numeric_key(Decimal(value) * SCALES[parts[-1]], kind)
    # Currency can include a minor unit, with or without the conjunction.
    if parts[-1] in CENTS:
        currencies = CENTS[parts[-1]]
        body = parts[:-1]
        split = next((i for i, word in enumerate(body) if SUFFIX.get(word) in currencies), None)
        currency = currencies[0] if split is None else SUFFIX[body[split]]
        major = 0 if split is None else spoken_quantity(body[:split], article=True)
        minor_words = body if split is None else body[split + 1:]
        if minor_words[:1] == ["and"]:
            minor_words = minor_words[1:]
        minor = spoken_quantity(minor_words, article=True)
        if major is not None and minor is not None and 0 <= minor < 100 and int(minor) == minor:
            return numeric_key(sign * (Decimal(major) + Decimal(minor) / 100), currency)
    currency = SUFFIX.get(parts[-1])
    if (currency and (currency != "pound" or pound_currency)) or parts[0] == "rs":
        kind = currency or "rupee"
        number = spoken_quantity(parts[1:] if parts[0] == "rs" else parts[:-1], article=True)
        if number is not None:
            return numeric_key(sign * number, kind)
    if "slash" in parts:
        slash = parts.index("slash")
        numerator, denominator = spoken_quantity(parts[:slash]), spoken_quantity(parts[slash + 1:])
        if (numerator is not None and denominator is not None and denominator > 0
                and int(numerator) == numerator and int(denominator) == denominator):
            return numeric_key(Fraction(sign * int(numerator), int(denominator)), "fraction")
    last = parts[-1]
    if len(parts) > 1 and (denominator := DENOMINATORS.get(last, DENOMINATORS.get(last.removesuffix("s")))):
        numerator = spoken_quantity(parts[:-1], article=True)
        if numerator is not None and int(numerator) == numerator:
            return numeric_key(Fraction(sign * int(numerator), denominator), "fraction")
    if last in ORDINALS:
        number = cardinal(parts[:-1] + [ORDINAL_BASES[ORDINALS[last]]])
        if number is not None:
            return numeric_key(sign * number, "ordinal")
    number = spoken_quantity(parts)
    if number is not None:
        return numeric_key(sign * number)
    return None


def numeric_aliases(word, key):
    """Alternative readings licensed by the written quantity."""
    if fraction := FRACTION.fullmatch(word):
        numerator, denominator = map(normalize_for_wer, fraction.groups())
        aliases = [(numerator, denominator), (numerator, "over", denominator)]
        if suffix := re.search(r"[a-z]+$", word, re.I):
            aliases.append((numerator, "slash", denominator, *suffix[0].lower()))
            aliases.append((numerator, "slash", denominator, suffix[0].lower()))
        return {tuple(" ".join(parts).split()): key for parts in aliases}
    if ratio := RATIO.fullmatch(word):
        left, right = map(normalize_for_wer, ratio.groups())
        return {tuple(phrase.split()): key for phrase in (f"{left} {right}", f"{left} to {right}")}
    if key.startswith("#ordinal:"):
        return {tuple(normalize_for_wer(word).split()): key}
    if plural := PLURAL_DIGIT.fullmatch(word):
        return {(PLURAL_NUMBERS[plural[1]],): key}
    digits = word.lstrip("+−-")
    if not key.startswith("#:") or not digits.isdigit():
        return {}
    aliases = [normalize_for_wer(word)]
    if len(digits) == 4 and digits[0] != "0" and int(digits[2:]):
        first = normalize_for_wer(word[:-2])
        last = normalize_for_wer(digits[2:])
        if digits[2] == "0":
            last = "oh " + last
        aliases.append(f"{first} {last}")
    return {tuple(alias.split()): key for alias in aliases}


def lexical_terms(words, code_slots=(), literal_slots=(), *, ampersand=False):
    """Expand written forms while retaining each term's source-word slot."""
    result, acronyms, number_aliases = [], set(), {}
    for i, raw in enumerate(words):
        core = PRETTY.sub("", unicodedata.normalize("NFKC", raw).replace("`", ""))
        if core.startswith("$") and core.endswith("$") and len(core) > 2:
            core = core.strip("$")
        if key := written_number(core):
            result.extend(number_terms(key, i))
            number_aliases.update(numeric_aliases(core, key))
            continue
        if DOTTED.fullmatch(core) or ACRONYM.fullmatch(core):
            core = core.replace(".", "").lower()
            acronyms.add(core)
        core = re.sub(r"(?<=\d)[xX×](?=\d)", " x ", core)
        compact_math = bool(re.search(r"\d[-−+*/^=<>]\d", core))
        between_numbers = 0 < i < len(words) - 1 and all(re.search(r"\d", words[j]) for j in (i - 1, i + 1))
        for match in LEXEME.finditer(core):
            part = match[0]
            prev = core[match.start() - 1:match.start()] if match.start() else ""
            if part in {"-", "−", "+"} and not prev and core[match.end():match.end() + 1].isdigit():
                result.append(Term("positive" if part == "+" else "negative", i, i + 1))
                continue
            if part in {"-", "−", "+"} and compact_math:
                # A compact subtraction operator is independent of the second number's sign.
                part = "operator:minus" if part in {"-", "−"} else "operator:plus"
            if part.startswith("operator:"):
                result.append(Term(part, i, i + 1))
                continue
            is_operator = compact_math or core == part and between_numbers
            if part in {"<", ">"} and not is_operator:
                continue
            if part.startswith("*") or part == "/" and len(core) > 1 and not is_operator:
                reading = "asterisk" if part.startswith("*") else "slash"
                result.append(Term(reading, i, i + 1, optional=i not in literal_slots and not is_operator))
                continue
            if part in {"-", "–", "—"}:
                continue
            normal = written_number(part)
            if normal:
                result.extend(number_terms(normal, i))
                continue
            elif part.lower().rstrip(".") == "rs":
                keys = ["rs"]
            else:
                if i in code_slots and part.isascii() and part.isalpha() and 2 <= len(part) <= 8:
                    acronyms.add(part.lower())
                spoken = "and" if ampersand and part.lower() == "ampersand" else SYMBOLS.get(
                    part, COMPOUNDS.get(part.lower()))
                keys = (spoken or normalize_for_wer(CAMEL.sub(" ", part))).split()
            result.extend(Term(SPELLINGS.get(key, key), i, i + 1) for key in keys)
    return result, acronyms, number_aliases


def number_terms(key, slot):
    if key.startswith("#degree:"):
        return [Term("#:" + key.split(":")[1], slot, slot + 1), Term("degree", slot, slot + 1)]
    return [Term(key, slot, slot + 1)]


def terms(tokens, acronyms, aliases, operators, phrases, pound_currency):
    merged = []
    for token in tokens:
        phrase = (merged[-1].key, token.key) if merged else ()
        if phrase in phrases:
            merged[-1] = Term(phrases[phrase], merged[-1].start, token.stop)
        else:
            merged.append(token)
    tokens = merged
    result = []
    cores = [token.key for token in tokens]
    alias_parts = {word for alias in aliases for word in alias}
    i = 0
    while i < len(cores):
        core = cores[i]
        if core.startswith("operator:") or result and result[-1].key.startswith("#") and core in operators:
            result.append(Term(core.removeprefix("operator:"), tokens[i].start, tokens[i].stop))
            i += 1
            continue
        # Only join letter sequences when a written acronym on either side licenses them.
        for end in range(min(i + 8, len(cores)), i, -1):
            letters = cores[i:end]
            joined = "".join(letters)
            if joined in acronyms and all(w.isalpha() for w in letters):
                result.append(Term(UNIT_ABBREVIATIONS.get(joined, joined), tokens[i].start, tokens[end - 1].stop))
                i = end
                break
        else:
            bound = i
            while bound < min(len(cores), i + 24):
                word = cores[bound]
                if word not in NUMBER_PARTS and word not in alias_parts and not word.startswith("#"):
                    break
                bound += 1
            for end in range(bound, i, -1):
                parts = cores[i:end]
                # Apply the same written-number expansions used by WER, then
                # recognize other valid spoken readings of the same quantity.
                key = aliases.get(tuple(parts)) or number_key(parts, pound_currency)
                if key:
                    result.append(Term(key, tokens[i].start, tokens[end - 1].stop))
                    i = end
                    break
            else:
                result.append(tokens[i])
                i += 1
    return result


def normalize_dates(tokens):
    result = []
    for token in tokens:
        match = re.fullmatch(r"#(?:ordinal)?:(\d{1,4})", token.key)
        has_article = bool(result and result[-1].key == "the")
        month = len(result) - 1 - has_article
        if (match and month >= 0 and result[month].key in MONTHS
                and (1 <= int(match[1]) <= 31 or 1000 <= int(match[1]) <= 2999)):
            key = numeric_key(f"{result[month].key}:{int(match[1])}", "date")
            token = Term(key, result[month].start, token.stop)
            del result[month:]
        elif token.key in MONTHS:
            day = len(result) - 1 - bool(result and result[-1].key == "of")
            if day >= 0 and (match := re.fullmatch(r"#(?:ordinal)?:(\d{1,2})", result[day].key)) and 1 <= int(match[1]) <= 31:
                key = numeric_key(f"{token.key}:{int(match[1])}", "date")
                token = Term(key, result[day].start, token.stop)
                del result[day:]
        result.append(token)
    return result


def normalize_dimensions(tokens):
    return [Term("times", token.start, token.stop)
            if token.key == "x" and 0 < i < len(tokens) - 1
            and all(tokens[j].key.startswith("#:") for j in (i - 1, i + 1)) else token
            for i, token in enumerate(tokens)]


def operations(before, after, *, optional_before=(), optional_after=()):
    """Levenshtein path in source order, breaking distance ties by matches."""
    n, m = len(before), len(after)
    step = min(n, m) + 1
    delete = [0 if i in optional_before else step for i in range(n)]
    insert = [0 if j in optional_after else step for j in range(m)]
    # Optional written marks may match their spoken reading or disappear.
    # They cannot absorb an unrelated substitution.
    cannot_substitute = 2 * step + 1

    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        dist[i][m] = dist[i + 1][m] + delete[i]
    for j in range(m - 1, -1, -1):
        dist[n][j] = dist[n][j + 1] + insert[j]
    for i in range(n - 1, -1, -1):
        delete_cost = delete[i]
        old = before[i]
        for j in range(m - 1, -1, -1):
            diagonal = -1 if old == after[j] else step if delete_cost and insert[j] else cannot_substitute
            dist[i][j] = min(dist[i + 1][j] + delete_cost, dist[i][j + 1] + insert[j],
                             dist[i + 1][j + 1] + diagonal)
    i = j = 0
    path = []
    while i < n or j < m:
        if (i < n and j < m and dist[i][j] == dist[i + 1][j + 1]
                + (-1 if before[i] == after[j] else step if delete[i] and insert[j] else cannot_substitute)):
            path.append(("match" if before[i] == after[j] else "substitution", i, j))
            i += 1
            j += 1
        elif i < n and dist[i][j] == delete[i] + dist[i + 1][j]:
            if delete[i]:
                path.append(("deletion", i, j))
            i += 1
        else:
            if insert[j]:
                path.append(("insertion", i, j))
            j += 1
    return path


def slot_edits(before, after, slots, before_keys, after_keys):
    """Return B4-style surface edits. A leading insertion uses the first slot before its word."""
    edits = []
    consumed = 0
    for i, old in enumerate(before):
        attached = []
        while consumed < len(after) and slots[consumed] == i:
            attached.append(consumed)
            consumed += 1
        if not attached:
            edits.append(dict(kind="deletion", word=i + 1, before=old, after=""))
            continue
        primary = next((j for j in attached if old == after[j]), None)
        if primary is None:
            primary = next((j for j in attached if before_keys[i] & after_keys[j]), attached[0])
        for j in attached:
            if j != primary:
                position = "before" if j < primary else "after"
                edits.append(dict(kind="insertion", word=i + 1, before="", after=after[j], position=position))
            elif old != after[j]:
                edit = dict(kind="substitution", word=i + 1, before=old, after=after[j])
                if before_keys[i] & after_keys[j]:
                    edit["normalization"] = True
                edits.append(edit)
    if not before:
        edits = [dict(kind="insertion", word=1, before="", after=w, position="before") for w in after]
    return edits


def apply_edits(text, edits):
    """Apply B4 edits in whitespace-word slots, preserving the emitted word surfaces."""
    words = text.split()
    before = [[] for _ in range(max(1, len(words)))]
    after = [[] for _ in before]
    for edit in edits:
        i = edit["word"] - 1
        if edit["kind"] == "insertion":
            (before if edit.get("position") == "before" else after)[i].append(edit["after"])
        else:
            if words[i] != edit["before"]:
                raise ValueError(f"Source word does not match edit {edit}")
            words[i] = edit["after"]
    return " ".join(w for i in range(len(before))
                    for w in (*before[i], *words[i:i + 1], *after[i]) if w)


def word_keys(tokens, size):
    out = [set() for _ in range(size)]
    for token in tokens:
        for i in range(token.start, token.stop):
            out[i].add(token.key)
    return out


def constraint_ranges(text, constraints):
    ranges = [m.span() for m in FORMAT_INSTRUCTION.finditer(text)]
    for constraint in constraints:
        literal = constraint.get("text", "")
        if literal and (start := text.find(literal)) >= 0:
            ranges.append((start, start + len(literal)))
    quotes = [m.span() for m in QUOTED.finditer(text)
              if any(a <= m.start() and m.end() <= b for a, b in ranges)
              or LITERAL_INTRO.search(text, 0, m.start())]
    return ranges, quotes


def overlaps(start, stop, ranges):
    return any(start < b and stop > a for a, b in ranges)


def explicit_literals(text):
    spelling = [match.span() for match in SPELLING_INSTRUCTION.finditer(text)]
    spelling_clauses = [clause.span() for clause in re.finditer(r"[^.!?\n]+", text)
                       if overlaps(*clause.span(), spelling)]
    symbols = [match.span("named" if match["named"] else "written") for match in SYMBOL_LITERAL.finditer(text)]
    return spelling + symbols, spelling_clauses + symbols


def equivalent_surfaces(chunk, key):
    """Keep written spellings and symbols available after term normalization."""
    parts = SURFACE_PART.findall(chunk.casefold())
    if key in SPELLING_FORMS:
        return tuple(part for part in parts if SPELLINGS.get(part, part) == key)
    if key.startswith("#"):
        kind = key.split(":", 1)[0]
        reading = {"#percent": "percent", "#fraction": "slash"}.get(kind, "plus")
    else:
        reading = key
    forms = SYMBOL_READINGS.get(reading, ())
    return tuple(part for part in parts if part in forms or part.startswith("*") and reading == "asterisk")


def unit_position(source, i, words):
    """Use measurement vocabulary and attachment to the source quantity or rate."""
    if source[i].key not in UNITS or not i:
        return False
    previous = source[i - 1]
    if previous.key.startswith("#") or previous.key in {"per", "slash"}:
        return True
    if previous.start == source[i].start and "/" in words[previous.start][0]:
        return True
    return i >= 2 and previous.key in {"square", "cubic", "fluid", "degree", "degrees"} and (
        source[i - 2].key.startswith("#") or source[i - 2].key == "per")


def source_class(source, i, words, ranges, quotes, code_slots):
    token = source[i]
    start, stop = words[token.start].start(), words[token.stop - 1].end()
    if token.key.startswith("#"):
        return "value"
    if overlaps(start, stop, quotes):
        return "constraint_word"
    if unit_position(source, i, words):
        return "unit_word"
    if token.key in FUNCTION_FILLER and token.start not in code_slots:
        return "function_filler"
    return "constraint_word" if overlaps(start, stop, ranges) else "content_noise"


def key_check(path, source, target, words, after, ranges, quotes, code, literals, classes):
    keys, noise = [], []
    last = words[-1].end() if words else 0
    for kind, i, j in path:
        new = "" if kind == "deletion" else target[j].key
        if kind == "match":
            token = source[i]
            start, stop = words[token.start].start(), words[token.stop - 1].end()
            if overlaps(start, stop, literals):
                old_text = " ".join(w[0] for w in words[token.start:token.stop])
                new_text = " ".join(after[target[j].start:target[j].stop])
                if equivalent_surfaces(old_text, new) != equivalent_surfaces(new_text, new):
                    change = dict(start=start, stop=stop, before=old_text, after=new_text,
                                  key_class="constraint_word", flag="key_garbled")
                    if change not in keys:
                        keys.append(change)
            continue
        if kind == "insertion":
            left = words[source[i - 1].stop - 1] if i else None
            right = words[source[i].start] if i < len(source) else None
            start = left.end() if left else 0
            stop = right.start() if right else last
            if left is right and right is not None:
                start = stop
            # The right-hand word includes the opening quote even when the
            # transcript inserts a word just before the first literal word.
            quoted = right is not None and overlaps(start, right.end(), quotes)
            in_constraint = any(a < start <= stop < b for a, b in ranges)
            old = ""
            if quoted or in_constraint and new not in FUNCTION_FILLER:
                key_class = "constraint_word"
            else:
                key_class = "function_filler" if new in FUNCTION_FILLER else "content_noise"
        else:
            token = source[i]
            start, stop = words[token.start].start(), words[token.stop - 1].end()
            old = token.key
            if new in CODE_READINGS.get(old, ()) and overlaps(start, stop, code):
                continue
            # The decoder can fuse the article with the first syllable of the
            # spoken code-fence label and emit the last syllable separately.
            if old == "json" and new == "on" and j and target[j - 1].key == "ajac" and overlaps(start, stop, code):
                continue
            key_class = classes[i]

        adjacent_value = any(0 <= k < len(source) and classes[k] == "value" for k in (i - 1, i))
        if (new.startswith("#") and key_class != "function_filler" and new != NUMBER_HOMOPHONES.get(old)
                and (old or 0 < i < len(source) or adjacent_value or key_class == "constraint_word")):
            key_class = "value"
        if key_class == "unit_word" and UNIT_NAMES[old] == UNIT_NAMES.get(new):
            continue

        change = dict(start=start, stop=stop, before=old, after=new, key_class=key_class)
        if key_class in {"content_noise", "function_filler"}:
            noise.append(change)
        else:
            keys.append(dict(change, flag="key_changed" if key_class == "value" and new.startswith("#") else "key_garbled"))
    return keys, noise


def align(text, transcript, constraints=()):
    """Score normalized words and project the exact transcript surfaces onto source slots."""
    words = list(re.finditer(r"\S+", text))
    before, after = [word[0] for word in words], transcript.split()
    code = [match.span() for match in CODE.finditer(text)]
    explicit, spelling_and_symbol_literals = explicit_literals(text)
    literals = [*code, *spelling_and_symbol_literals, *(m.span() for m in QUOTED.finditer(text))]
    code_slots = {i for i, word in enumerate(words) if overlaps(*word.span(), code)}
    literal_slots = {i for i, word in enumerate(words) if overlaps(*word.span(), literals)}
    ampersand = "&" in text or "&" in transcript
    source_tokens, source_acronyms, source_numbers = lexical_terms(
        before, code_slots, literal_slots, ampersand=ampersand)
    target_tokens, target_acronyms, target_numbers = lexical_terms(after, ampersand=ampersand)
    slash_units = {part for raw in before + after if "/" in raw
                   for part in re.findall(r"[a-z]+", raw.lower()) if part in UNIT_ALIASES and len(part) >= 2}
    acronyms = source_acronyms | target_acronyms | UNIT_ABBREVIATIONS.keys() | slash_units
    aliases = source_numbers | target_numbers
    keys = {w.key for w in source_tokens + target_tokens}
    operators = {symbol for symbol in ("plus", "minus") if f"operator:{symbol}" in keys}
    pound_currency = any(key.startswith("#pound:") for key in keys)
    phrases = {("r", "s"): "rs", ("per", "cent"): "percent"}
    for prefix in ("some", "any", "every", "no"):
        if prefix + "one" in keys:
            phrases[prefix, "one"] = prefix + "one"
    source = normalize_dates(terms(source_tokens, acronyms, aliases, operators, phrases, pound_currency))
    target = normalize_dates(terms(target_tokens, acronyms, aliases, operators, phrases, pound_currency))
    source, target = normalize_dimensions(source), normalize_dimensions(target)
    path = operations([w.key for w in source], [w.key for w in target],
                      optional_before={i for i, term in enumerate(source) if term.optional},
                      optional_after={i for i, term in enumerate(target) if term.optional})
    locations = [None] * len(after)
    for kind, i, j in path:
        if kind == "deletion":
            continue
        token = target[j]
        if kind == "insertion":
            start = stop = source[i - 1].stop - 1 if i else 0
        else:
            start, stop = source[i].start, source[i].stop - 1
        for k in range(token.start, token.stop):
            if locations[k] is None:
                locations[k] = min(start + k - token.start, stop)
    slot = 0
    for j, loc in enumerate(locations):
        slot = max(slot, loc if loc is not None else slot)
        locations[j] = slot
    errors = sum(kind != "match" for kind, _, _ in path)
    ranges, quotes = constraint_ranges(text, constraints)
    key_literals = [*quotes, *explicit]
    classes = [source_class(source, i, words, ranges, key_literals, code_slots) for i in range(len(source))]
    changes, non_key_spans = key_check(path, source, target, words, after, ranges, quotes, code, literals, classes)
    reference_words = sum(kind != "insertion" for kind, _, _ in path)
    protected = {slot for token, key_class in zip(source, classes) if key_class not in {"content_noise", "function_filler"}
                 for slot in range(token.start, token.stop)}
    edits = slot_edits(before, after, locations, word_keys(source, len(before)), word_keys(target, len(after)))
    return dict(
        edits=edits, align=[i + 1 for i in locations], errors=errors, reference_words=reference_words,
        wer=errors / max(1, reference_words), protected_share=len(protected) / max(1, len(words)),
        key_changed=any(c["flag"] == "key_changed" for c in changes),
        key_garbled=any(c["flag"] == "key_garbled" for c in changes), key_spans=changes, non_key_spans=non_key_spans,
        substitutions=[[source[i].key, target[j].key] for kind, i, j in path if kind == "substitution"],
    )
