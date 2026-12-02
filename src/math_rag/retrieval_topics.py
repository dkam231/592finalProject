"""Infer broad math topics from question text and ProofWiki metadata."""
import re

TOPIC_VERSION = "math-topics-v1"
_MARKERS = {
    "geometry": r"triangles?|circles?|angles?|polygons?|rectangles?|trapezoids?|"
                r"parallel lines?|perpendicular|collinear|diameters?|radius|radii|hypotenuse|"
                r"pythagorean|cubes?|pyramids?|ellipses?|hyperbolas?|vertices|geometry",
    "trigonometry": r"trigonometr\w*|sines?|cosines?|tangents?|radians?|sin|cos|tan|"
                    r"(?:polar|spherical) coordinates?",
    "linear_algebra": r"linear algebra|matri(?:x|ces)|determinants?|[bv]?pmatrix|[bv]matrix|"
                      r"vectors?|dot product|eigen\w*",
    "algebra": r"polynomials?|quadratic|equations?|factori[sz]ation|factor the|graphs? of|"
               r"functions?|inequalit(?:y|ies)|algebra\w*|logarithms?|log|exponents?|"
               r"constant term|complex numbers?|imaginary numbers?",
    "number_theory": r"divisib\w*|divisors?|prime(?:s| factors?| numbers?)?|gcd|lcm|"
                      r"remainders?|modulo|pmod|modular|congruen\w*|diophantine|"
                      r"greatest common factor|least common multiple|multiples? of|"
                      r"perfect squares?|square numbers?|units digit|number theory",
    "counting": r"permutations?|combinations?|combinator\w*|binomial coefficients?|"
                r"pigeonhole|(?:how many|number of) (?:possible )?ways|arrangements?|"
                r"distinct digits?|binom|dbinom|tbinom",
    "probability": r"probabilit(?:y|ies)|expected value|randomly|random variables?|odds|"
                    r"(?:fair|six-sided) (?:die|dice|coins?)",
    "sequences": r"sequences?|progressions?|fibonacci|recur(?:sion|rence)|series|triangular numbers?",
    "calculus": r"derivatives?|differentiation|integrals?|integration|limits?|calculus",
    "arithmetic": r"arithmetic|addition|subtraction|multiplication|decimals?|percent(?:ages?)?|"
                  r"common fractions?|lowest terms|reciprocals?|base (?:\d+|two|ten)",
}
_TOPICS = {topic: re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE) for topic, pattern in _MARKERS.items()}
_CATEGORIES = re.compile(r"\nCATEGORIES: ([^\n]*)", re.IGNORECASE)
_SYMBOLIC = re.compile(r"\b[a-z]\s*\^|\b[fgh]\s*\(", re.IGNORECASE)
_NUMERIC = re.compile(r"\b\d+\s*[+−-]\s*\d+\b|\\d?frac\{\d+\}\{\d+\}|\d\s*\\?%")


def math_topics(text):
    """Return every detected topic, or an empty list for ambiguous text."""
    return [topic for topic, pattern in _TOPICS.items() if pattern.search(text)]


def question_topics(question):
    """Use explicit topic cues first and fall back to distinctive math notation."""
    topics = math_topics(question)
    if topics:
        return topics
    if _SYMBOLIC.search(question):
        return ["algebra"]
    if _NUMERIC.search(question):
        return ["arithmetic"]
    return []


def passage_topics(document):
    """Read title and categories from either ProofWiki index layout."""
    categories = document.get("categories")
    if categories is None:
        header = _CATEGORIES.search(document["text"]) if document["text"].startswith("TITLE: ") else None
        categories = header[1] if header else ""
    if not isinstance(categories, str):
        categories = " ".join(map(str, categories))
    title = document.get("title") or ""
    return math_topics(f"{title}\n{categories}")
