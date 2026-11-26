"""Prétraitement minimal des textes pour l'entraînement et l'inférence."""

import re
import unicodedata

# Stop-words grammaticaux français : on conserve volontairement les négations
# et intensificateurs ("ne", "pas", "plus", "sans", "très", "aucun", etc.)
# car ils sont déterminants pour la polarité des avis clients.
FRENCH_STOPWORDS = frozenset({
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l",
    "et", "ou", "a", "au", "aux", "en", "dans", "sur", "pour", "par", "avec",
    "ce", "cet", "cette", "ces", "mon", "ma", "mes", "son", "sa", "ses",
    "votre", "vos", "notre", "nos", "leur", "leurs",
    "est", "sont", "suis", "es", "sommes", "etes", "ont", "ai", "as", "avons", "avez",
    "ete", "etre", "avoir",
    "c", "j", "s", "m", "t", "qu", "qui", "que", "quoi", "dont",
    "il", "elle", "ils", "elles", "on", "nous", "vous", "je", "tu", "se", "y",
})


def _strip_accents(text: str) -> str:
    """Normalise les caractères accentués vers leur forme ASCII sans accent."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def clean_text(text: str) -> str:
    """Nettoie un texte en minuscules (sans accents) en supprimant ponctuation et stop-words."""
    lowered = _strip_accents(text.lower())
    normalized = re.sub(r"[^a-z0-9\s]", " ", lowered)
    tokens = [
        tok for tok in normalized.split()
        if tok not in FRENCH_STOPWORDS and len(tok) > 1
    ]
    return " ".join(tokens)
