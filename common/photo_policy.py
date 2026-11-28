"""Reject explicit undressing and sexual manipulation requests in the private studio."""
import re
import unicodedata


RESTRICTED = re.compile(
    r"\b(?:undress(?:ed|ing)?|deepnude|nudify|nude|naked|porn(?:ographic)?|revenge porn)\b"
    r"|\b(?:remove|strip|take off)\s+(?:(?:her|his|their|all|the)\s+){0,3}(?:clothes|clothing|underwear)\b"
    r"|(?:להפשיט|תפשיט|הפשט אותה|הפשט אותו|בעירום|פורנוגרפי|הסר את כל הבגדים|תוריד לה את הבגדים)",
    re.IGNORECASE,
)


def validate_edit_intent(prompt):
    text = unicodedata.normalize("NFKC", prompt)
    if RESTRICTED.search(text):
        raise ValueError("הסטודיו אינו מיועד לעריכות אינטימיות או להפשׁטה של מצולמים.")
