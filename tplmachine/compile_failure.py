"""Name why an SDK compile attempt failed from the retained logs.

The labels only describe the text the compiler/worker wrote; a label is a
pointer for the next repair, not a proof of the offending operation.
"""
import re

# Order matters: a cached failure re-read panic wraps an UnsupportedOpError, so it is named first.
_RULES = (
    ('cache_panic', r'InvalidTagEncoding|Failed to deserialize cached output'),
    ('memory_guard', r'compile memory budget exceeded'),
    ('memory_explosion', r'memory explosion'),
    ('axis_order', r'(?s)(?=.*\btags\b)(?=.*(write\.input\(\)\.shape|axis order|shape.*tags))'),
    ('verification', r'while verifying'),
    ('unsupported_op', r'UnsupportedOpError|failed to import dfg'),
)
UNCLASSIFIED = 'unclassified'


def classify(text):
    """All matching labels in priority order; ``['unclassified']`` when none match."""
    labels = [name for name, pattern in _RULES if re.search(pattern, text)]
    return labels or [UNCLASSIFIED]


def excerpt(text, label, limit=240):
    """First line that matched ``label``, trimmed; empty when the label has no line pattern."""
    pattern = dict(_RULES).get(label)
    for line in text.splitlines():
        if pattern and re.search(pattern, line):
            return line.strip()[:limit]
    return ''


def read_tail(path, size=65536):
    try:
        with open(path, 'rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell()-size))
            return stream.read().decode(errors='replace')
    except OSError:
        return ''
