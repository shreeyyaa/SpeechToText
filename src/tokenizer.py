"""Character-level tokenizer for CTC, written from scratch.

Vocabulary layout (English default, 29 tokens):
    0: <blank>   (CTC blank - never a real character)
    1: ' '       (space = word boundary)
    2: "'"
    3..28: a..z

CTC rules implemented here:
  * Encoding a transcript gives plain character ids (no blanks). Repeated
    letters stay repeated ("hello" -> h e l l o); CTC itself learns to put a
    blank between the two l's.
  * CTC decoding = merge consecutive identical ids, THEN remove blanks:
        h h e l l <b> l o o  -> "hello"   (blank separates the two l's)
        h e l l o            -> "helo"    (no blank: l l merges into one l)
  * Repeated / leading / trailing spaces in the output are cleaned up.

For Hindi / Marathi later: CharTokenizer.from_texts(transcripts) builds a
vocabulary from the training text (e.g. Devanagari) with the same API.
"""

import json
from pathlib import Path

BLANK = "<blank>"
ENGLISH_CHARS = " '" + "abcdefghijklmnopqrstuvwxyz"


def _to_list(ids):
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


class CharTokenizer:
    blank_id = 0

    def __init__(self, chars):
        chars = list(chars)
        if any(len(c) != 1 for c in chars):
            raise ValueError("every vocabulary entry must be a single character")
        if len(set(chars)) != len(chars):
            raise ValueError("duplicate characters in vocabulary")
        if " " not in chars:
            raise ValueError("vocabulary must contain the space character")
        self.id_to_char = [BLANK] + chars
        self.char_to_id = {c: i for i, c in enumerate(self.id_to_char) if i != 0}
        self.space_id = self.char_to_id[" "]

    # ---- construction -----------------------------------------------------
    @classmethod
    def english(cls):
        return cls(ENGLISH_CHARS)

    @classmethod
    def from_texts(cls, texts):
        """Build a vocabulary from transcripts (space first, then sorted)."""
        chars = set()
        for t in texts:
            chars.update(t)
        chars.discard(" ")
        return cls([" "] + sorted(chars))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"type": "char_ctc", "blank": BLANK, "blank_id": 0,
                                    "chars": self.id_to_char[1:]},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "char_ctc" or data.get("blank_id") != 0:
            raise ValueError(f"{path} is not a char_ctc vocabulary")
        return cls(data["chars"])

    # ---- basics -----------------------------------------------------------
    @property
    def vocab_size(self):
        return len(self.id_to_char)

    def __len__(self):
        return self.vocab_size

    def encode(self, text, unknown="error"):
        """Text -> list of ids (no blanks). Whitespace runs become one space.

        unknown="error" raises on characters outside the vocabulary,
        unknown="skip" drops them.
        """
        text = " ".join(text.split())
        ids, bad = [], set()
        for c in text:
            i = self.char_to_id.get(c)
            if i is None:
                bad.add(c)
            else:
                ids.append(i)
        if bad and unknown == "error":
            raise ValueError(f"characters not in vocabulary: {sorted(bad)!r}")
        if unknown == "skip":                      # dropping chars may leave double spaces
            return self.encode(self.decode(ids))
        return ids

    def decode(self, ids):
        """Ids -> text, no CTC merging (for targets). Blanks are skipped."""
        return "".join(self.id_to_char[i] for i in _to_list(ids) if i != self.blank_id)

    # ---- CTC --------------------------------------------------------------
    def ctc_collapse(self, ids):
        """Merge consecutive duplicates, then drop blanks."""
        out, prev = [], None
        for i in _to_list(ids):
            if i != prev and i != self.blank_id:
                out.append(i)
            prev = i
        return out

    def ctc_decode(self, ids):
        """Frame-level ids (e.g. argmax per frame) -> clean text."""
        return " ".join(self.decode(self.ctc_collapse(ids)).split())

    def greedy_decode(self, log_probs, lengths=None):
        """Best-path decoding of a batch.

        log_probs: (B, T, V) tensor (any scores; argmax is taken).
        lengths:   (B,) valid frames per item; frames beyond are ignored.
        """
        best = log_probs.argmax(dim=-1).cpu()
        if lengths is None:
            lengths = [best.size(1)] * best.size(0)
        return [self.ctc_decode(best[b, :int(n)]) for b, n in enumerate(_to_list(lengths))]

    @staticmethod
    def min_ctc_frames(ids):
        """Fewest output frames CTC needs for this target: one per label plus
        one blank between every pair of identical neighbours."""
        ids = _to_list(ids)
        return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
