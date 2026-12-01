"""Word and character error rates, implemented from scratch.

WER = (substitutions + deletions + insertions) / number of reference words
CER = the same over characters (spaces included, as in most ASR papers)

Rates are corpus-level: total edits / total reference length over all
utterances (not an average of per-utterance rates).
"""


def edit_distance(ref, hyp):
    """Levenshtein distance between two sequences (strings or lists)."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref                    # keep the inner row short
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1,          # deletion
                         cur[j - 1] + 1,       # insertion
                         prev[j - 1] + (r != h))  # substitution / match
        prev = cur
    return prev[-1]


class ErrorRateMeter:
    """Accumulates word and character edits over many utterances."""

    def __init__(self):
        self.word_edits = self.words = self.char_edits = self.chars = 0
        self.utterances = self.exact = 0

    def update(self, refs, hyps):
        for ref, hyp in zip(refs, hyps):
            self.word_edits += edit_distance(ref.split(), hyp.split())
            self.words += len(ref.split())
            self.char_edits += edit_distance(ref, hyp)
            self.chars += len(ref)
            self.utterances += 1
            self.exact += ref == hyp

    @property
    def wer(self):
        return self.word_edits / max(self.words, 1)

    @property
    def cer(self):
        return self.char_edits / max(self.chars, 1)


def wer(refs, hyps):
    m = ErrorRateMeter()
    m.update(refs, hyps)
    return m.wer


def cer(refs, hyps):
    m = ErrorRateMeter()
    m.update(refs, hyps)
    return m.cer
