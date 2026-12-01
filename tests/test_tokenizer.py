"""Unit tests for the character tokenizer and CTC decoding."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tokenizer import BLANK, CharTokenizer  # noqa: E402

tok = CharTokenizer.english()


def ids(s):
    """Frame string -> ids; '_' stands for the blank."""
    return [0 if c == "_" else tok.char_to_id[c] for c in s]


def test_vocab_layout():
    assert tok.vocab_size == 29
    assert tok.id_to_char[0] == BLANK and tok.blank_id == 0
    assert tok.id_to_char[1] == " " and tok.space_id == 1
    assert tok.id_to_char[2] == "'"
    assert tok.id_to_char[3] == "a" and tok.id_to_char[28] == "z"


def test_encode_decode_roundtrip():
    text = "it's a well known test"
    enc = tok.encode(text)
    assert 0 not in enc                           # targets never contain blank
    assert tok.decode(enc) == text
    assert tok.encode("hello") == ids("hello")    # repeated letters kept


def test_encode_whitespace_and_unknown():
    assert tok.decode(tok.encode("  two   spaces ")) == "two spaces"
    with pytest.raises(ValueError, match="not in vocabulary"):
        tok.encode("hello!")
    assert tok.decode(tok.encode("a - b", unknown="skip")) == "a b"


@pytest.mark.parametrize("frames, expected", [
    ("hhe_ll_lloo", "hello"),       # blank separates repeated l
    ("hhel_lo", "hello"),
    ("hello", "helo"),              # no blank: l l merges
    ("__h_e_l_l_o__", "hello"),     # leading/trailing/interleaved blanks
    ("hi  _ there", "hi there"),    # repeated spaces merge
    ("hi _ _ there", "hi there"),   # spaces split by blanks still cleaned
    ("  hi  ", "hi"),               # leading/trailing spaces removed
    ("______", ""),                 # all blank
    ("", ""),                       # empty
    ("a_a_a", "aaa"),
    ("aaa", "a"),
])
def test_ctc_decode(frames, expected):
    assert tok.ctc_decode(ids(frames)) == expected


def test_ctc_collapse_keeps_ids():
    assert tok.ctc_collapse(ids("aa_ab")) == ids("aab")


def test_greedy_decode_batch_with_lengths():
    seqs = ["hhe_ll_lo", "o_kk"]
    T = max(map(len, seqs)) + 3
    lp = torch.full((2, T, tok.vocab_size), -10.0)
    for b, s in enumerate(seqs):
        for t, i in enumerate(ids(s)):
            lp[b, t, i] = 0.0
        lp[b, len(s):, tok.char_to_id["z"]] = 0.0    # junk after length
    out = tok.greedy_decode(lp, torch.tensor([len(s) for s in seqs]))
    assert out == ["hello", "ok"]
    assert tok.greedy_decode(lp)[1].endswith("z")    # without lengths junk appears


def test_min_ctc_frames():
    assert tok.min_ctc_frames(tok.encode("hello")) == 6   # 5 chars + 1 blank (ll)
    assert tok.min_ctc_frames(tok.encode("abc")) == 3
    assert tok.min_ctc_frames(torch.tensor(tok.encode("aaa"))) == 5


def test_save_load(tmp_path):
    p = tmp_path / "vocab.json"
    tok.save(p)
    t2 = CharTokenizer.load(p)
    assert t2.id_to_char == tok.id_to_char


def test_from_texts_devanagari(tmp_path):
    """Same tokenizer works for Hindi/Marathi (future languages)."""
    texts = ["नमस्ते दुनिया", "मराठी भाषा"]
    t = CharTokenizer.from_texts(texts)
    assert t.id_to_char[:2] == [BLANK, " "]
    for s in texts:
        assert t.decode(t.encode(s)) == s
    t.save(tmp_path / "hi.json")
    assert CharTokenizer.load(tmp_path / "hi.json").id_to_char == t.id_to_char


def test_invalid_vocab():
    with pytest.raises(ValueError):
        CharTokenizer("abca ")          # duplicate
    with pytest.raises(ValueError):
        CharTokenizer("abc")            # no space
