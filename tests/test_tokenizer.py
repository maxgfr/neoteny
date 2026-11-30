"""Amendment 2: the pre-tokeniser isolates ASCII punctuation, so a word's tokens do not depend on
the punctuation that follows it (the pointer can copy every token of a value)."""

import random
import string

from neoteny.tokenizer import ASCII_PUNCT, PoucetTokenizer, new_tokenizer, pretokenize, train_tokenizer


def _hf_pieces(text: str) -> list[str]:
    # the Split step alone (ByteLevel only remaps bytes); offsets give the original pieces
    from tokenizers import Regex, pre_tokenizers

    from neoteny.tokenizer import SPLIT_PATTERN

    split = pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated")
    return [p for p, _ in split.pre_tokenize_str(text)]


def test_ascii_punct_is_string_punctuation():
    assert ASCII_PUNCT == string.punctuation and len(ASCII_PUNCT) == 32


def test_pieces():
    assert pretokenize("Is Togon the mentor? Togon.\n") == ["Is", " Togon", " the", " mentor", "?", " Togon", ".", "\n"]
    assert pretokenize("a  b") == ["a", " ", " b"]
    assert pretokenize(" (x), y's") == [" (", "x", "),", " y", "'", "s"]
    assert pretokenize("é—ç!") == ["é—ç", "!"]  # non-ASCII punctuation stays with the word
    assert pretokenize("") == [] and pretokenize(" ") == [" "] and pretokenize("\n\n") == ["\n", "\n"]


def test_reference_scanner_matches_the_regex():
    rng = random.Random(0)
    alphabet = "ab Z9\n .,?!'\"-()é—\t"
    for _ in range(3000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
        assert pretokenize(s) == _hf_pieces(s), repr(s)
        assert "".join(pretokenize(s)) == s


def test_value_tokens_do_not_depend_on_following_punctuation():
    names = ["Togon", "Totus", "Murolhel", "Vissitor", "Hilhelhu", "red", "Salpon"]
    corpus = [f"The mentor of {a} is {b}{p} Is it {b}? {b}\n" for a in names for b in names for p in ".,;:!"] * 3
    tok = PoucetTokenizer(train_tokenizer(corpus, vocab_size=400, min_frequency=1))
    for v in names:
        base = tok.encode(" " + v)
        for p in ".,;:!?)'\n":
            assert tok.encode(" " + v + p)[: len(base)] == base, (v, p)
    assert new_tokenizer().pre_tokenizer is not None
