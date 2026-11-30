"""Amendment 2: the pre-tokeniser isolates ASCII punctuation, so a word's tokens do not depend on
the punctuation that follows it. Amendment 3: a space is put before a word that opens a line, so a
word's tokens do not depend on its place in the sentence either (the pointer can copy every token
of a value)."""

import random
import string

from neoteny.tokenizer import ASCII_PUNCT, PoucetTokenizer, new_tokenizer, prefix_lines, pretokenize, train_tokenizer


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


def test_line_prefix_normaliser_matches_the_reference():
    norm = new_tokenizer().normalizer
    assert norm.normalize_str("Togon is.\nRed is\n\n x\ny") == " Togon is.\n Red is\n\n x\n y"
    rng = random.Random(1)
    for _ in range(3000):
        s = "".join(rng.choice("ab Z\n .,é") for _ in range(rng.randint(0, 20)))
        assert norm.normalize_str(s) == prefix_lines(s), repr(s)


def _toy_tokenizer():
    names = ["Togon", "Totus", "Murolhel", "Vissitor", "Hilhelhu", "Salpon"]
    corpus = [f"{b} is the mentor of {a}{p} Is it {b}? {b}\n" for a in names for b in names for p in ".,;:!"] * 3
    return names, PoucetTokenizer(train_tokenizer(corpus, vocab_size=400, min_frequency=1))


def test_sentence_initial_value_is_cut_like_the_answer():
    names, tok = _toy_tokenizer()
    for v in names:
        ans = tok.encode(" " + v)
        assert tok.encode(v + " is the mentor of Togon.")[: len(ans)] == ans
        assert tok.encode("Who?\n" + v + " is")[-len(ans) - 1 : -1] == ans


def test_offsets_still_cover_the_value():
    _, tok = _toy_tokenizer()
    text = "Togon is the mentor of Salpon."
    e = tok.tok.encode(text, add_special_tokens=False)
    first = [tok.tok.decode([i]) for i, (s0, e0) in zip(e.ids, e.offsets) if s0 < 5 and e0 > 0]
    assert "".join(first).strip() == "Togon"
