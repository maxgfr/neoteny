//! Byte-level BPE tokenizer read from the GGUF `tokenizer.ggml.*` keys (SPEC §3.4, with
//! Amendments 2 and 3 of docs/AMENDMENTS.md; rule name `line-prefix-punct-v3`).
//!
//! The Hugging Face pipeline it mirrors:
//!
//! * normaliser NFC: **not applied here**. The caller passes NFC text (the web crate calls
//!   `String.prototype.normalize("NFC")`; see docs/SPEC-NOTES-ENGINE.md);
//! * the line prefix space of Amendment 3 ([`prefix_lines`]): a space before the first character
//!   of the text and after every newline, when that character is neither a space nor a newline
//!   (`tokenizer.json` writes it as four normalisers: `NFC`, `Replace("\n(?=[^ \n])", "\n ")`,
//!   `Prepend(" ")`, and a `Replace` that removes the prepended space again before a space, a
//!   newline or the end of the text);
//! * pre-tokeniser `Split(Regex(" ?[^ \n!-/:-@\[-`{-~]+| ?[!-/:-@\[-`{-~]+|\n| "),
//!   behavior="isolated")` (Amendment 2: ASCII punctuation is its own pre-token), implemented by
//!   the hand-written scanner [`pretokenize`];
//! * `ByteLevel(add_prefix_space=False, use_regex=False)`: the GPT-2 byte-to-unicode map;
//! * BPE merges in rank order;
//! * added tokens (`token_type` 3 control or 4 user-defined) are matched literally in the raw text
//!   first, as `tokenizers` does for added tokens; the normaliser and the pre-tokeniser then run on
//!   each segment between them (so every segment gets its own line prefix space).

use std::collections::HashMap;

use poucet_gguf::Gguf;

use crate::{Error, Result};

/// `token_type` values of llama.cpp's vocabulary.
pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;

/// The GPT-2 map from bytes to printable characters.
pub fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut assigned = [false; 256];
    for b in (b'!'..=b'~').chain(0xa1..=0xac).chain(0xae..=0xff) {
        map[b as usize] = char::from_u32(b as u32).unwrap();
        assigned[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0..256usize {
        if !assigned[b] {
            map[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    map
}

/// Name of the tokenizer rule this engine implements (`poucet.tokenizer.pre`): the line prefix
/// space of Amendment 3 and the punctuation pre-tokens of Amendment 2. No other value is accepted.
pub const PRE_TOKENIZER: &str = "line-prefix-punct-v3";

/// The line prefix space of Amendment 3 (reference: `neoteny.tokenizer.prefix_lines`): a space is
/// inserted at every position `p` such that `p` is 0 or follows a newline, and the character at
/// `p` exists and is neither a space nor a newline. Both bytes are ASCII, so scanning bytes is
/// exact for UTF-8.
pub fn prefix_lines(s: &str) -> std::borrow::Cow<'_, str> {
    let b = s.as_bytes();
    let opens = |p: usize| (p == 0 || b[p - 1] == b'\n') && b[p] != b' ' && b[p] != b'\n';
    if !(0..b.len()).any(opens) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    let mut start = 0;
    for p in 0..b.len() {
        if opens(p) {
            out.push_str(&s[start..p]);
            out.push(' ');
            start = p;
        }
    }
    out.push_str(&s[start..]);
    std::borrow::Cow::Owned(out)
}

/// Byte classes of the pre-tokeniser (Amendment 2).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Space,
    Newline,
    /// The 32 ASCII punctuation characters (Python's `string.punctuation`).
    Punct,
    /// Every other byte, all non-ASCII bytes included.
    Word,
}

fn class(c: u8) -> Class {
    match c {
        b' ' => Class::Space,
        b'\n' => Class::Newline,
        0x21..=0x2f | 0x3a..=0x40 | 0x5b..=0x60 | 0x7b..=0x7e => Class::Punct,
        _ => Class::Word,
    }
}

/// Split text into the pieces of
/// `Split(Regex(" ?[^ \n!-/:-@\[-`{-~]+| ?[!-/:-@\[-`{-~]+|\n| "), behavior="isolated")`.
///
/// Scanning left to right: a space followed by a word or punctuation byte starts a piece made of
/// that space and the longest run of bytes of that following byte's class; a newline is a piece;
/// any other space is a piece on its own; a word or punctuation byte starts a piece made of the
/// longest run of its class. Every class boundary is an ASCII byte, so the scan never splits a
/// multi-byte character. Reference: `neoteny.tokenizer.pretokenize`.
pub fn pretokenize(s: &str) -> Vec<&str> {
    let b = s.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        if b[i] == b' ' && i + 1 < n && matches!(class(b[i + 1]), Class::Word | Class::Punct) {
            i += 1;
        }
        let k = class(b[i]);
        if matches!(k, Class::Word | Class::Punct) {
            while i < n && class(b[i]) == k {
                i += 1;
            }
        } else {
            i += 1;
        }
        out.push(&s[start..i]);
    }
    out
}

/// A byte-level BPE tokenizer.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    vocab: HashMap<String, u32>,
    /// `(left, right) -> (rank, merged)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Id of each byte's single-character token.
    byte_ids: [u32; 256],
    char_to_byte: HashMap<char, u8>,
    /// Added tokens matched literally, longest first.
    added: Vec<(String, u32)>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
}

impl Tokenizer {
    /// Build from token strings (byte-level encoded), merges (`"left right"`) and token types.
    pub fn new(
        tokens: Vec<String>,
        merges: &[&str],
        token_types: Vec<i32>,
        bos_id: u32,
        eos_id: u32,
        pad_id: u32,
    ) -> Result<Self> {
        if token_types.len() != tokens.len() {
            return Err(Error::Format(format!(
                "{} token types for {} tokens",
                token_types.len(),
                tokens.len()
            )));
        }
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(i as u32);
        }
        let b2u = bytes_to_unicode();
        let mut byte_ids = [0u32; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &c) in b2u.iter().enumerate() {
            let id = *vocab.get(&c.to_string()).ok_or_else(|| {
                Error::Format(format!(
                    "byte {b:#04x} ({c:?}) has no token in the vocabulary"
                ))
            })?;
            byte_ids[b] = id;
            char_to_byte.insert(c, b as u8);
        }
        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let (l, r) = m
                .split_once(' ')
                .ok_or_else(|| Error::Format(format!("merge {m:?} has no space")))?;
            let (Some(&li), Some(&ri)) = (vocab.get(l), vocab.get(r)) else {
                return Err(Error::Format(format!("merge {m:?}: unknown part")));
            };
            let merged = format!("{l}{r}");
            let Some(&mi) = vocab.get(&merged) else {
                return Err(Error::Format(format!(
                    "merge {m:?}: {merged:?} is not a token"
                )));
            };
            merge_map.entry((li, ri)).or_insert((rank as u32, mi));
        }
        let mut added: Vec<(String, u32)> = tokens
            .iter()
            .zip(&token_types)
            .enumerate()
            .filter(|(_, (t, &ty))| {
                (ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED) && !t.is_empty()
            })
            .map(|(i, (t, _))| (t.clone(), i as u32))
            .collect();
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(Tokenizer {
            tokens,
            token_types,
            vocab,
            merges: merge_map,
            byte_ids,
            char_to_byte,
            added,
            bos_id,
            eos_id,
            pad_id,
        })
    }

    /// Read `tokenizer.ggml.*` from a base file.
    pub fn from_gguf(g: &Gguf<'_>) -> Result<Self> {
        match g.get_str("tokenizer.ggml.model") {
            Some("gpt2") => {}
            other => {
                return Err(Error::Format(format!(
                    "tokenizer.ggml.model is {other:?}, expected \"gpt2\""
                )))
            }
        }
        match g.get_str("poucet.tokenizer.pre") {
            Some(PRE_TOKENIZER) => {}
            other => {
                return Err(Error::Format(format!(
                    "poucet.tokenizer.pre is {other:?}; this engine implements only \
                     {PRE_TOKENIZER:?} (Amendments 2 and 3: punctuation pre-tokens and the line \
                     prefix space)"
                )))
            }
        }
        let tokens: Vec<String> = g
            .get_array("tokenizer.ggml.tokens")
            .and_then(|a| a.strings())
            .ok_or_else(|| Error::Format("tokenizer.ggml.tokens missing".into()))?
            .into_iter()
            .map(str::to_string)
            .collect();
        let merges = g
            .get_array("tokenizer.ggml.merges")
            .and_then(|a| a.strings())
            .ok_or_else(|| Error::Format("tokenizer.ggml.merges missing".into()))?;
        let types = match g.get_array("tokenizer.ggml.token_type") {
            Some(a) => a
                .to_i64_vec()
                .ok_or_else(|| Error::Format("tokenizer.ggml.token_type is not integer".into()))?
                .into_iter()
                .map(|v| v as i32)
                .collect(),
            None => vec![TOKEN_TYPE_NORMAL; tokens.len()],
        };
        let id = |k: &str, d: u32| g.get_u64(k).map(|v| v as u32).unwrap_or(d);
        Tokenizer::new(
            tokens,
            &merges,
            types,
            id("tokenizer.ggml.bos_token_id", 0),
            id("tokenizer.ggml.eos_token_id", 1),
            id("tokenizer.ggml.padding_token_id", 2),
        )
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.token_types.get(id as usize) == Some(&TOKEN_TYPE_CONTROL)
    }

    /// BPE of one pre-token.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<u32> = piece.bytes().map(|b| self.byte_ids[b as usize]).collect();
        loop {
            let mut best: Option<(u32, u32, u32)> = None; // rank, left, right
            for w in syms.windows(2) {
                if let Some(&(rank, _)) = self.merges.get(&(w[0], w[1])) {
                    if best.is_none_or(|(br, _, _)| rank < br) {
                        best = Some((rank, w[0], w[1]));
                    }
                }
            }
            let Some((_, l, r)) = best else { break };
            let merged = self.merges[&(l, r)].1;
            let mut next = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == l && syms[i + 1] == r {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(syms[i]);
                    i += 1;
                }
            }
            syms = next;
        }
        out.extend_from_slice(&syms);
    }

    /// Encode a segment that holds no added token: line prefix space, pre-tokeniser, BPE.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let text = prefix_lines(text);
        for piece in pretokenize(&text) {
            self.bpe(piece, out);
        }
    }

    /// Token ids of `text` (expected in NFC). The line prefix space is applied here, to each
    /// segment between added tokens, so every caller (events, `teach`, prompts) gets it.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.added.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            // leftmost added token; longest at the same position (the list is longest first)
            let mut hit: Option<(usize, usize, u32)> = None;
            for (s, id) in &self.added {
                if let Some(p) = rest.find(s.as_str()) {
                    if hit.is_none_or(|(hp, _, _)| p < hp) {
                        hit = Some((p, s.len(), *id));
                    }
                }
            }
            match hit {
                Some((p, len, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Raw bytes of a token (control tokens give nothing; user-defined tokens give their text).
    pub fn token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(t) = self.tokens.get(id as usize) else {
            return;
        };
        match self.token_types[id as usize] {
            TOKEN_TYPE_CONTROL => {}
            TOKEN_TYPE_USER_DEFINED => out.extend_from_slice(t.as_bytes()),
            _ => {
                for c in t.chars() {
                    match self.char_to_byte.get(&c) {
                        Some(&b) => out.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
    }

    /// Text of a token sequence (control tokens skipped, invalid UTF-8 replaced).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            self.token_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental decoder: emits the longest valid UTF-8 prefix of the bytes seen so far.
#[derive(Default, Debug, Clone)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        tok.token_bytes(id, &mut self.pending);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if e.error_len().is_some() {
                    // invalid bytes, not an unfinished character: flush lossily
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return s;
                }
                let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                s
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenizer_matches_the_regex() {
        assert_eq!(pretokenize("Hello world"), vec!["Hello", " world"]);
        assert_eq!(pretokenize("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pretokenize(" \n x\n\n"), vec![" ", "\n", " x", "\n", "\n"]);
        assert_eq!(pretokenize("  "), vec![" ", " "]);
        assert_eq!(pretokenize("é\tà b"), vec!["é\tà", " b"]);
        assert_eq!(pretokenize(""), Vec::<&str>::new());
        assert_eq!(pretokenize("x "), vec!["x", " "]);
        // the cases of tests/test_tokenizer.py::test_pieces (Amendment 2)
        assert_eq!(
            pretokenize("Is Togon the mentor? Togon.\n"),
            vec!["Is", " Togon", " the", " mentor", "?", " Togon", ".", "\n"]
        );
        assert_eq!(
            pretokenize(" (x), y's"),
            vec![" (", "x", "),", " y", "'", "s"]
        );
        assert_eq!(pretokenize("é—ç!"), vec!["é—ç", "!"]);
        assert_eq!(pretokenize(" "), vec![" "]);
        assert_eq!(pretokenize("\n\n"), vec!["\n", "\n"]);
        assert_eq!(pretokenize("a ... b"), vec!["a", " ...", " b"]);
    }

    #[test]
    fn every_ascii_punctuation_byte_is_punct() {
        let punct: Vec<u8> = (0u8..128).filter(|&c| class(c) == Class::Punct).collect();
        assert_eq!(punct, b"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".to_vec());
    }

    #[test]
    fn line_prefix_space_matches_the_reference() {
        // the cases of tests/test_tokenizer.py::test_line_prefix_normaliser_matches_the_reference
        assert_eq!(
            prefix_lines("Togon is.\nRed is\n\n x\ny"),
            " Togon is.\n Red is\n\n x\n y"
        );
        assert_eq!(prefix_lines(""), "");
        assert_eq!(prefix_lines(" a"), " a");
        assert_eq!(prefix_lines("\n"), "\n");
        assert_eq!(prefix_lines("a\n"), " a\n");
        assert_eq!(prefix_lines("\na"), "\n a");
        assert_eq!(prefix_lines("é"), " é");
    }

    #[test]
    fn byte_map_is_a_bijection() {
        let m = bytes_to_unicode();
        let mut seen: Vec<char> = m.to_vec();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 256);
        assert_eq!(m[b' ' as usize], 'Ġ');
        assert_eq!(m[b'\n' as usize], 'Ċ');
        assert_eq!(m[b'A' as usize], 'A');
    }

    fn toy() -> Tokenizer {
        let m = bytes_to_unicode();
        let mut tokens: Vec<String> = vec!["<|bos|>".into(), "<|eos|>".into()];
        let mut types = vec![TOKEN_TYPE_CONTROL; 2];
        for c in m {
            tokens.push(c.to_string());
            types.push(TOKEN_TYPE_NORMAL);
        }
        for t in ["ab", "Ġa", "Ġab", "aa"] {
            tokens.push(t.into());
            types.push(TOKEN_TYPE_NORMAL);
        }
        Tokenizer::new(tokens, &["a b", "Ġ a", "Ġa b", "a a"], types, 0, 1, 1).unwrap()
    }

    #[test]
    fn bpe_applies_merges_by_rank() {
        let t = toy();
        let ids = t.encode(" ab ab aaa");
        let s: Vec<&str> = ids.iter().map(|&i| t.token(i).unwrap()).collect();
        // " ab": `a b` (rank 0) wins over `Ġ a` (rank 1), and no merge joins `Ġ` and `ab`
        assert_eq!(s, vec!["Ġ", "ab", "Ġ", "ab", "Ġa", "aa"]);
        assert_eq!(t.decode(&ids), " ab ab aaa");
        // the line prefix space: the text opens a line, so "ab" is cut like " ab"
        assert_eq!(t.encode("ab ab aaa"), ids);
        // added tokens split the text first; each segment gets its own prefix (as `tokenizers`)
        let ids = t.encode("x<|bos|>ab");
        assert_eq!(ids[2], 0);
        assert_eq!(t.decode(&ids), " x ab");
        let uni = " héllo — ✓";
        assert_eq!(t.decode(&t.encode(uni)), uni);
    }

    #[test]
    fn stream_decoder_waits_for_whole_characters() {
        let t = toy();
        let ids = t.encode(" é✓");
        let mut d = StreamDecoder::default();
        let s: String = ids.iter().map(|&i| d.push(&t, i)).collect();
        assert_eq!(s, " é✓");
    }
}
