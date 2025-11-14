//! Lexical guard for semantic hits.
//!
//! Small multilingual embedding models score "same topic, different request"
//! pairs almost as high as true paraphrases (see
//! `docs/benchmarks/semantic-cache.md`): `12 x 12` vs `12 x 13`, `enable` vs
//! `disable`, `Rust` vs `Swift`. A cosine threshold alone therefore cannot
//! prevent false cache hits. This guard vetoes a semantic hit when the two
//! queries differ in a token class that changes the correct answer:
//!
//! * numbers and quantity/time units,
//! * named entities / acronyms / identifiers (`Rust`, `TCP`, `Linux`, `JavaScript`),
//! * opposing terms (with/without, enable/disable, kelebihan/kekurangan, ...).
//!
//! It is deliberately conservative (it may reject real paraphrases) and is a
//! heuristic, not a semantic proof. Embedding similarity remains necessary.

use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardVeto {
    Number,
    Unit,
    Entity,
    Contrast,
}

/// Opposing term families; each inner slice is one side of a pair.
const CONTRASTS: &[(&[&str], &[&str])] = &[
    (&["with", "dengan"], &["without", "tanpa"]),
    (
        &[
            "enable",
            "enabled",
            "turn on",
            "nyalakan",
            "menyalakan",
            "aktifkan",
            "mengaktifkan",
        ],
        &[
            "disable",
            "disabled",
            "turn off",
            "matikan",
            "mematikan",
            "nonaktifkan",
            "menonaktifkan",
        ],
    ),
    (
        &[
            "encrypt",
            "encryption",
            "enkripsi",
            "mengenkripsi",
            "enkripsikan",
        ],
        &[
            "decrypt",
            "decryption",
            "dekripsi",
            "mendekripsi",
            "dekripsikan",
        ],
    ),
    (
        &[
            "advantage",
            "advantages",
            "benefit",
            "benefits",
            "pros",
            "strength",
            "strengths",
            "kelebihan",
            "keunggulan",
            "manfaat",
        ],
        &[
            "disadvantage",
            "disadvantages",
            "drawback",
            "drawbacks",
            "cons",
            "weakness",
            "weaknesses",
            "kekurangan",
            "kelemahan",
            "risiko",
            "risk",
            "risks",
        ],
    ),
    (
        &[
            "create", "creating", "make", "build", "buat", "membuat", "buatkan", "bikin",
        ],
        &[
            "delete",
            "remove",
            "deleting",
            "hapus",
            "menghapus",
            "hilangkan",
        ],
    ),
    (
        &["read", "reads", "reading", "baca", "membaca"],
        &["write", "writes", "writing", "tulis", "menulis"],
    ),
    (
        &["install", "instal", "menginstal", "memasang", "pasang"],
        &["uninstall", "copot", "mencopot", "menghapus"],
    ),
    (
        &["add", "tambah", "menambah", "menambahkan"],
        &["remove", "subtract", "kurangi", "mengurangi"],
    ),
    (
        &["sort", "sorting", "urutkan", "mengurutkan"],
        &["filter", "filtering", "saring", "menyaring", "memfilter"],
    ),
    (
        &["beginner", "beginners", "pemula", "basic", "dasar"],
        &[
            "expert",
            "experts",
            "advanced",
            "experienced",
            "ahli",
            "mahir",
            "berpengalaman",
            "lanjutan",
        ],
    ),
    (
        &["formal", "resmi"],
        &["casual", "informal", "santai", "slang"],
    ),
    (&["before", "sebelum"], &["after", "sesudah", "setelah"]),
    (
        &["increase", "naik", "meningkat", "tambahkan"],
        &["decrease", "turun", "menurun"],
    ),
    (&["why", "mengapa", "kenapa"], &["who", "siapa"]),
    (&["why", "mengapa", "kenapa"], &["how", "bagaimana"]),
    (&["what", "apa"], &["why", "mengapa", "kenapa"]),
    (&["process", "proses"], &["thread", "utas"]),
    (&["cache"], &["cookie"]),
];

const UNITS: &[&str] = &[
    "second",
    "seconds",
    "detik",
    "minute",
    "minutes",
    "menit",
    "hour",
    "hours",
    "jam",
    "day",
    "days",
    "hari",
    "week",
    "weeks",
    "minggu",
    "month",
    "months",
    "bulan",
    "year",
    "years",
    "tahun",
    "sentence",
    "sentences",
    "kalimat",
    "paragraph",
    "paragraphs",
    "paragraf",
    "row",
    "rows",
    "baris",
    "word",
    "words",
    "kata",
    "page",
    "pages",
    "halaman",
    "item",
    "items",
    "kg",
    "km",
    "gb",
    "mb",
    "kb",
];

/// Words that look like entities only because they start a sentence or are
/// common capitalised English pronouns / question words.
const NOT_ENTITIES: &[&str] = &["i", "a", "the", "ok", "id", "en"];

fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '+' || c == '#' || c == '.' || c == '_'))
        .map(|t| t.trim_matches('.'))
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Identifier-like tokens: ALLCAPS (>=2), CamelCase/mixedCase, contain digits
/// with letters or `_`/`.`, or capitalised words that are not sentence-initial.
fn entities(toks: &[String]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (i, t) in toks.iter().enumerate() {
        let lower = t.to_lowercase();
        if NOT_ENTITIES.contains(&lower.as_str()) || t.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let letters: Vec<char> = t.chars().filter(|c| c.is_alphabetic()).collect();
        if letters.is_empty() {
            continue;
        }
        let upper = letters.iter().filter(|c| c.is_uppercase()).count();
        let first_upper = letters[0].is_uppercase();
        let all_caps = letters.len() >= 2 && upper == letters.len();
        let camel = upper >= 2 && !all_caps;
        let has_digit_mix = t.chars().any(|c| c.is_ascii_digit()) && !letters.is_empty();
        let symbol_mix = t.contains('_') || t.contains('+') || t.contains('#') || t.contains('.');
        let mid_sentence_cap = first_upper && i > 0;
        if all_caps || camel || has_digit_mix || symbol_mix || mid_sentence_cap {
            out.insert(lower);
        }
    }
    out
}

fn numbers(toks: &[String]) -> BTreeSet<String> {
    toks.iter()
        .filter(|t| t.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .map(|t| t.to_lowercase())
        .collect()
}

fn units(toks: &[String]) -> BTreeSet<String> {
    toks.iter()
        .map(|t| t.to_lowercase())
        .filter(|t| UNITS.contains(&t.as_str()))
        .collect()
}

fn contains_any(lower_text: &str, toks: &BTreeSet<String>, terms: &[&str]) -> bool {
    terms.iter().any(|t| {
        if t.contains(' ') {
            lower_text.contains(t)
        } else {
            toks.contains(*t)
        }
    })
}

/// `Ok(())` if the two queries may share an answer as far as the guard can
/// tell; `Err(veto)` with the first differing token class otherwise.
pub fn check(a: &str, b: &str) -> Result<(), GuardVeto> {
    let (ta, tb) = (tokens(a), tokens(b));
    if numbers(&ta) != numbers(&tb) {
        return Err(GuardVeto::Number);
    }
    if units(&ta) != units(&tb) {
        return Err(GuardVeto::Unit);
    }
    if entities(&ta) != entities(&tb) {
        return Err(GuardVeto::Entity);
    }
    let (la, lb) = (a.to_lowercase(), b.to_lowercase());
    let (sa, sb): (BTreeSet<String>, BTreeSet<String>) = (
        ta.iter().map(|t| t.to_lowercase()).collect(),
        tb.iter().map(|t| t.to_lowercase()).collect(),
    );
    for (left, right) in CONTRASTS {
        let a_left = contains_any(&la, &sa, left);
        let a_right = contains_any(&la, &sa, right);
        let b_left = contains_any(&lb, &sb, left);
        let b_right = contains_any(&lb, &sb, right);
        if (a_left && !a_right && b_right && !b_left) || (a_right && !a_left && b_left && !b_right)
        {
            return Err(GuardVeto::Contrast);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vetoes_answer_changing_differences() {
        let cases = [
            (
                "Hitung 12 dikali 12",
                "Hitung 12 dikali 13",
                GuardVeto::Number,
            ),
            (
                "Fetch the top 10 rows",
                "Fetch the top 100 rows",
                GuardVeto::Number,
            ),
            (
                "Rangkum dalam 1 minggu",
                "Rangkum dalam 1 bulan",
                GuardVeto::Unit,
            ),
            (
                "Apa itu ownership di Rust?",
                "Apa itu ownership di Swift?",
                GuardVeto::Entity,
            ),
            (
                "What is the difference between TCP and UDP?",
                "What is the difference between TCP and HTTP?",
                GuardVeto::Entity,
            ),
            (
                "How do I install Rust on Windows?",
                "How do I install Rust on Linux?",
                GuardVeto::Entity,
            ),
            (
                "How do I enable dark mode?",
                "How do I disable dark mode?",
                GuardVeto::Contrast,
            ),
            (
                "Resep nasi goreng tanpa telur",
                "Resep nasi goreng dengan telur",
                GuardVeto::Contrast,
            ),
            (
                "Apa kelebihan bahasa Rust?",
                "Apa kekurangan bahasa Rust?",
                GuardVeto::Contrast,
            ),
            (
                "Berikan contoh kode untuk membaca file",
                "Berikan contoh kode untuk menulis file",
                GuardVeto::Contrast,
            ),
        ];
        for (a, b, veto) in cases {
            assert_eq!(check(a, b), Err(veto), "{a} / {b}");
            assert_eq!(check(b, a), Err(veto), "symmetry: {b} / {a}");
        }
    }

    #[test]
    fn allows_plain_paraphrases() {
        let cases = [
            (
                "Apa itu ownership di Rust?",
                "Jelaskan konsep ownership pada bahasa Rust",
            ),
            (
                "How does HTTPS work?",
                "Can you explain how the HTTPS protocol works?",
            ),
            (
                "What is a vector database?",
                "Explain what a vector database is",
            ),
            ("Apa itu API gateway?", "Jelaskan pengertian API gateway"),
        ];
        for (a, b) in cases {
            assert_eq!(check(a, b), Ok(()), "{a} / {b}");
        }
    }
}
