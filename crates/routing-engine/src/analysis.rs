//! Deterministic request analysis.

use std::sync::LazyLock;

use regex::Regex;
use rift_common::api::{ChatMessage, Role};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Complexity {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskCategory {
    General,
    Code,
    Math,
    Translation,
    Summarization,
    /// Output must be machine-readable (JSON etc.).
    Structured,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quality {
    #[default]
    Standard,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Privacy {
    #[default]
    Default,
    /// Never leave the local runtime.
    LocalOnly,
}

/// Constraints supplied alongside the request. Clients may only *tighten*
/// policy (e.g. ask for local-only); they can never relax tenant policy.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RequestHints {
    pub quality: Quality,
    pub privacy: Privacy,
    /// Latency budget for the whole request.
    pub deadline_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RequestProfile {
    pub est_input_tokens: u32,
    /// Estimated output budget used for cost/limit checks.
    pub est_output_tokens: u32,
    pub task: TaskCategory,
    pub complexity: Complexity,
    pub complexity_score: u32,
    /// Human-readable signals that contributed to the classification.
    pub signals: Vec<&'static str>,
    pub sensitive: bool,
    pub sensitive_signals: Vec<&'static str>,
    pub wants_json: bool,
    pub stream: bool,
    pub turns: usize,
    pub hints: RequestHints,
}

/// Default output budget when the client gives no `max_tokens`.
pub const DEFAULT_OUTPUT_TOKENS: u32 = 512;

static CODE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)```|\b(fn |def |class |import |#include|function\s*\(|select .+ from|stack ?trace|compile|kode|bug|refactor)")
        .expect("static regex")
});
static MATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(integral|derivative|turunan|persamaan|equation|theorem|teorema|probabilit|hitung|calculate|solve|selesaikan)\b|[∑∫√]|\d+\s*[\^*/]\s*\d+")
        .expect("static regex")
});
static TRANSLATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(translate|terjemahkan|terjemahan|translation)\b").expect("static regex")
});
static SUMMARY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(summari[sz]e|summary|ringkas|rangkum|ringkasan)\b").expect("static regex")
});
static JSON_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(json|yaml|csv|schema|format keluaran)\b").expect("static regex")
});
static REASONING_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(step[- ]by[- ]step|langkah demi langkah|analy[sz]e|analisis|bandingkan|compare|prove|buktikan|trade-?offs?|rancang|design a|arsitektur|architecture|mengapa|why does|evaluate|evaluasi|strategi|strategy)")
        .expect("static regex")
});

static SENSITIVE: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    let mk = |name, re: &str| (name, Regex::new(re).expect("static regex"));
    vec![
        mk("email", r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b"),
        mk("phone", r"(?:\+62|\b0)8\d{8,11}\b"),
        mk("national_id", r"\b\d{16}\b"),
        mk("card_number", r"\b(?:\d[ -]?){13,19}\b"),
        mk(
            "api_key",
            r"(?i)\b(sk-[a-z0-9_-]{16,}|akia[0-9a-z]{16}|ghp_[a-z0-9]{20,}|bearer\s+[a-z0-9._-]{16,})",
        ),
        mk(
            "credential_word",
            r"(?i)\b(password|passwd|kata sandi|secret key|private key)\b\s*[:=]",
        ),
    ]
});

/// ≈4 chars per token. An estimate, never a billing figure.
fn tokens(text: &str) -> u32 {
    (text.chars().count() as u32).div_ceil(4)
}

pub fn analyze(
    messages: &[ChatMessage],
    max_tokens: Option<u32>,
    stream: bool,
    hints: RequestHints,
) -> RequestProfile {
    let est_input_tokens: u32 = messages.iter().map(|m| tokens(&m.content) + 4).sum();
    let user_text: String = messages
        .iter()
        .filter(|m| m.role != Role::Assistant)
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    // Classify on the latest user turn plus system prompt, not on whole history.
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .map_or("", |m| m.content.as_str());
    let system: String = messages
        .iter()
        .filter(|m| m.role == Role::System)
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let focus = format!("{system}\n{last_user}");

    let mut signals = Vec::new();
    let mut score = 0u32;
    if est_input_tokens > 1_500 {
        score += 2;
        signals.push("long_input");
    } else if est_input_tokens > 500 {
        score += 1;
        signals.push("medium_input");
    }
    let turns = messages.iter().filter(|m| m.role == Role::User).count();
    if turns > 6 {
        score += 1;
        signals.push("long_conversation");
    }
    let is_code = CODE_RE.is_match(&focus);
    let is_math = MATH_RE.is_match(&focus);
    let is_translate = TRANSLATE_RE.is_match(&focus);
    let is_summary = SUMMARY_RE.is_match(&focus);
    let wants_json = JSON_RE.is_match(&focus);

    let task = if is_code {
        score += 1;
        signals.push("code");
        TaskCategory::Code
    } else if is_math {
        score += 1;
        signals.push("math");
        TaskCategory::Math
    } else if is_translate {
        signals.push("translation");
        TaskCategory::Translation
    } else if is_summary {
        signals.push("summarization");
        TaskCategory::Summarization
    } else if wants_json {
        signals.push("structured_output");
        TaskCategory::Structured
    } else {
        TaskCategory::General
    };
    let reasoning_hits = REASONING_RE.find_iter(&focus).count().min(2) as u32;
    if reasoning_hits > 0 {
        score += reasoning_hits;
        signals.push("reasoning_keywords");
    }
    if hints.quality == Quality::High {
        score += 1;
        signals.push("quality_high_requested");
    }
    let complexity = match score {
        0..=1 => Complexity::Low,
        2 => Complexity::Medium,
        _ => Complexity::High, // score >= 3
    };

    let mut sensitive_signals = Vec::new();
    for (name, re) in SENSITIVE.iter() {
        if re.is_match(&user_text) || re.is_match(&system) {
            sensitive_signals.push(*name);
        }
    }

    RequestProfile {
        est_input_tokens,
        est_output_tokens: max_tokens.unwrap_or(DEFAULT_OUTPUT_TOKENS),
        task,
        complexity,
        complexity_score: score,
        signals,
        sensitive: !sensitive_signals.is_empty(),
        sensitive_signals,
        wants_json,
        stream,
        turns,
        hints,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(text: &str) -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: Role::User,
            content: text.to_owned(),
        }]
    }

    fn run(text: &str) -> RequestProfile {
        analyze(&user(text), None, false, RequestHints::default())
    }

    #[test]
    fn short_greeting_is_low_general() {
        let p = run("Halo, apa kabar?");
        assert_eq!(p.complexity, Complexity::Low);
        assert_eq!(p.task, TaskCategory::General);
        assert!(!p.sensitive);
    }

    #[test]
    fn code_and_reasoning_raise_complexity() {
        let p = run(
            "Analyze this stack trace and refactor the function step by step:\n```rust\nfn main(){}\n```",
        );
        assert_eq!(p.task, TaskCategory::Code);
        assert_eq!(p.complexity, Complexity::High);
        assert!(p.signals.contains(&"code"));
    }

    #[test]
    fn indonesian_signals_are_recognised() {
        assert_eq!(
            run("Tolong terjemahkan kalimat ini ke bahasa Inggris").task,
            TaskCategory::Translation
        );
        assert_eq!(
            run("Rangkum artikel berikut").task,
            TaskCategory::Summarization
        );
        assert_eq!(
            run("Bandingkan dua strategi ini langkah demi langkah").complexity,
            Complexity::Medium
        );
    }

    #[test]
    fn structured_output_detected() {
        let p = run("Keluarkan hasilnya sebagai JSON");
        assert!(p.wants_json);
        assert_eq!(p.task, TaskCategory::Structured);
    }

    #[test]
    fn long_input_is_at_least_medium() {
        let p = run(&"kata ".repeat(2_000));
        assert!(p.est_input_tokens > 1_500);
        assert!(p.complexity >= Complexity::Medium);
    }

    #[test]
    fn sensitive_data_is_flagged() {
        assert!(run("email saya budi@example.com").sensitive);
        assert!(run("nomor hp 081234567890").sensitive);
        assert!(run("password: hunter2").sensitive);
        assert!(run("key sk-abcdefghijklmnopqrstuv").sensitive);
        assert!(!run("Apa ibu kota Indonesia?").sensitive);
    }

    #[test]
    fn quality_hint_raises_score_and_output_budget_defaults() {
        let hints = RequestHints {
            quality: Quality::High,
            ..Default::default()
        };
        let p = analyze(&user("halo"), Some(64), true, hints);
        assert_eq!(p.complexity_score, 1);
        assert_eq!(p.est_output_tokens, 64);
        assert!(p.stream);
    }
}
