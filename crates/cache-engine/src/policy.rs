//! Lookup eligibility and cache admission policy.

use std::sync::LazyLock;
use std::time::Duration;

use regex::RegexSet;
use rift_common::api::{ChatCompletionResponse, Role};
use serde::Serialize;

use crate::context::CacheContext;

#[derive(Debug, Clone)]
pub struct PolicyConfig {
    pub exact_ttl: Duration,
    /// TTL for time-sensitive queries; zero means they are never cached.
    pub volatile_ttl: Duration,
    pub max_entry_bytes: usize,
    /// Longer queries are exact-only: the embedder truncates long input, so
    /// two different long prompts could embed identically.
    pub semantic_max_query_chars: usize,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            exact_ttl: Duration::from_secs(3_600),
            volatile_ttl: Duration::ZERO,
            max_entry_bytes: 256 * 1024,
            semantic_max_query_chars: 400,
        }
    }
}

/// Why (part of) the cache is skipped for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    Streaming,
    SensitiveInput,
    VolatileQuery,
    ContextDependent,
    QueryTooLong,
    NoUserQuery,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eligibility {
    pub exact: bool,
    pub semantic: bool,
    /// First reason something was skipped, if any.
    pub reason: Option<SkipReason>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    NotSuccessful(u16),
    Streaming,
    NoChoices,
    EmptyContent,
    InvalidResponse,
    AbnormalFinish(String),
    SensitiveInput,
    SensitiveOutput,
    Volatile,
    TooLarge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Admission {
    Admit { ttl: Duration, semantic: bool },
    Reject(RejectReason),
}

static SENSITIVE: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
        // e-mail address
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        // provider-style API keys / tokens
        r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bgh[pousr]_[A-Za-z0-9]{20,}",
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        // card numbers / Indonesian NIK (13-19 digits, optional separators)
        r"\b(?:\d[ -]?){12,18}\d\b",
        // credentials written inline
        r"(?i)\b(?:password|passwd|kata ?sandi|secret|api[_ -]?key|token)\s*[:=]",
    ])
    .expect("static sensitive-data patterns are valid")
});

static VOLATILE: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
        r"(?i)\b(?:today|tonight|now|right now|currently|current|latest|recent|yesterday|tomorrow|this (?:week|month|year)|news|weather|stock price|exchange rate|live score)\b",
        r"(?i)\b(?:hari ini|malam ini|sekarang|saat ini|terbaru|terkini|kemarin|besok|minggu ini|bulan ini|tahun ini|berita|cuaca|harga saham|kurs|nilai tukar|skor)\b",
    ])
    .expect("static volatile patterns are valid")
});

pub fn contains_sensitive(text: &str) -> bool {
    SENSITIVE.is_match(text)
}

pub fn is_volatile(text: &str) -> bool {
    VOLATILE.is_match(text)
}

#[derive(Debug, Clone, Default)]
pub struct CachePolicy {
    cfg: PolicyConfig,
}

impl CachePolicy {
    pub fn new(cfg: PolicyConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &PolicyConfig {
        &self.cfg
    }

    /// Which cache tiers may be consulted for this request.
    pub fn eligibility(&self, ctx: &CacheContext) -> Eligibility {
        let none = |reason| Eligibility {
            exact: false,
            semantic: false,
            reason: Some(reason),
        };
        if ctx.stream {
            return none(SkipReason::Streaming);
        }
        if ctx.contents.iter().any(|c| contains_sensitive(c)) {
            return none(SkipReason::SensitiveInput);
        }
        let volatile = is_volatile(&ctx.query_text);
        if volatile && self.cfg.volatile_ttl.is_zero() {
            // Never stored, so no point looking.
            return none(SkipReason::VolatileQuery);
        }
        let exact_only = |reason| Eligibility {
            exact: true,
            semantic: false,
            reason: Some(reason),
        };
        if volatile {
            return exact_only(SkipReason::VolatileQuery);
        }
        if ctx.query_text.is_empty() {
            return exact_only(SkipReason::NoUserQuery);
        }
        if !ctx.is_single_turn() {
            return exact_only(SkipReason::ContextDependent);
        }
        if ctx.query_text.chars().count() > self.cfg.semantic_max_query_chars {
            return exact_only(SkipReason::QueryTooLong);
        }
        Eligibility {
            exact: true,
            semantic: true,
            reason: None,
        }
    }

    /// Whether an upstream result may be stored, and for how long.
    pub fn admit(
        &self,
        ctx: &CacheContext,
        status: u16,
        response: &ChatCompletionResponse,
    ) -> Admission {
        use Admission::Reject;
        if !(200..300).contains(&status) {
            return Reject(RejectReason::NotSuccessful(status));
        }
        if ctx.stream {
            return Reject(RejectReason::Streaming);
        }
        if response.id.trim().is_empty() || response.model.trim().is_empty() {
            return Reject(RejectReason::InvalidResponse);
        }
        if response.choices.is_empty() {
            return Reject(RejectReason::NoChoices);
        }
        for choice in &response.choices {
            if choice.message.role != Role::Assistant {
                return Reject(RejectReason::InvalidResponse);
            }
            if choice.message.content.trim().is_empty() {
                return Reject(RejectReason::EmptyContent);
            }
            if let Some(reason) = choice.finish_reason.as_deref() {
                if matches!(reason, "length" | "content_filter" | "error") {
                    return Reject(RejectReason::AbnormalFinish(reason.to_owned()));
                }
            }
            if contains_sensitive(&choice.message.content) {
                return Reject(RejectReason::SensitiveOutput);
            }
        }
        if ctx.contents.iter().any(|c| contains_sensitive(c)) {
            return Reject(RejectReason::SensitiveInput);
        }
        let elig = self.eligibility(ctx);
        if is_volatile(&ctx.query_text) {
            if self.cfg.volatile_ttl.is_zero() {
                return Reject(RejectReason::Volatile);
            }
            return Admission::Admit {
                ttl: self.cfg.volatile_ttl.min(self.cfg.exact_ttl),
                semantic: false,
            };
        }
        Admission::Admit {
            ttl: self.cfg.exact_ttl,
            semantic: elig.semantic,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::TaskCategory;
    use crate::tenant::{TenantContext, TenantId};
    use rift_common::api::{ChatChoice, ChatMessage, Usage};

    fn ctx_for(user: &str, stream: bool) -> CacheContext {
        let req = rift_common::api::ChatCompletionRequest {
            model: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: user.to_owned(),
            }],
            max_tokens: None,
            temperature: None,
            top_p: None,
            stream,
        };
        CacheContext::from_request(
            TenantContext::development(TenantId::parse("t1").unwrap()),
            &req,
            "v1",
            TaskCategory::General,
        )
    }

    pub(crate) fn response(content: &str, finish: Option<&str>) -> ChatCompletionResponse {
        ChatCompletionResponse {
            id: "cmpl-1".into(),
            object: "chat.completion".into(),
            created: 1,
            model: "m".into(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: Role::Assistant,
                    content: content.into(),
                },
                finish_reason: finish.map(str::to_owned),
            }],
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
        }
    }

    #[test]
    fn admits_valid_successful_responses() {
        let p = CachePolicy::default();
        let ctx = ctx_for("Apa itu ownership di Rust?", false);
        assert_eq!(
            p.admit(&ctx, 200, &response("Ownership adalah ...", Some("stop"))),
            Admission::Admit {
                ttl: Duration::from_secs(3_600),
                semantic: true
            }
        );
    }

    #[test]
    fn rejects_failures_invalid_and_sensitive_responses() {
        let p = CachePolicy::default();
        let ctx = ctx_for("Apa itu ownership di Rust?", false);
        let ok = response("jawaban", Some("stop"));
        for status in [401, 403, 429, 500, 501] {
            assert_eq!(
                p.admit(&ctx, status, &ok),
                Admission::Reject(RejectReason::NotSuccessful(status))
            );
        }
        assert_eq!(
            p.admit(&ctx, 200, &response("  ", Some("stop"))),
            Admission::Reject(RejectReason::EmptyContent)
        );
        assert_eq!(
            p.admit(&ctx, 200, &response("terpotong", Some("length"))),
            Admission::Reject(RejectReason::AbnormalFinish("length".into()))
        );
        let mut no_choice = ok.clone();
        no_choice.choices.clear();
        assert_eq!(
            p.admit(&ctx, 200, &no_choice),
            Admission::Reject(RejectReason::NoChoices)
        );
        assert_eq!(
            p.admit(&ctx, 200, &response("hubungi admin@contoh.co.id", None)),
            Admission::Reject(RejectReason::SensitiveOutput)
        );
        let secret_ctx = ctx_for("api_key=sk-abcdefghijklmnopqrstuv tolong cek", false);
        assert_eq!(
            p.admit(&secret_ctx, 200, &ok),
            Admission::Reject(RejectReason::SensitiveInput)
        );
        assert_eq!(
            p.admit(&ctx_for("halo", true), 200, &ok),
            Admission::Reject(RejectReason::Streaming)
        );
    }

    #[test]
    fn volatile_queries_need_freshness_policy() {
        let ctx = ctx_for("Berapa kurs dollar hari ini?", false);
        let ok = response("Rp ...", Some("stop"));
        let strict = CachePolicy::default();
        assert_eq!(
            strict.admit(&ctx, 200, &ok),
            Admission::Reject(RejectReason::Volatile)
        );
        assert_eq!(
            strict.eligibility(&ctx).reason,
            Some(SkipReason::VolatileQuery)
        );
        assert!(!strict.eligibility(&ctx).exact);

        let fresh = CachePolicy::new(PolicyConfig {
            volatile_ttl: Duration::from_secs(60),
            ..PolicyConfig::default()
        });
        assert_eq!(
            fresh.admit(&ctx, 200, &ok),
            Admission::Admit {
                ttl: Duration::from_secs(60),
                semantic: false
            }
        );
        let e = fresh.eligibility(&ctx);
        assert!(e.exact && !e.semantic);
    }

    #[test]
    fn eligibility_rules() {
        let p = CachePolicy::default();
        assert_eq!(
            p.eligibility(&ctx_for("halo", true)).reason,
            Some(SkipReason::Streaming)
        );
        assert_eq!(
            p.eligibility(&ctx_for("password: hunter2", false)).reason,
            Some(SkipReason::SensitiveInput)
        );
        let long = "kata ".repeat(300);
        let e = p.eligibility(&ctx_for(&long, false));
        assert!(e.exact && !e.semantic);
        let e = p.eligibility(&ctx_for("Jelaskan borrow checker", false));
        assert!(e.exact && e.semantic && e.reason.is_none());
    }

    #[test]
    fn sensitive_patterns() {
        for s in [
            "email saya budi@mail.com",
            "token: abc",
            "NIK 3171234567890001",
            "kartu 4111 1111 1111 1111",
            "-----BEGIN RSA PRIVATE KEY-----",
        ] {
            assert!(contains_sensitive(s), "{s}");
        }
        for s in ["Apa itu Rust 2024?", "Jelaskan HTTP 404", "versi 1.100.1"] {
            assert!(!contains_sensitive(s), "{s}");
        }
    }
}

#[cfg(test)]
pub(crate) mod tests_support {
    pub(crate) fn response() -> rift_common::api::ChatCompletionResponse {
        super::tests::response("jawaban yang valid", Some("stop"))
    }
}
