//! Request identity used for cache keys, semantic filters and validation.

use rift_common::api::{ChatCompletionRequest, Role};
use serde::{Deserialize, Serialize};

use crate::sha256_hex;
use crate::tenant::TenantContext;

/// Bump when the key/entry format changes so old entries are never read.
pub const KEY_SCHEMA: &str = "v1";

/// Task category. Batch 1 has no classifier; everything is `general`. The
/// adaptive router (Batch 2) will assign finer categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskCategory {
    General,
}

impl TaskCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::General => "general",
        }
    }
}

/// Coarse language tag of the query. Used as a semantic-cache filter so an
/// Indonesian question never receives an answer cached for an English one
/// (multilingual embeddings score cross-lingual paraphrases very high).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lang {
    Id,
    En,
    Other,
}

impl Lang {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Id => "id",
            Self::En => "en",
            Self::Other => "other",
        }
    }

    /// Stop-word vote between Indonesian and English. Deliberately simple;
    /// `Other` when there is no clear winner.
    pub fn detect(text: &str) -> Self {
        const ID: &[&str] = &[
            "yang",
            "dan",
            "di",
            "ke",
            "dari",
            "untuk",
            "dengan",
            "apa",
            "bagaimana",
            "adalah",
            "ini",
            "itu",
            "tidak",
            "saya",
            "cara",
            "apakah",
            "berapa",
            "kenapa",
            "mengapa",
            "jelaskan",
            "buat",
            "buatkan",
            "tolong",
            "bisa",
            "dalam",
            "pada",
            "atau",
            "akan",
            "sebuah",
            "kita",
            "kamu",
            "anda",
            "beri",
            "berikan",
            "contoh",
            "antara",
            "perbedaan",
            "menggunakan",
            "bahasa",
            "agar",
            "harus",
            "sudah",
            "belum",
            "jika",
            "kalau",
            "seperti",
        ];
        const EN: &[&str] = &[
            "the",
            "is",
            "are",
            "what",
            "how",
            "and",
            "of",
            "to",
            "in",
            "for",
            "with",
            "why",
            "can",
            "does",
            "do",
            "explain",
            "please",
            "write",
            "a",
            "an",
            "which",
            "between",
            "difference",
            "give",
            "example",
            "using",
            "should",
            "my",
            "your",
            "you",
            "i",
            "it",
            "this",
            "that",
            "when",
            "where",
            "who",
            "from",
            "into",
            "about",
            "make",
            "create",
        ];
        let (mut id, mut en) = (0usize, 0usize);
        for word in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
        {
            if ID.contains(&word.as_str()) {
                id += 1;
            }
            if EN.contains(&word.as_str()) {
                en += 1;
            }
        }
        match id.cmp(&en) {
            std::cmp::Ordering::Greater => Self::Id,
            std::cmp::Ordering::Less => Self::En,
            std::cmp::Ordering::Equal => Self::Other,
        }
    }
}

/// Everything that determines whether two requests may share a response.
#[derive(Debug, Clone)]
pub struct CacheContext {
    pub tenant: TenantContext,
    /// Requested model alias, `auto` when the router decides.
    pub model: String,
    /// Operator-controlled version folded into every key (see config).
    pub model_version: String,
    pub task: TaskCategory,
    pub system_prompt_hash: String,
    /// Hash of generation parameters (max_tokens, temperature, top_p).
    pub params_hash: String,
    /// Hash of the conversation before the final user message (excl. system).
    pub conversation_hash: String,
    /// Exact identity of the whole request (all of the above + messages).
    pub request_hash: String,
    /// Final user message: the text embedded for semantic lookup.
    pub query_text: String,
    pub lang: Lang,
    /// Number of non-system messages.
    pub turns: usize,
    /// Whether the final message is from the user.
    pub ends_with_user: bool,
    pub stream: bool,
    /// All message contents, for sensitive-data screening.
    pub(crate) contents: Vec<String>,
}

#[derive(Serialize)]
struct RequestIdentity<'a> {
    schema: &'a str,
    model: &'a str,
    model_version: &'a str,
    task: &'a str,
    params: &'a str,
    messages: Vec<(&'a str, &'a str)>,
}

fn role_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

/// Stable textual form of an optional float (avoids `0.7` vs `0.70000005`).
fn fmt_f32(v: Option<f32>) -> String {
    v.map_or_else(|| "-".to_owned(), |x| format!("{x:.4}"))
}

impl CacheContext {
    pub fn from_request(
        tenant: TenantContext,
        req: &ChatCompletionRequest,
        model_version: &str,
        task: TaskCategory,
    ) -> Self {
        let model = req.model.clone().unwrap_or_else(|| "auto".to_owned());
        let system: Vec<&str> = req
            .messages
            .iter()
            .filter(|m| m.role == Role::System)
            .map(|m| m.content.as_str())
            .collect();
        let system_prompt_hash = sha256_hex(system.join("\u{1e}").as_bytes());

        let params = format!(
            "max_tokens={};temperature={};top_p={}",
            req.max_tokens
                .map_or_else(|| "-".to_owned(), |v| v.to_string()),
            fmt_f32(req.temperature),
            fmt_f32(req.top_p),
        );
        let params_hash = sha256_hex(params.as_bytes());

        let dialog: Vec<_> = req
            .messages
            .iter()
            .filter(|m| m.role != Role::System)
            .collect();
        let ends_with_user = dialog.last().is_some_and(|m| m.role == Role::User);
        let (history, query_text) = if ends_with_user {
            let (last, rest) = dialog
                .split_last()
                .map_or((None, &[][..]), |(l, r)| (Some(l), r));
            (
                rest.to_vec(),
                last.map(|m| m.content.trim().to_owned())
                    .unwrap_or_default(),
            )
        } else {
            (dialog.clone(), String::new())
        };
        let history_pairs: Vec<(&str, &str)> = history
            .iter()
            .map(|m| (role_str(m.role), m.content.as_str()))
            .collect();
        let conversation_hash = sha256_hex(
            serde_json::to_string(&history_pairs)
                .unwrap_or_default()
                .as_bytes(),
        );

        let identity = RequestIdentity {
            schema: KEY_SCHEMA,
            model: &model,
            model_version,
            task: task.as_str(),
            params: &params,
            messages: req
                .messages
                .iter()
                .map(|m| (role_str(m.role), m.content.as_str()))
                .collect(),
        };
        let request_hash = sha256_hex(
            serde_json::to_string(&identity)
                .unwrap_or_default()
                .as_bytes(),
        );

        Self {
            lang: Lang::detect(&query_text),
            tenant,
            model,
            model_version: model_version.to_owned(),
            task,
            system_prompt_hash,
            params_hash,
            conversation_hash,
            request_hash,
            query_text,
            turns: dialog.len(),
            ends_with_user,
            stream: req.stream,
            contents: req.messages.iter().map(|m| m.content.clone()).collect(),
        }
    }

    fn prefix(&self) -> String {
        format!("rift:{KEY_SCHEMA}:{}", self.tenant.tenant_id())
    }

    /// Per-tenant generation counter (bumped to invalidate a whole tenant).
    pub fn generation_key(&self) -> String {
        generation_key(self.tenant.tenant_id().as_str())
    }

    /// Redis key of the exact-cache entry for this request.
    pub fn exact_key(&self, generation: u64) -> String {
        format!(
            "{}:g{generation}:exact:{}",
            self.prefix(),
            self.request_hash
        )
    }

    /// Single-flight key: tenant-scoped and context-aware.
    pub fn flight_key(&self) -> String {
        format!("{}:{}", self.tenant.tenant_id(), self.request_hash)
    }

    /// Whether the request is a single user turn (optionally with system prompt).
    pub fn is_single_turn(&self) -> bool {
        self.turns == 1 && self.ends_with_user
    }
}

pub fn generation_key(tenant: &str) -> String {
    format!("rift:{KEY_SCHEMA}:{tenant}:gen")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tenant::TenantId;

    fn req(json: &str) -> ChatCompletionRequest {
        serde_json::from_str(json).unwrap()
    }

    fn ctx(tenant: &str, json: &str) -> CacheContext {
        CacheContext::from_request(
            TenantContext::development(TenantId::parse(tenant).unwrap()),
            &req(json),
            "v1",
            TaskCategory::General,
        )
    }

    const BASE: &str = r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Apa itu Rust?"}],"temperature":0.7}"#;

    #[test]
    fn keys_are_deterministic_and_tenant_scoped() {
        let a = ctx("t1", BASE);
        let b = ctx("t1", BASE);
        let other = ctx("t2", BASE);
        assert_eq!(a.request_hash, b.request_hash);
        assert_eq!(a.exact_key(0), b.exact_key(0));
        assert_ne!(a.exact_key(0), other.exact_key(0));
        assert_ne!(a.exact_key(0), a.exact_key(1));
        assert!(a.exact_key(3).starts_with("rift:v1:t1:g3:exact:"));
        assert_ne!(a.flight_key(), other.flight_key());
    }

    #[test]
    fn every_context_dimension_changes_identity() {
        let base = ctx("t1", BASE);
        let variants = [
            r#"{"messages":[{"role":"system","content":"S2"},{"role":"user","content":"Apa itu Rust?"}],"temperature":0.7}"#,
            r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Apa itu Rust?"}],"temperature":0.2}"#,
            r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Apa itu Rust?"}],"temperature":0.7,"max_tokens":10}"#,
            r#"{"model":"m2","messages":[{"role":"system","content":"S"},{"role":"user","content":"Apa itu Rust?"}],"temperature":0.7}"#,
            r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Apa itu Go?"}],"temperature":0.7}"#,
        ];
        for v in variants {
            assert_ne!(base.request_hash, ctx("t1", v).request_hash, "{v}");
        }
        let other_version = CacheContext::from_request(
            base.tenant.clone(),
            &req(BASE),
            "v2",
            TaskCategory::General,
        );
        assert_ne!(base.request_hash, other_version.request_hash);
    }

    #[test]
    fn conversation_context_is_captured() {
        let single = ctx("t1", BASE);
        assert!(single.is_single_turn());
        assert_eq!(single.query_text, "Apa itu Rust?");
        let multi = ctx(
            "t1",
            r#"{"messages":[{"role":"user","content":"Hai"},{"role":"assistant","content":"Halo"},{"role":"user","content":"Apa itu Rust?"}]}"#,
        );
        assert!(!multi.is_single_turn());
        assert_eq!(multi.query_text, "Apa itu Rust?");
        assert_ne!(single.conversation_hash, multi.conversation_hash);
    }

    #[test]
    fn language_detection() {
        assert_eq!(
            Lang::detect("Bagaimana cara membuat API di Rust?"),
            Lang::Id
        );
        assert_eq!(Lang::detect("How do I build an API in Rust?"), Lang::En);
        assert_eq!(Lang::detect("Rust"), Lang::Other);
    }
}
