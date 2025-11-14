//! Context-aware validation of a cached entry against the current request.
//! Runs on every hit (exact and semantic) as defense in depth: keys and
//! filters already scope lookups, but a stored entry must also prove it was
//! produced under a compatible context.

use rift_common::api::ChatCompletionResponse;
use serde::{Deserialize, Serialize};

use crate::context::CacheContext;

pub const ENTRY_SCHEMA: u32 = 1;

/// Value stored in the exact cache.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredEntry {
    pub schema: u32,
    pub tenant_id: String,
    pub generation: u64,
    pub model: String,
    pub model_version: String,
    pub task: String,
    pub system_prompt_hash: String,
    pub params_hash: String,
    pub conversation_hash: String,
    pub request_hash: String,
    pub lang: String,
    pub created_at: u64,
    pub expires_at: u64,
    pub response: ChatCompletionResponse,
}

impl StoredEntry {
    pub fn new(
        ctx: &CacheContext,
        generation: u64,
        now: u64,
        ttl_secs: u64,
        response: ChatCompletionResponse,
    ) -> Self {
        Self {
            schema: ENTRY_SCHEMA,
            tenant_id: ctx.tenant.tenant_id().as_str().to_owned(),
            generation,
            model: ctx.model.clone(),
            model_version: ctx.model_version.clone(),
            task: ctx.task.as_str().to_owned(),
            system_prompt_hash: ctx.system_prompt_hash.clone(),
            params_hash: ctx.params_hash.clone(),
            conversation_hash: ctx.conversation_hash.clone(),
            request_hash: ctx.request_hash.clone(),
            lang: ctx.lang.as_str().to_owned(),
            created_at: now,
            expires_at: now.saturating_add(ttl_secs),
            response,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    Exact,
    Semantic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationFailure {
    Schema,
    Tenant,
    Generation,
    Model,
    ModelVersion,
    Task,
    SystemPrompt,
    Params,
    Conversation,
    Request,
    Language,
    Expired,
}

pub fn validate(
    entry: &StoredEntry,
    ctx: &CacheContext,
    generation: u64,
    now: u64,
    kind: MatchKind,
) -> Result<(), ValidationFailure> {
    use ValidationFailure as F;
    let check = |ok: bool, f: F| if ok { Ok(()) } else { Err(f) };
    check(entry.schema == ENTRY_SCHEMA, F::Schema)?;
    check(
        entry.tenant_id == ctx.tenant.tenant_id().as_str(),
        F::Tenant,
    )?;
    check(entry.generation == generation, F::Generation)?;
    check(entry.model == ctx.model, F::Model)?;
    check(entry.model_version == ctx.model_version, F::ModelVersion)?;
    check(entry.task == ctx.task.as_str(), F::Task)?;
    check(
        entry.system_prompt_hash == ctx.system_prompt_hash,
        F::SystemPrompt,
    )?;
    check(entry.params_hash == ctx.params_hash, F::Params)?;
    check(
        entry.conversation_hash == ctx.conversation_hash,
        F::Conversation,
    )?;
    check(entry.expires_at > now, F::Expired)?;
    match kind {
        MatchKind::Exact => check(entry.request_hash == ctx.request_hash, F::Request),
        MatchKind::Semantic => check(entry.lang == ctx.lang.as_str(), F::Language),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::TaskCategory;
    use crate::tenant::{TenantContext, TenantId};

    fn ctx(tenant: &str, user: &str, temperature: f32) -> CacheContext {
        let req: rift_common::api::ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "messages": [{"role": "user", "content": user}],
                "temperature": temperature,
            }))
            .unwrap();
        CacheContext::from_request(
            TenantContext::development(TenantId::parse(tenant).unwrap()),
            &req,
            "v1",
            TaskCategory::General,
        )
    }

    fn entry_for(c: &CacheContext) -> StoredEntry {
        StoredEntry::new(c, 0, 100, 60, crate::policy::tests_support::response())
    }

    #[test]
    fn accepts_matching_context() {
        let c = ctx("t1", "Apa itu Rust?", 0.5);
        assert_eq!(
            validate(&entry_for(&c), &c, 0, 120, MatchKind::Exact),
            Ok(())
        );
    }

    #[test]
    fn rejects_every_incompatible_dimension() {
        let c = ctx("t1", "Apa itu Rust?", 0.5);
        let e = entry_for(&c);
        assert_eq!(
            validate(
                &e,
                &ctx("t2", "Apa itu Rust?", 0.5),
                0,
                120,
                MatchKind::Exact
            ),
            Err(ValidationFailure::Tenant)
        );
        assert_eq!(
            validate(&e, &c, 1, 120, MatchKind::Exact),
            Err(ValidationFailure::Generation)
        );
        assert_eq!(
            validate(&e, &c, 0, 160, MatchKind::Exact),
            Err(ValidationFailure::Expired)
        );
        assert_eq!(
            validate(
                &e,
                &ctx("t1", "Apa itu Rust?", 0.9),
                0,
                120,
                MatchKind::Exact
            ),
            Err(ValidationFailure::Params)
        );
        assert_eq!(
            validate(&e, &ctx("t1", "Apa itu Go?", 0.5), 0, 120, MatchKind::Exact),
            Err(ValidationFailure::Request)
        );
        // Semantic match tolerates different wording but not another language.
        assert_eq!(
            validate(
                &e,
                &ctx("t1", "Rust itu apa ya?", 0.5),
                0,
                120,
                MatchKind::Semantic
            ),
            Ok(())
        );
        assert_eq!(
            validate(
                &e,
                &ctx("t1", "What is Rust?", 0.5),
                0,
                120,
                MatchKind::Semantic
            ),
            Err(ValidationFailure::Language)
        );
        let mut tampered = e.clone();
        tampered.system_prompt_hash = "x".into();
        assert_eq!(
            validate(&tampered, &c, 0, 120, MatchKind::Exact),
            Err(ValidationFailure::SystemPrompt)
        );
        tampered = e.clone();
        tampered.model_version = "v0".into();
        assert_eq!(
            validate(&tampered, &c, 0, 120, MatchKind::Exact),
            Err(ValidationFailure::ModelVersion)
        );
    }
}
