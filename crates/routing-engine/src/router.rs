//! The adaptive router: hard constraints first (reject with a reason), then
//! deterministic ranking. Every outcome carries a [`RoutingDecision`] that
//! explains what was chosen, what was rejected and why.

use std::collections::HashMap;

use serde::Serialize;

use crate::analysis::{Complexity, Privacy, RequestProfile};
use crate::cost::{CostEstimate, estimate_cost};
use crate::registry::{Location, ModelRegistry, ModelSpec};
use crate::resource::ResourceSnapshot;

/// Operator/tenant policy. Clients can only tighten it via request hints.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingPolicy {
    /// Tenant may use cloud models at all.
    pub cloud_allowed: bool,
    /// Requests flagged as containing sensitive data may go to cloud.
    pub sensitive_to_cloud: bool,
    /// Requests up to this complexity prefer local models.
    pub prefer_local_up_to: Complexity,
    /// Per-request cap on *estimated* cloud cost (USD).
    pub max_cost_usd_per_request: Option<f64>,
    pub allow_fallback: bool,
    /// Primary + fallbacks, hard bound on attempts.
    pub max_attempts: usize,
    /// If true a model below the needed complexity is rejected; otherwise it
    /// is only ranked after capable models.
    pub strict_capability: bool,
    pub local_max_queue: usize,
    pub local_min_free_ram_mb: Option<u64>,
}

impl Default for RoutingPolicy {
    fn default() -> Self {
        Self {
            cloud_allowed: true,
            sensitive_to_cloud: false,
            prefer_local_up_to: Complexity::Medium,
            max_cost_usd_per_request: None,
            allow_fallback: true,
            max_attempts: 2,
            strict_capability: false,
            local_max_queue: 8,
            local_min_free_ram_mb: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Availability {
    pub available: bool,
    pub reason: Option<String>,
}

impl Availability {
    pub fn up() -> Self {
        Self {
            available: true,
            reason: None,
        }
    }

    pub fn down(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            reason: Some(reason.into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasonCode {
    /// Client named a registry model explicitly.
    PinnedModel,
    LocalPreferred,
    ComplexityFavoursCloud,
    LocalIneligibleUsedCloud,
    CloudIneligibleUsedLocal,
    /// Privacy/tenant policy leaves local as the only legal destination.
    PrivacyRestrictedToLocal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectCode {
    Disabled,
    Unavailable,
    StreamingUnsupported,
    CloudNotAllowed,
    PrivacyLocalOnly,
    SensitiveContent,
    ContextTooLong,
    TaskUnsupported,
    CapabilityTooLow,
    DeadlineTooTight,
    ResourceSaturated,
    LowMemory,
    CostExceeded,
    PriceUnknown,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rejection {
    pub model: String,
    pub code: RejectCode,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteChoice {
    pub model_id: String,
    pub location: Location,
    pub provider: String,
    pub estimate: CostEstimate,
    /// Model is below the needed complexity (only when capability is non-strict).
    pub best_effort_capability: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RoutingDecision {
    pub primary: RouteChoice,
    pub fallbacks: Vec<RouteChoice>,
    pub reason: ReasonCode,
    pub rejected: Vec<Rejection>,
    #[serde(skip)]
    pub profile: RequestProfile,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RoutingError {
    #[error("unknown model `{0}`")]
    UnknownModel(String),
    #[error("no eligible model")]
    NoEligibleModel {
        rejected: Vec<Rejection>,
        /// True when cloud was excluded for privacy/tenant reasons and nothing local qualified.
        privacy_blocked: bool,
    },
}

#[derive(Debug, Clone)]
pub struct Router {
    registry: ModelRegistry,
}

struct Candidate<'a> {
    spec: &'a ModelSpec,
    estimate: CostEstimate,
    capable: bool,
}

impl Router {
    pub fn new(registry: ModelRegistry) -> Self {
        Self { registry }
    }

    pub fn registry(&self) -> &ModelRegistry {
        &self.registry
    }

    /// `requested`: the client's `model` (`None`/`"auto"` = router chooses).
    pub fn decide(
        &self,
        profile: &RequestProfile,
        requested: Option<&str>,
        policy: &RoutingPolicy,
        resources: &ResourceSnapshot,
        availability: &HashMap<String, Availability>,
    ) -> Result<RoutingDecision, RoutingError> {
        let pinned = match requested {
            None => None,
            Some(m) if m.eq_ignore_ascii_case("auto") => None,
            Some(m) => Some(
                self.registry
                    .get(m)
                    .ok_or_else(|| RoutingError::UnknownModel(m.to_owned()))?,
            ),
        };
        let pool: Vec<&ModelSpec> = match pinned {
            Some(spec) => vec![spec],
            None => self.registry.models().iter().collect(),
        };

        let mut rejected = Vec::new();
        let mut eligible: Vec<Candidate> = Vec::new();
        for spec in pool {
            match self.check(spec, profile, policy, resources, availability) {
                Ok(c) => eligible.push(c),
                Err(r) => rejected.push(r),
            }
        }

        let privacy_local_only = profile.hints.privacy == Privacy::LocalOnly
            || (profile.sensitive && !policy.sensitive_to_cloud)
            || !policy.cloud_allowed;
        if eligible.is_empty() {
            let privacy_blocked = rejected.iter().any(|r| {
                matches!(
                    r.code,
                    RejectCode::CloudNotAllowed
                        | RejectCode::PrivacyLocalOnly
                        | RejectCode::SensitiveContent
                )
            });
            return Err(RoutingError::NoEligibleModel {
                rejected,
                privacy_blocked,
            });
        }

        let prefers_local = profile.complexity <= policy.prefer_local_up_to;
        let rank = |c: &Candidate| {
            let loc = match (c.spec.location, prefers_local) {
                (Location::Local, true) | (Location::Cloud, false) => 0u8,
                _ => 1,
            };
            (
                u8::from(!c.capable),
                loc,
                c.estimate.estimated_usd.unwrap_or(f64::INFINITY),
                c.spec.expected_latency_ms.unwrap_or(u64::MAX),
                c.spec.id.clone(),
            )
        };
        eligible.sort_by(|a, b| {
            let (ka, kb) = (rank(a), rank(b));
            ka.0.cmp(&kb.0)
                .then(ka.1.cmp(&kb.1))
                .then(ka.2.total_cmp(&kb.2))
                .then(ka.3.cmp(&kb.3))
                .then(ka.4.cmp(&kb.4))
        });

        let choice = |c: &Candidate| RouteChoice {
            model_id: c.spec.id.clone(),
            location: c.spec.location,
            provider: c.spec.provider.clone(),
            estimate: c.estimate.clone(),
            best_effort_capability: !c.capable,
        };
        let primary = &eligible[0];
        let any_other_location = eligible
            .iter()
            .any(|c| c.spec.location != primary.spec.location);
        let reason = if pinned.is_some() {
            ReasonCode::PinnedModel
        } else if primary.spec.location == Location::Local && privacy_local_only {
            ReasonCode::PrivacyRestrictedToLocal
        } else {
            match (primary.spec.location, prefers_local) {
                (Location::Local, true) => ReasonCode::LocalPreferred,
                (Location::Cloud, false) => ReasonCode::ComplexityFavoursCloud,
                (Location::Cloud, true) => ReasonCode::LocalIneligibleUsedCloud,
                (Location::Local, false) => ReasonCode::CloudIneligibleUsedLocal,
            }
        };
        let _ = any_other_location;

        let fallbacks = if policy.allow_fallback && pinned.is_none() {
            eligible[1..]
                .iter()
                .take(policy.max_attempts.saturating_sub(1))
                .map(choice)
                .collect()
        } else {
            Vec::new()
        };

        Ok(RoutingDecision {
            primary: choice(primary),
            fallbacks,
            reason,
            rejected,
            profile: profile.clone(),
        })
    }

    fn check<'a>(
        &self,
        spec: &'a ModelSpec,
        p: &RequestProfile,
        policy: &RoutingPolicy,
        res: &ResourceSnapshot,
        availability: &HashMap<String, Availability>,
    ) -> Result<Candidate<'a>, Rejection> {
        let rej = |code, detail: String| Rejection {
            model: spec.id.clone(),
            code,
            detail,
        };
        if !spec.enabled {
            return Err(rej(RejectCode::Disabled, "disabled in registry".into()));
        }
        match availability.get(&spec.id) {
            Some(a) if a.available => {}
            Some(a) => {
                return Err(rej(
                    RejectCode::Unavailable,
                    a.reason.clone().unwrap_or_else(|| "unavailable".into()),
                ));
            }
            None => {
                return Err(rej(
                    RejectCode::Unavailable,
                    "availability not reported".into(),
                ));
            }
        }
        if p.stream && !spec.supports_streaming {
            return Err(rej(
                RejectCode::StreamingUnsupported,
                "model cannot stream".into(),
            ));
        }
        if spec.location == Location::Cloud {
            if !policy.cloud_allowed {
                return Err(rej(
                    RejectCode::CloudNotAllowed,
                    "tenant policy forbids cloud".into(),
                ));
            }
            if p.hints.privacy == Privacy::LocalOnly {
                return Err(rej(
                    RejectCode::PrivacyLocalOnly,
                    "request is local-only".into(),
                ));
            }
            if p.sensitive && !policy.sensitive_to_cloud {
                return Err(rej(
                    RejectCode::SensitiveContent,
                    format!(
                        "sensitive content ({}) may not leave local",
                        p.sensitive_signals.join(",")
                    ),
                ));
            }
        }
        let out = p.est_output_tokens.min(spec.max_output_tokens);
        if u64::from(p.est_input_tokens) + u64::from(out) > u64::from(spec.context_tokens) {
            return Err(rej(
                RejectCode::ContextTooLong,
                format!(
                    "~{} in + {} out > {} context",
                    p.est_input_tokens, out, spec.context_tokens
                ),
            ));
        }
        if !spec.supports_task(p.task) {
            return Err(rej(
                RejectCode::TaskUnsupported,
                format!("task {:?}", p.task),
            ));
        }
        let capable = spec.max_complexity >= p.complexity;
        if !capable && policy.strict_capability {
            return Err(rej(
                RejectCode::CapabilityTooLow,
                format!("{:?} < required {:?}", spec.max_complexity, p.complexity),
            ));
        }
        if let (Some(deadline), Some(expected)) = (p.hints.deadline_ms, spec.expected_latency_ms) {
            if expected > deadline {
                return Err(rej(
                    RejectCode::DeadlineTooTight,
                    format!("expected ~{expected} ms > deadline {deadline} ms"),
                ));
            }
        }
        if spec.location == Location::Local {
            let cap = res.local_max_concurrent + policy.local_max_queue;
            if res.local_max_concurrent > 0 && res.local_inflight + res.local_queued >= cap {
                return Err(rej(
                    RejectCode::ResourceSaturated,
                    format!(
                        "{} in flight + {} queued >= {cap}",
                        res.local_inflight, res.local_queued
                    ),
                ));
            }
            if let (Some(min), Some(free)) = (policy.local_min_free_ram_mb, res.ram_available_mb) {
                if free < min {
                    return Err(rej(
                        RejectCode::LowMemory,
                        format!("{free} MB free < {min} MB required"),
                    ));
                }
            }
        }
        let estimate = estimate_cost(spec, p.est_input_tokens, p.est_output_tokens);
        if spec.location == Location::Cloud {
            if let Some(cap) = policy.max_cost_usd_per_request {
                match estimate.estimated_usd {
                    None => {
                        return Err(rej(
                            RejectCode::PriceUnknown,
                            "cost cap set but price unknown".into(),
                        ));
                    }
                    Some(c) if c > cap => {
                        return Err(rej(
                            RejectCode::CostExceeded,
                            format!("~${c:.6} > cap ${cap:.6}"),
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        Ok(Candidate {
            spec,
            estimate,
            capable,
        })
    }
}

#[cfg(test)]
mod tests {
    use rift_common::api::{ChatMessage, Role};

    use super::*;
    use crate::analysis::{RequestHints, analyze};

    const REG: &str = r#"{"models":[
      {"id":"local-small","provider":"llama.cpp","location":"local","backend":"llama","upstream_model":"l","max_complexity":"medium","context_tokens":4096,"max_output_tokens":1024,"expected_latency_ms":3000},
      {"id":"cloud-big","provider":"openrouter","location":"cloud","backend":"litellm","upstream_model":"c","max_complexity":"high","context_tokens":128000,"max_output_tokens":8192,"price":{"input_per_mtok_usd":1.0,"output_per_mtok_usd":4.0}}
    ]}"#;

    fn router() -> Router {
        Router::new(ModelRegistry::from_json(REG).unwrap())
    }

    fn all_up() -> HashMap<String, Availability> {
        ["local-small", "cloud-big"]
            .iter()
            .map(|m| ((*m).to_owned(), Availability::up()))
            .collect()
    }

    fn profile(text: &str) -> RequestProfile {
        profile_with(text, RequestHints::default())
    }

    fn profile_with(text: &str, hints: RequestHints) -> RequestProfile {
        let msgs = vec![ChatMessage {
            role: Role::User,
            content: text.into(),
        }];
        analyze(&msgs, Some(128), false, hints)
    }

    fn res() -> ResourceSnapshot {
        ResourceSnapshot {
            local_max_concurrent: 1,
            ..Default::default()
        }
    }

    const HARD: &str =
        "Analyze and compare these two architecture designs step by step:\n```rust\nfn a(){}\n```";

    #[test]
    fn simple_request_prefers_local_with_cloud_fallback() {
        let d = router()
            .decide(
                &profile("Halo"),
                None,
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap();
        assert_eq!(d.primary.model_id, "local-small");
        assert_eq!(d.reason, ReasonCode::LocalPreferred);
        assert_eq!(d.fallbacks.len(), 1);
        assert_eq!(d.fallbacks[0].model_id, "cloud-big");
    }

    #[test]
    fn complex_request_goes_to_cloud() {
        let d = router()
            .decide(
                &profile(HARD),
                Some("auto"),
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap();
        assert_eq!(d.primary.model_id, "cloud-big");
        assert_eq!(d.reason, ReasonCode::ComplexityFavoursCloud);
        assert!(d.primary.estimate.estimated_usd.is_some());
    }

    #[test]
    fn local_down_routes_simple_request_to_cloud() {
        let mut a = all_up();
        a.insert("local-small".into(), Availability::down("circuit open"));
        let d = router()
            .decide(
                &profile("Halo"),
                None,
                &RoutingPolicy::default(),
                &res(),
                &a,
            )
            .unwrap();
        assert_eq!(d.primary.model_id, "cloud-big");
        assert_eq!(d.reason, ReasonCode::LocalIneligibleUsedCloud);
        assert!(
            d.rejected
                .iter()
                .any(|r| r.code == RejectCode::Unavailable && r.detail == "circuit open")
        );
        assert!(d.fallbacks.is_empty());
    }

    #[test]
    fn cloud_down_for_complex_request_uses_local_best_effort() {
        let mut a = all_up();
        a.insert("cloud-big".into(), Availability::down("x"));
        let d = router()
            .decide(&profile(HARD), None, &RoutingPolicy::default(), &res(), &a)
            .unwrap();
        assert_eq!(d.primary.model_id, "local-small");
        assert!(d.primary.best_effort_capability);
        assert_eq!(d.reason, ReasonCode::CloudIneligibleUsedLocal);
        let strict = RoutingPolicy {
            strict_capability: true,
            ..Default::default()
        };
        let err = router()
            .decide(&profile(HARD), None, &strict, &res(), &a)
            .unwrap_err();
        assert!(matches!(err, RoutingError::NoEligibleModel { .. }));
    }

    #[test]
    fn sensitive_content_never_goes_to_cloud() {
        let p = profile(&format!("{HARD}\nemail saya budi@example.com"));
        let d = router()
            .decide(&p, None, &RoutingPolicy::default(), &res(), &all_up())
            .unwrap();
        assert_eq!(d.primary.model_id, "local-small");
        assert_eq!(d.reason, ReasonCode::PrivacyRestrictedToLocal);
        assert!(d.fallbacks.is_empty());
        assert!(
            d.rejected
                .iter()
                .any(|r| r.code == RejectCode::SensitiveContent)
        );
        // Even a pinned cloud model is refused.
        let err = router()
            .decide(
                &p,
                Some("cloud-big"),
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            RoutingError::NoEligibleModel {
                privacy_blocked: true,
                ..
            }
        ));
        // Policy may explicitly permit it.
        let permissive = RoutingPolicy {
            sensitive_to_cloud: true,
            ..Default::default()
        };
        assert!(
            router()
                .decide(&p, Some("cloud-big"), &permissive, &res(), &all_up())
                .is_ok()
        );
    }

    #[test]
    fn client_can_tighten_but_tenant_policy_decides_cloud() {
        let local_only = RequestHints {
            privacy: Privacy::LocalOnly,
            ..Default::default()
        };
        let d = router()
            .decide(
                &profile_with(HARD, local_only),
                None,
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap();
        assert_eq!(d.primary.model_id, "local-small");
        let no_cloud = RoutingPolicy {
            cloud_allowed: false,
            ..Default::default()
        };
        let d = router()
            .decide(&profile(HARD), None, &no_cloud, &res(), &all_up())
            .unwrap();
        assert_eq!(d.primary.model_id, "local-small");
        assert!(
            d.rejected
                .iter()
                .any(|r| r.code == RejectCode::CloudNotAllowed)
        );
    }

    #[test]
    fn cost_cap_rejects_expensive_or_unpriced_cloud() {
        let tiny = RoutingPolicy {
            max_cost_usd_per_request: Some(1e-9),
            ..Default::default()
        };
        let d = router()
            .decide(&profile(HARD), None, &tiny, &res(), &all_up())
            .unwrap();
        assert_eq!(d.primary.model_id, "local-small");
        assert!(
            d.rejected
                .iter()
                .any(|r| r.code == RejectCode::CostExceeded)
        );
        let unpriced = REG.replace(
            r#","price":{"input_per_mtok_usd":1.0,"output_per_mtok_usd":4.0}"#,
            "",
        );
        let r = Router::new(ModelRegistry::from_json(&unpriced).unwrap());
        let d = r
            .decide(&profile(HARD), None, &tiny, &res(), &all_up())
            .unwrap();
        assert!(
            d.rejected
                .iter()
                .any(|x| x.code == RejectCode::PriceUnknown)
        );
    }

    #[test]
    fn saturated_local_and_low_ram_are_rejected() {
        let busy = ResourceSnapshot {
            local_inflight: 1,
            local_queued: 8,
            local_max_concurrent: 1,
            ..Default::default()
        };
        let d = router()
            .decide(
                &profile("Halo"),
                None,
                &RoutingPolicy::default(),
                &busy,
                &all_up(),
            )
            .unwrap();
        assert_eq!(d.primary.model_id, "cloud-big");
        assert!(
            d.rejected
                .iter()
                .any(|r| r.code == RejectCode::ResourceSaturated)
        );
        let low = ResourceSnapshot {
            ram_available_mb: Some(100),
            local_max_concurrent: 1,
            ..Default::default()
        };
        let pol = RoutingPolicy {
            local_min_free_ram_mb: Some(1024),
            ..Default::default()
        };
        let d = router()
            .decide(&profile("Halo"), None, &pol, &low, &all_up())
            .unwrap();
        assert!(d.rejected.iter().any(|r| r.code == RejectCode::LowMemory));
        // Unknown RAM must not block.
        let unknown = ResourceSnapshot {
            local_max_concurrent: 1,
            ..Default::default()
        };
        let d = router()
            .decide(&profile("Halo"), None, &pol, &unknown, &all_up())
            .unwrap();
        assert_eq!(d.primary.model_id, "local-small");
    }

    #[test]
    fn context_limit_excludes_small_model() {
        let d = router()
            .decide(
                &profile(&"kata ".repeat(5_000)),
                None,
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap();
        assert_eq!(d.primary.model_id, "cloud-big");
        assert!(
            d.rejected
                .iter()
                .any(|r| r.code == RejectCode::ContextTooLong)
        );
    }

    #[test]
    fn unknown_model_and_nothing_eligible_are_errors() {
        let err = router()
            .decide(
                &profile("x"),
                Some("gpt-nope"),
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap_err();
        assert_eq!(err, RoutingError::UnknownModel("gpt-nope".into()));
        let none = HashMap::new();
        let err = router()
            .decide(
                &profile("x"),
                None,
                &RoutingPolicy::default(),
                &res(),
                &none,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            RoutingError::NoEligibleModel {
                privacy_blocked: false,
                ..
            }
        ));
    }

    #[test]
    fn pinned_model_has_no_fallbacks_and_deadline_is_enforced() {
        let d = router()
            .decide(
                &profile("Halo"),
                Some("local-small"),
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap();
        assert_eq!(d.reason, ReasonCode::PinnedModel);
        assert!(d.fallbacks.is_empty());
        let tight = RequestHints {
            deadline_ms: Some(500),
            ..Default::default()
        };
        let d = router()
            .decide(
                &profile_with("Halo", tight),
                None,
                &RoutingPolicy::default(),
                &res(),
                &all_up(),
            )
            .unwrap();
        assert_eq!(
            d.primary.model_id, "cloud-big",
            "local expected 3000ms > 500ms deadline"
        );
    }

    #[test]
    fn max_attempts_and_fallback_flag_bound_the_chain() {
        let p = RoutingPolicy {
            allow_fallback: false,
            ..Default::default()
        };
        assert!(
            router()
                .decide(&profile("Halo"), None, &p, &res(), &all_up())
                .unwrap()
                .fallbacks
                .is_empty()
        );
        let p = RoutingPolicy {
            max_attempts: 1,
            ..Default::default()
        };
        assert!(
            router()
                .decide(&profile("Halo"), None, &p, &res(), &all_up())
                .unwrap()
                .fallbacks
                .is_empty()
        );
    }
}
