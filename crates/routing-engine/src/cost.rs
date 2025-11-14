//! Cost representation. Three distinct notions are never mixed:
//! * `estimated_usd`   — computed from configured prices and token counts;
//! * `provider_reported_usd` — figure returned by the provider/proxy;
//! * actual billed spend — only the provider's invoice knows it; RIFT does
//!   not claim to measure it.
//!
//! Local inference is not free: when the operator configures an amortized
//! price it is used; otherwise cost is `None` ("unavailable") and wall time
//! is recorded as the consumed resource.

use serde::Serialize;

use crate::registry::{Location, ModelSpec, Price};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PriceBasis {
    /// Provider price list (cloud).
    Metered,
    /// Operator-supplied amortization assumption (local).
    Amortized,
    /// No price configured.
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSource {
    ProviderReported,
    Estimated,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CostEstimate {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub estimated_usd: Option<f64>,
    pub basis: PriceBasis,
}

fn usd(price: &Price, input: u32, output: u32) -> f64 {
    (f64::from(input) * price.input_per_mtok_usd + f64::from(output) * price.output_per_mtok_usd)
        / 1_000_000.0
}

fn basis(spec: &ModelSpec) -> PriceBasis {
    match (&spec.price, spec.location) {
        (None, _) => PriceBasis::Unavailable,
        (Some(_), Location::Cloud) => PriceBasis::Metered,
        (Some(_), Location::Local) => PriceBasis::Amortized,
    }
}

/// Pre-execution estimate. Output is a *budget* (worst case up to max_tokens).
pub fn estimate_cost(spec: &ModelSpec, input_tokens: u32, output_tokens: u32) -> CostEstimate {
    let output_tokens = output_tokens.min(spec.max_output_tokens);
    CostEstimate {
        input_tokens,
        output_tokens,
        estimated_usd: spec
            .price
            .as_ref()
            .map(|p| usd(p, input_tokens, output_tokens)),
        basis: basis(spec),
    }
}

/// Post-execution record for one request.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CostRecord {
    pub model: String,
    pub provider: String,
    pub location: Location,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub token_source: TokenSource,
    pub estimated_usd: Option<f64>,
    pub provider_reported_usd: Option<f64>,
    pub basis: PriceBasis,
    /// Local resource consumption: wall-clock time the runtime was busy.
    pub wall_ms: u64,
}

pub fn actual_cost(
    spec: &ModelSpec,
    input_tokens: u32,
    output_tokens: u32,
    token_source: TokenSource,
    provider_reported_usd: Option<f64>,
    wall_ms: u64,
) -> CostRecord {
    CostRecord {
        model: spec.id.clone(),
        provider: spec.provider.clone(),
        location: spec.location,
        input_tokens,
        output_tokens,
        token_source,
        estimated_usd: spec
            .price
            .as_ref()
            .map(|p| usd(p, input_tokens, output_tokens)),
        provider_reported_usd,
        basis: basis(spec),
        wall_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::Complexity;
    use crate::registry::ResourceNeeds;

    fn spec(price: Option<Price>, location: Location) -> ModelSpec {
        ModelSpec {
            id: "m".into(),
            provider: "p".into(),
            location,
            backend: "b".into(),
            upstream_model: "m".into(),
            max_complexity: Complexity::High,
            tasks: vec![],
            context_tokens: 8192,
            max_output_tokens: 1000,
            enabled: true,
            supports_streaming: true,
            price,
            resources: ResourceNeeds::default(),
            expected_latency_ms: None,
        }
    }

    fn price() -> Price {
        Price {
            input_per_mtok_usd: 1.0,
            output_per_mtok_usd: 3.0,
            note: String::new(),
        }
    }

    #[test]
    fn computes_from_configured_price() {
        let e = estimate_cost(&spec(Some(price()), Location::Cloud), 1_000_000, 500);
        assert_eq!(e.basis, PriceBasis::Metered);
        assert_eq!(e.output_tokens, 500);
        assert!((e.estimated_usd.unwrap() - 1.0015).abs() < 1e-9);
    }

    #[test]
    fn unknown_price_is_unavailable_not_zero() {
        let e = estimate_cost(&spec(None, Location::Local), 100, 100);
        assert_eq!(e.estimated_usd, None);
        assert_eq!(e.basis, PriceBasis::Unavailable);
    }

    #[test]
    fn local_amortized_price_is_labelled_and_output_is_capped() {
        let e = estimate_cost(&spec(Some(price()), Location::Local), 10, 99_999);
        assert_eq!(e.basis, PriceBasis::Amortized);
        assert_eq!(e.output_tokens, 1000);
    }

    #[test]
    fn record_keeps_estimate_and_reported_separate() {
        let r = actual_cost(
            &spec(Some(price()), Location::Cloud),
            10,
            20,
            TokenSource::ProviderReported,
            Some(0.5),
            42,
        );
        assert_eq!(r.provider_reported_usd, Some(0.5));
        assert!(r.estimated_usd.unwrap() < 0.001);
        assert_eq!(r.wall_ms, 42);
    }
}
