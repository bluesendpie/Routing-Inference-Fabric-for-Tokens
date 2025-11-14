//! `GET /v1/rift/status`: real routing/runtime state for dashboards and
//! future GUIs. Contains no prompt content or secrets. Unauthenticated until
//! Batch 3; the gateway is bound to loopback by default.

use axum::Json;
use axum::extract::State;
use serde_json::{Value, json};

use crate::app::AppState;

pub async fn status(State(state): State<AppState>) -> Json<Value> {
    let inference = match &state.hub {
        Some(hub) => {
            let mut v = serde_json::to_value(hub.status().await).unwrap_or(Value::Null);
            if let Some(o) = v.as_object_mut() {
                o.insert("enabled".to_owned(), Value::Bool(true));
            }
            v
        }
        None => json!({"enabled": false}),
    };
    let cache = match &state.cache {
        Some(c) => {
            let s = c.stats();
            json!({
                "enabled": true,
                "lookups": s.lookups, "exact_hits": s.exact_hits, "semantic_hits": s.semantic_hits,
                "misses": s.misses, "stores": s.stores, "backend_errors": s.backend_errors,
            })
        }
        None => json!({"enabled": false}),
    };
    Json(json!({
        "service": "rift-gateway",
        "version": env!("CARGO_PKG_VERSION"),
        "inference": inference,
        "cache": cache,
    }))
}
