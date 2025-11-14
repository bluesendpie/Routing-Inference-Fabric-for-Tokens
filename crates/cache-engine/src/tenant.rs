//! Tenant identity used to isolate cache namespaces.
//!
//! Until authentication exists (Batch 3) the gateway uses one internal
//! development tenant from configuration. A client-supplied header is never
//! treated as an authenticated identity.

use serde::{Deserialize, Serialize};

use crate::CacheError;

/// Validated tenant id: 1-64 chars of `[a-z0-9_-]`, starting alphanumeric.
/// The charset makes it safe to embed in Redis keys and Qdrant filters.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TenantId(String);

impl TenantId {
    pub fn parse(raw: &str) -> Result<Self, CacheError> {
        let valid = (1..=64).contains(&raw.len())
            && raw.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
            && raw
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
        if valid {
            Ok(Self(raw.to_owned()))
        } else {
            Err(CacheError::InvalidTenant(format!(
                "{raw:?} (expected 1-64 chars of [a-z0-9_-])"
            )))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for TenantId {
    type Error = CacheError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<TenantId> for String {
    fn from(value: TenantId) -> Self {
        value.0
    }
}

impl std::fmt::Display for TenantId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// How the tenant identity was established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TenantSource {
    /// Internal development tenant from server configuration (no auth yet).
    Development,
}

/// Trusted tenant context. Constructed only by server-side code, never from
/// request data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantContext {
    tenant_id: TenantId,
    source: TenantSource,
}

impl TenantContext {
    pub fn development(tenant_id: TenantId) -> Self {
        Self {
            tenant_id,
            source: TenantSource::Development,
        }
    }

    pub fn tenant_id(&self) -> &TenantId {
        &self.tenant_id
    }

    pub fn source(&self) -> TenantSource {
        self.source
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenant_id_validation() {
        for ok in ["dev-local", "t1", "a_b-c", "0abc"] {
            assert!(TenantId::parse(ok).is_ok(), "{ok}");
        }
        for bad in ["", "-x", "UPPER", "a:b", "a*", "a b", &"x".repeat(65)] {
            assert!(TenantId::parse(bad).is_err(), "{bad}");
        }
        assert!(serde_json::from_str::<TenantId>("\"bad:id\"").is_err());
    }
}
