//! Shared building blocks for RIFT: typed configuration and public API contracts.
//!
//! This crate is intentionally free of HTTP-framework dependencies so it can be
//! reused by the gateway, future engine crates, and tooling.

pub mod api;
pub mod config;

pub use config::{
    AppConfig, CacheConfig, ConfigError, InferenceConfig, LogConfig, LogFormat, Secret,
    ServerConfig,
};
