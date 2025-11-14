//! Adaptive routing for RIFT. Pure logic (no I/O except the optional Linux
//! host probe): classify a request, filter/rank models from the registry and
//! produce an explainable [`RoutingDecision`].
//!
//! The classifier is a deterministic, uncalibrated heuristic. No accuracy
//! claim is made until it is benchmarked (see docs/STATUS.md).

pub mod analysis;
pub mod cost;
pub mod registry;
pub mod resource;
pub mod router;

pub use analysis::{
    Complexity, Privacy, Quality, RequestHints, RequestProfile, TaskCategory, analyze,
};
pub use cost::{CostEstimate, CostRecord, PriceBasis, TokenSource, actual_cost, estimate_cost};
pub use registry::{Location, ModelRegistry, ModelSpec, Price, RegistryError, ResourceNeeds};
pub use resource::{HostProbe, HostSample, ResourceSnapshot};
pub use router::{
    Availability, ReasonCode, RejectCode, Rejection, RouteChoice, Router, RoutingDecision,
    RoutingError, RoutingPolicy,
};
