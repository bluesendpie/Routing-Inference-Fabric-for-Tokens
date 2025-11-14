//! RIFT gateway library: router construction kept separate from process
//! startup so the HTTP surface can be tested in-process.

pub mod app;
pub mod bootstrap;
pub mod error;
pub mod inference;
pub mod routes;
pub mod telemetry;

pub use app::{AppState, build_router};
