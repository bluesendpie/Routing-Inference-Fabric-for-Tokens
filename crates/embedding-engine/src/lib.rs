//! Embedding engine for RIFT.
//!
//! * [`Embedder`] — synchronous, CPU-bound embedding backend (dyn-compatible).
//! * [`FastEmbedder`] — ONNX Runtime backend via FastEmbed (feature `fastembed`).
//! * [`EmbeddingService`] — async façade: loads the model once in the
//!   background, runs inference on the blocking pool with bounded concurrency
//!   and a timeout, and reports health.

mod model;
mod service;

#[cfg(feature = "fastembed")]
mod fastembed_backend;

pub use model::EmbeddingModelKind;
pub use service::{EmbeddingHealth, EmbeddingService, EmbeddingServiceConfig};

#[cfg(feature = "fastembed")]
pub use fastembed_backend::{FastEmbedConfig, FastEmbedder};

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum EmbeddingError {
    #[error("embedding model failed to load: {0}")]
    Load(String),
    #[error("embedding inference failed: {0}")]
    Inference(String),
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    Dimension { expected: usize, actual: usize },
    #[error("invalid embedding input: {0}")]
    InvalidInput(String),
    #[error("embedding engine unavailable: {0}")]
    Unavailable(String),
    #[error("embedding timed out")]
    Timeout,
}

/// A text embedding backend. Implementations are blocking (CPU-bound) and
/// must only be called from a blocking context (see [`EmbeddingService`]).
pub trait Embedder: Send + Sync + std::fmt::Debug {
    /// Stable identifier of the model (stored with cache entries).
    fn model_id(&self) -> &str;
    /// Output vector dimension.
    fn dimension(&self) -> usize;
    /// Embed a batch of texts. Returned vectors are L2-normalized.
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError>;
}

/// L2-normalize in place; zero vectors are left unchanged.
pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

/// Cosine similarity of two vectors (0.0 for mismatched or zero vectors).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_and_normalize() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
    }
}
