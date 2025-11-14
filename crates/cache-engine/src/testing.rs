//! Deterministic test doubles (not for production use).

use rift_embedding_engine::{Embedder, EmbeddingError, normalize};

/// Bag-of-words hashing embedder: texts sharing most words get high cosine
/// similarity. Deterministic, no model files, used by unit/API tests.
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    pub dimension: usize,
}

impl HashEmbedder {
    pub fn new(dimension: usize) -> Self {
        Self { dimension }
    }
}

impl Embedder for HashEmbedder {
    fn model_id(&self) -> &str {
        "test-hash-embedder"
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0f32; self.dimension];
                for word in t
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                {
                    let h = crate::sha256_hex(word.to_lowercase().as_bytes());
                    let idx = usize::from_str_radix(&h[..8], 16).unwrap_or(0) % self.dimension;
                    v[idx] += 1.0;
                }
                normalize(&mut v);
                v
            })
            .collect())
    }
}
