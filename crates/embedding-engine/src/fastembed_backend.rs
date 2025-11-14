//! FastEmbed (ONNX Runtime, CPU) backend.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};

use crate::{Embedder, EmbeddingError, EmbeddingModelKind, normalize};

#[derive(Debug, Clone)]
pub struct FastEmbedConfig {
    pub model: EmbeddingModelKind,
    /// Persistent model cache (Hugging Face cache layout). Kept outside Git
    /// and outside application images.
    pub cache_dir: PathBuf,
    /// ONNX Runtime intra-op threads; keep low so inference does not starve
    /// the gateway.
    pub intra_threads: usize,
    /// When false, loading fails unless the model files are already cached.
    pub allow_download: bool,
    /// Tokenizer truncation length.
    pub max_length: usize,
}

impl FastEmbedConfig {
    pub fn new(model: EmbeddingModelKind, cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            model,
            cache_dir: cache_dir.into(),
            intra_threads: 2,
            allow_download: true,
            max_length: 512,
        }
    }
}

pub struct FastEmbedder {
    kind: EmbeddingModelKind,
    // `TextEmbedding::embed` needs `&mut self`; the mutex also serializes
    // ONNX sessions so CPU use stays bounded by `intra_threads`.
    inner: Mutex<TextEmbedding>,
}

impl std::fmt::Debug for FastEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastEmbedder")
            .field("model", &self.kind.id())
            .finish()
    }
}

fn to_fastembed(kind: EmbeddingModelKind) -> EmbeddingModel {
    match kind {
        EmbeddingModelKind::MultilingualE5Small => EmbeddingModel::MultilingualE5Small,
        EmbeddingModelKind::ParaphraseMultilingualMiniLmL12V2 => {
            EmbeddingModel::ParaphraseMLMiniLML12V2
        }
    }
}

impl FastEmbedder {
    /// Load the model (blocking; may download on first use when allowed) and
    /// verify the produced dimension matches the expected one.
    pub fn load(cfg: &FastEmbedConfig) -> Result<Self, EmbeddingError> {
        if !cfg.allow_download && !Self::is_cached(cfg.model, &cfg.cache_dir) {
            return Err(EmbeddingError::Load(format!(
                "model '{}' not found in {} and downloads are disabled",
                cfg.model.id(),
                cfg.cache_dir.display()
            )));
        }
        std::fs::create_dir_all(&cfg.cache_dir)
            .map_err(|e| EmbeddingError::Load(format!("cannot create cache dir: {e}")))?;

        let options = TextInitOptions::new(to_fastembed(cfg.model))
            .with_cache_dir(cfg.cache_dir.clone())
            .with_show_download_progress(false)
            .with_intra_threads(cfg.intra_threads.max(1))
            .with_max_length(cfg.max_length);
        let model =
            TextEmbedding::try_new(options).map_err(|e| EmbeddingError::Load(e.to_string()))?;
        let this = Self {
            kind: cfg.model,
            inner: Mutex::new(model),
        };

        let probe = this.embed(&["dimension probe".to_owned()])?;
        let actual = probe.first().map_or(0, Vec::len);
        if actual != cfg.model.dimension() {
            return Err(EmbeddingError::Dimension {
                expected: cfg.model.dimension(),
                actual,
            });
        }
        Ok(this)
    }

    /// Whether the model weights exist in the Hugging Face cache layout
    /// (`models--{org}--{name}/snapshots/<rev>/...onnx`).
    pub fn is_cached(kind: EmbeddingModelKind, cache_dir: &Path) -> bool {
        let repo_dir = cache_dir
            .join(format!("models--{}", kind.hf_repo().replace('/', "--")))
            .join("snapshots");
        let Ok(revisions) = std::fs::read_dir(repo_dir) else {
            return false;
        };
        revisions.flatten().any(|rev| {
            let p = rev.path();
            p.join("onnx/model.onnx").is_file() || p.join("model.onnx").is_file()
        })
    }
}

impl Embedder for FastEmbedder {
    fn model_id(&self) -> &str {
        self.kind.id()
    }

    fn dimension(&self) -> usize {
        self.kind.dimension()
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let prefix = self.kind.input_prefix();
        let inputs: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
        let mut model = self
            .inner
            .lock()
            .map_err(|_| EmbeddingError::Inference("embedding model lock poisoned".into()))?;
        let mut out = model
            .embed(&inputs, None)
            .map_err(|e| EmbeddingError::Inference(e.to_string()))?;
        out.iter_mut().for_each(|v| normalize(v));
        Ok(out)
    }
}
