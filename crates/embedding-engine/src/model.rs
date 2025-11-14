//! Supported embedding models (all multilingual, incl. Indonesian + English).

use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmbeddingModelKind {
    /// `intfloat/multilingual-e5-small` — MIT, 384 dims, 100+ languages.
    MultilingualE5Small,
    /// `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
    /// (ONNX export `Xenova/...`) — Apache-2.0, 384 dims, 50+ languages.
    ParaphraseMultilingualMiniLmL12V2,
}

impl EmbeddingModelKind {
    pub const ALL: [Self; 2] = [
        Self::MultilingualE5Small,
        Self::ParaphraseMultilingualMiniLmL12V2,
    ];

    /// Configuration / cache-key identifier.
    pub fn id(self) -> &'static str {
        match self {
            Self::MultilingualE5Small => "multilingual-e5-small",
            Self::ParaphraseMultilingualMiniLmL12V2 => "paraphrase-multilingual-minilm-l12-v2",
        }
    }

    /// Hugging Face repository the ONNX weights are pulled from.
    pub fn hf_repo(self) -> &'static str {
        match self {
            Self::MultilingualE5Small => "intfloat/multilingual-e5-small",
            Self::ParaphraseMultilingualMiniLmL12V2 => {
                "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
            }
        }
    }

    /// Expected output dimension (verified against the loaded model at startup).
    pub fn dimension(self) -> usize {
        384
    }

    pub fn license(self) -> &'static str {
        match self {
            Self::MultilingualE5Small => "MIT",
            Self::ParaphraseMultilingualMiniLmL12V2 => "Apache-2.0",
        }
    }

    /// Input prefix required by the model's training recipe. E5 models expect
    /// `query: ` for symmetric (query-vs-query) similarity.
    pub fn input_prefix(self) -> &'static str {
        match self {
            Self::MultilingualE5Small => "query: ",
            Self::ParaphraseMultilingualMiniLmL12V2 => "",
        }
    }
}

impl FromStr for EmbeddingModelKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let wanted = s.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|m| m.id() == wanted)
            .ok_or_else(|| {
                let known: Vec<_> = Self::ALL.iter().map(|m| m.id()).collect();
                format!("unknown embedding model '{s}', expected one of {known:?}")
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_known_models_only() {
        for m in EmbeddingModelKind::ALL {
            assert_eq!(m.id().parse::<EmbeddingModelKind>().unwrap(), m);
        }
        assert!("bge-small-en".parse::<EmbeddingModelKind>().is_err());
    }
}
