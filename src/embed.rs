//! The embedding model: `intfloat/multilingual-e5-small`, run on the CPU
//! with candle. Every language it knows maps into one space, so a question
//! in one finds text in another.

use std::path::Path;

use anyhow::{Context as _, Result, anyhow};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

/// The model's revision this binary is made for.
pub const REVISION: &str = "614241f622f53c4eeff9890bdc4f31cfecc418b3";

/// Dimensions of a vector.
pub const DIMENSIONS: usize = 384;

/// Tokens the model reads of a text at most.
const MAX_TOKENS: usize = 512;

/// Texts embedded in one pass.
pub const BATCH: usize = 16;

/// What a text is to the model: e5 is trained with these prefixes.
#[derive(Clone, Copy)]
pub enum Role {
    Query,
    Passage,
}

/// What makes vectors of texts.
pub trait Embedder: Send {
    /// The unit vectors of `texts`, in order, of [`DIMENSIONS`] each.
    fn embed(&self, texts: &[&str], role: Role) -> Result<Vec<Vec<f32>>>;
}

pub struct Model {
    tokenizer: Tokenizer,
    bert: BertModel,
}

impl Model {
    /// The model in `dir`: its `config.json`, `tokenizer.json` and
    /// `model.safetensors`.
    pub fn load(dir: &Path) -> Result<Self> {
        // setup.sh says which revision it installed: another one's vectors
        // would be mixed with this one's in an index that says this one.
        if let Ok(revision) = std::fs::read_to_string(dir.join("revision"))
            && revision.trim() != REVISION
        {
            anyhow::bail!(
                "the model in {} is revision {}, not {REVISION}: install the setup.sh of this release",
                dir.display(),
                revision.trim()
            );
        }
        let raw = std::fs::read(dir.join("config.json")).context("reading config.json")?;
        let config: Config = serde_json::from_slice(&raw).context("parsing config.json")?;
        let hidden = serde_json::from_slice::<serde_json::Value>(&raw)?["hidden_size"].as_u64();
        if hidden != Some(DIMENSIONS as u64) {
            anyhow::bail!(
                "the model's vectors have {hidden:?} dimensions, not {DIMENSIONS}: is it multilingual-e5-small?"
            );
        }
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("reading tokenizer.json: {e}"))?;
        let pad_id = tokenizer.token_to_id("<pad>").unwrap_or(1);
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_id,
            pad_token: "<pad>".into(),
            ..PaddingParams::default()
        }));
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: MAX_TOKENS,
                ..TruncationParams::default()
            }))
            .map_err(|e| anyhow!("{e}"))?;
        // SAFETY: the file is the operator's, read-only to the agent, and
        // not changed while it is mapped.
        let weights = unsafe {
            VarBuilder::from_mmaped_safetensors(
                &[dir.join("model.safetensors")],
                DType::F32,
                &Device::Cpu,
            )
        }
        .context("reading model.safetensors")?;
        let bert = BertModel::load(weights, &config).context("loading the model")?;
        Ok(Self { tokenizer, bert })
    }
}

impl Embedder for Model {
    fn embed(&self, texts: &[&str], role: Role) -> Result<Vec<Vec<f32>>> {
        let prefix = match role {
            Role::Query => "query: ",
            Role::Passage => "passage: ",
        };
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(BATCH) {
            let inputs: Vec<String> = batch.iter().map(|t| format!("{prefix}{t}")).collect();
            let encoded = self
                .tokenizer
                .encode_batch(inputs, true)
                .map_err(|e| anyhow!("tokenizing: {e}"))?;
            let ids = encoded
                .iter()
                .map(|e| Tensor::new(e.get_ids(), &Device::Cpu))
                .collect::<candle_core::Result<Vec<_>>>()?;
            let mask = encoded
                .iter()
                .map(|e| Tensor::new(e.get_attention_mask(), &Device::Cpu))
                .collect::<candle_core::Result<Vec<_>>>()?;
            let ids = Tensor::stack(&ids, 0)?;
            let mask = Tensor::stack(&mask, 0)?;
            let types = ids.zeros_like()?;
            let hidden = self.bert.forward(&ids, &types, Some(&mask))?;
            // The mean of the tokens' states, padding left out, as a unit
            // vector.
            let weights = mask.to_dtype(DType::F32)?.unsqueeze(2)?;
            let summed = hidden.broadcast_mul(&weights)?.sum(1)?;
            let mean = summed.broadcast_div(&weights.sum(1)?)?;
            let norm = mean.sqr()?.sum_keepdim(1)?.sqrt()?;
            out.extend(mean.broadcast_div(&norm)?.to_vec2::<f32>()?);
        }
        Ok(out)
    }
}

/// A vector in a byte a dimension: each its share of the largest, times
/// 127, and the largest.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Quantized {
    pub values: Vec<i8>,
    pub scale: f32,
}

pub fn quantize(vector: &[f32]) -> Quantized {
    let largest = vector.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let scale = if largest > 0.0 { largest / 127.0 } else { 1.0 };
    Quantized {
        values: vector
            .iter()
            .map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8)
            .collect(),
        scale,
    }
}

/// The cosine of unit vector `query` and quantized unit vector `stored`.
pub fn similarity(query: &[f32], stored: &Quantized) -> f32 {
    query
        .iter()
        .zip(&stored.values)
        .map(|(q, s)| q * f32::from(*s))
        .sum::<f32>()
        * stored.scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quantized_vector_keeps_its_cosine() {
        let a: Vec<f32> = (0..DIMENSIONS)
            .map(|i| ((i * 7 % 13) as f32) - 6.0)
            .collect();
        let norm = a.iter().map(|v| v * v).sum::<f32>().sqrt();
        let a: Vec<f32> = a.iter().map(|v| v / norm).collect();
        assert!((similarity(&a, &quantize(&a)) - 1.0).abs() < 0.01);
        let b: Vec<f32> = a.iter().map(|v| -v).collect();
        assert!((similarity(&a, &quantize(&b)) + 1.0).abs() < 0.01);
    }

    /// Run with the model in `LANTING_SEMANTIC_MODEL` (a directory): a
    /// question in Chinese is nearer what was said in English about it
    /// than to another English sentence.
    #[test]
    #[ignore = "needs the model files"]
    fn a_question_finds_its_answer_in_another_language() {
        let dir = std::env::var("LANTING_SEMANTIC_MODEL").expect("LANTING_SEMANTIC_MODEL");
        let model = Model::load(Path::new(&dir)).expect("model");
        let question = model
            .embed(&["我 12 月那次出差是去哪里？"], Role::Query)
            .expect("embed");
        let passages = model
            .embed(
                &[
                    "From December 9 to 12 I'm in Rotterdam for a port logistics fair.",
                    "The staging database listens on port 6544.",
                ],
                Role::Passage,
            )
            .expect("embed");
        let near = similarity(&question[0], &quantize(&passages[0]));
        let far = similarity(&question[0], &quantize(&passages[1]));
        assert!(near > far, "{near} > {far}");
        assert!(
            near >= crate::index::MEANING_FLOOR,
            "{near}: the answer clears the floor a result by meaning alone must"
        );
    }
}
