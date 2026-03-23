use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use hf_hub::api::sync::Api;
use tokenizers::Tokenizer;

use crate::error::AppError;

pub struct EmbeddingModel {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

// BertModel uses Tensors which are Arc-wrapped internally, so they are Send+Sync.
// Tokenizer is also Send+Sync. We assert this here.
unsafe impl Send for EmbeddingModel {}
unsafe impl Sync for EmbeddingModel {}

impl EmbeddingModel {
    pub fn load() -> Result<Self, AppError> {
        let api = Api::new().map_err(|e| AppError::TokenizerError(e.to_string()))?;
        let repo = api.model("sentence-transformers/all-MiniLM-L6-v2".to_string());

        let config_path = repo
            .get("config.json")
            .map_err(|e| AppError::TokenizerError(e.to_string()))?;
        let tokenizer_path = repo
            .get("tokenizer.json")
            .map_err(|e| AppError::TokenizerError(e.to_string()))?;
        let weights_path = repo
            .get("model.safetensors")
            .map_err(|e| AppError::TokenizerError(e.to_string()))?;

        let config: BertConfig =
            serde_json::from_str(&std::fs::read_to_string(&config_path)?)
                .map_err(|e| AppError::TokenizerError(e.to_string()))?;

        let device = Device::Cpu;

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                &[weights_path],
                candle_core::DType::F32,
                &device,
            )?
        };

        let model = BertModel::load(vb, &config)?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| AppError::TokenizerError(e.to_string()))?;

        tracing::info!("Model loaded on device: {:?}", device);

        Ok(Self {
            model,
            tokenizer,
            device,
        })
    }

    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, AppError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let batch_size = 64;
        let mut all_embeddings = Vec::with_capacity(texts.len());

        for batch in texts.chunks(batch_size) {
            let encodings: Vec<_> = batch
                .iter()
                .map(|text| {
                    self.tokenizer
                        .encode(text.as_str(), true)
                        .map_err(|e| AppError::TokenizerError(e.to_string()))
                })
                .collect::<Result<Vec<_>, _>>()?;

            let mut max_len = 0usize;
            for enc in &encodings {
                max_len = max_len.max(enc.get_ids().len().min(512));
            }

            let mut input_ids_flat = Vec::new();
            let mut attention_mask_flat = Vec::new();
            let mut token_type_ids_flat = Vec::new();

            for enc in &encodings {
                let ids = enc.get_ids();
                let mask = enc.get_attention_mask();
                let type_ids = enc.get_type_ids();
                let len = ids.len().min(512);

                let mut padded_ids = ids[..len].to_vec();
                let mut padded_mask = mask[..len].to_vec();
                let mut padded_type_ids = type_ids[..len].to_vec();

                padded_ids.resize(max_len, 0);
                padded_mask.resize(max_len, 0);
                padded_type_ids.resize(max_len, 0);

                input_ids_flat.extend_from_slice(&padded_ids);
                attention_mask_flat.extend_from_slice(&padded_mask);
                token_type_ids_flat.extend_from_slice(&padded_type_ids);
            }

            let batch_len = encodings.len();

            let input_ids =
                Tensor::new(input_ids_flat, &self.device)?.reshape((batch_len, max_len))?;
            let attention_mask =
                Tensor::new(attention_mask_flat, &self.device)?.reshape((batch_len, max_len))?;
            let token_type_ids =
                Tensor::new(token_type_ids_flat, &self.device)?.reshape((batch_len, max_len))?;

            // Forward pass
            let output = self
                .model
                .forward(&input_ids, &token_type_ids, Some(&attention_mask))?;

            // Mean pooling with attention mask
            let mask_f32 = attention_mask.to_dtype(candle_core::DType::F32)?;
            let mask_expanded = mask_f32.unsqueeze(2)?;
            let masked_output = output.broadcast_mul(&mask_expanded)?;
            let sum = masked_output.sum(1)?;
            let mask_sum = mask_expanded.sum(1)?;
            let mean_pooled = sum.broadcast_div(&mask_sum)?;

            // L2 normalize
            let norm = mean_pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
            let normalized = mean_pooled.broadcast_div(&norm)?;

            // Extract vectors
            for i in 0..batch_len {
                let vec = normalized.get(i)?.to_vec1::<f32>()?;
                all_embeddings.push(vec);
            }
        }

        Ok(all_embeddings)
    }

    pub fn embed_single(&self, text: &str) -> Result<Vec<f32>, AppError> {
        let texts = vec![text.to_string()];
        let mut results = self.embed_batch(&texts)?;
        Ok(results.remove(0))
    }
}
