// SPDX-License-Identifier: GPL-3.0-only
//! The `config.json` of a Voxtral Realtime checkpoint, and the streaming
//! settings its `tekken.json` carries.
//!
//! Unlike [`crate::voxtral::config`], nothing here has a default: there is one
//! published checkpoint, and a config that leaves a key out is not one this
//! port was checked against.

use serde::Deserialize;

use crate::voxtral::config::{Activation, TextConfig};

/// The width of the decoder's time-conditioning bottleneck, which the Hugging
/// Face implementation hard-codes rather than reading from the config. The
/// checkpoint's own `params.json` says the same (`ada_rms_norm_t_cond_dim`).
const ADA_RMS_NORM_DIM: usize = 32;

/// `rope_parameters`, the form `transformers` 5 gives the rotary settings.
#[derive(Debug, Clone, Deserialize)]
struct RopeParameters {
    rope_theta: f64,
    rope_type: String,
}

impl RopeParameters {
    fn theta(&self, what: &str) -> anyhow::Result<f64> {
        anyhow::ensure!(
            self.rope_type == "default",
            "the {what}'s rope_type {:?} is not implemented",
            self.rope_type
        );
        Ok(self.rope_theta)
    }
}

/// The audio tower: a causal Whisper-sized encoder with rotary positions,
/// RMS norms, SwiGLU MLPs and a sliding attention window.
#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_mel_bins: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: Activation,
    /// Encoder frames a frame attends back to, itself included.
    pub sliding_window: usize,
    rope_parameters: RopeParameters,
    #[serde(skip)]
    pub rope_theta: f64,
}

/// The text decoder as the Hugging Face config spells it.
#[derive(Debug, Clone, Deserialize)]
struct RawTextConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    max_position_embeddings: usize,
    hidden_act: Activation,
    sliding_window: Option<usize>,
    tie_word_embeddings: bool,
    rope_parameters: RopeParameters,
}

#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    model_type: String,
    audio_config: EncoderConfig,
    text_config: RawTextConfig,
    projector_hidden_act: Activation,
    downsample_factor: usize,
    /// Mel frames per token.
    audio_length_per_tok: usize,
    default_num_delay_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct RealtimeConfig {
    pub audio_config: EncoderConfig,
    pub text_config: TextConfig,
    pub projector_hidden_act: Activation,
    /// Encoder frames folded into one token's embedding.
    pub downsample_factor: usize,
    /// Mel frames per token.
    pub audio_length_per_tok: usize,
    /// Tokens the text runs behind the audio when nothing else says; what
    /// the decoder is conditioned on.
    pub default_num_delay_tokens: usize,
}

impl RealtimeConfig {
    /// Whether `json` is a Voxtral Realtime config rather than a Voxtral one.
    pub fn is_realtime(json: &str) -> bool {
        #[derive(Deserialize)]
        struct ModelType {
            model_type: Option<String>,
        }
        serde_json::from_str::<ModelType>(json)
            .is_ok_and(|t| t.model_type.as_deref() == Some("voxtral_realtime"))
    }

    /// Parse a `config.json`, and check the shapes the port depends on agree
    /// with each other.
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let raw: RawConfig = serde_json::from_str(json)?;
        anyhow::ensure!(
            raw.model_type == "voxtral_realtime",
            "model_type {:?} is not voxtral_realtime",
            raw.model_type
        );
        let mut audio_config = raw.audio_config;
        audio_config.rope_theta = audio_config.rope_parameters.theta("audio tower")?;
        let t = raw.text_config;
        let text_config = TextConfig {
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            num_hidden_layers: t.num_hidden_layers,
            num_attention_heads: t.num_attention_heads,
            num_key_value_heads: t.num_key_value_heads,
            explicit_head_dim: Some(t.head_dim),
            rms_norm_eps: t.rms_norm_eps,
            rope_theta: t.rope_parameters.theta("decoder")?,
            max_position_embeddings: t.max_position_embeddings,
            hidden_act: t.hidden_act,
            attention_bias: false,
            tie_word_embeddings: t.tie_word_embeddings,
            rope_scaling: None,
            sliding_window: t.sliding_window,
            ada_rms_norm_dim: Some(ADA_RMS_NORM_DIM),
        };
        let config = Self {
            audio_config,
            text_config,
            projector_hidden_act: raw.projector_hidden_act,
            downsample_factor: raw.downsample_factor,
            audio_length_per_tok: raw.audio_length_per_tok,
            default_num_delay_tokens: raw.default_num_delay_tokens,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> anyhow::Result<()> {
        let a = &self.audio_config;
        let t = &self.text_config;
        anyhow::ensure!(
            a.num_attention_heads > 0 && a.num_key_value_heads == a.num_attention_heads,
            "the audio tower's {} key/value heads are not its {} query heads",
            a.num_key_value_heads,
            a.num_attention_heads
        );
        anyhow::ensure!(
            a.head_dim.is_multiple_of(2) && t.head_dim().is_multiple_of(2),
            "rotary positions need even head dimensions"
        );
        anyhow::ensure!(a.sliding_window > 0, "the audio tower's window is empty");
        anyhow::ensure!(
            t.sliding_window.is_none_or(|w| w > 0),
            "the decoder's window is empty"
        );
        anyhow::ensure!(
            t.num_key_value_heads > 0
                && t.num_attention_heads.is_multiple_of(t.num_key_value_heads),
            "{} query heads cannot be grouped over {} key/value heads",
            t.num_attention_heads,
            t.num_key_value_heads
        );
        anyhow::ensure!(
            t.tie_word_embeddings,
            "only a decoder whose head is its token embeddings is implemented"
        );
        // The tower's second convolution halves the mel frames, and the
        // projector folds `downsample_factor` of its frames into a token.
        anyhow::ensure!(
            self.downsample_factor > 0 && self.audio_length_per_tok == 2 * self.downsample_factor,
            "{} mel frames a token are not {} encoder frames",
            self.audio_length_per_tok,
            self.downsample_factor
        );
        Ok(())
    }

    /// Mel frames the audio tower reads per block of its attention: twice its
    /// window, since the second convolution halves them.
    pub fn mel_frames_per_block(&self) -> usize {
        2 * self.audio_config.sliding_window
    }
}

/// The streaming settings of `tekken.json`'s `audio` section, which the
/// tokenizer crate does not read.
#[derive(Debug, Clone, Copy)]
pub struct Streaming {
    /// Samples per token: the sample rate over the frame rate.
    pub samples_per_token: usize,
    /// Tokens of silence the clip is padded with on the left.
    pub left_pad_tokens: usize,
    /// Tokens the text runs behind the audio.
    pub delay_tokens: usize,
}

/// Tokens past the delay the clip is padded with on the right, so that the
/// last word is transcribed before the tokens run out: mistral-common's
/// `OFFLINE_STREAMING_BUFFER_TOKENS`.
pub const OFFLINE_BUFFER_TOKENS: usize = 10;

impl Streaming {
    /// Read the `audio` section of a `tekken.json`.
    pub fn from_tekken_json(json: &str) -> anyhow::Result<Self> {
        #[derive(Deserialize)]
        struct Spectrogram {
            hop_length: usize,
        }
        // The keys are the file's.
        #[allow(clippy::struct_field_names)]
        #[derive(Deserialize)]
        struct Audio {
            sampling_rate: usize,
            frame_rate: f64,
            audio_encoding_config: Spectrogram,
            transcription_delay_ms: Option<f64>,
            streaming_n_left_pad_tokens: Option<usize>,
            transcription_format: Option<String>,
        }
        #[derive(Deserialize)]
        struct Tekken {
            audio: Option<Audio>,
        }
        let tekken: Tekken = serde_json::from_str(json)?;
        let audio = tekken
            .audio
            .ok_or_else(|| anyhow::anyhow!("the tokenizer has no audio section"))?;
        anyhow::ensure!(
            audio.transcription_format.as_deref() == Some("streaming"),
            "the tokenizer's transcription format is {:?}, not streaming",
            audio.transcription_format
        );
        let delay_ms = audio
            .transcription_delay_ms
            .ok_or_else(|| anyhow::anyhow!("the tokenizer has no transcription delay"))?;
        let left_pad_tokens = audio
            .streaming_n_left_pad_tokens
            .ok_or_else(|| anyhow::anyhow!("the tokenizer has no left padding"))?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let samples_per_token = (audio.sampling_rate as f64 / audio.frame_rate) as usize;
        let hop = audio.audio_encoding_config.hop_length;
        anyhow::ensure!(
            hop > 0 && samples_per_token > 0 && samples_per_token.is_multiple_of(hop),
            "{samples_per_token} samples a token are not whole {hop}-sample hops"
        );
        // mistral-common's `get_num_delay_tokens`: the delay in samples, in
        // mel frames, rounded up to whole tokens.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let delay_samples = (delay_ms / 1000.0 * audio.sampling_rate as f64) as usize;
        let delay_frames = if delay_samples.is_multiple_of(hop) {
            delay_samples / hop
        } else {
            delay_samples.div_ceil(hop) - 1
        };
        let delay_tokens = delay_frames.div_ceil(samples_per_token / hop);
        Ok(Self {
            samples_per_token,
            left_pad_tokens,
            delay_tokens,
        })
    }

    /// Tokens of silence after the clip: the delay, the token the prompt
    /// opens with, and the buffer for a last long word.
    pub fn right_pad_tokens(&self) -> usize {
        self.delay_tokens + 1 + OFFLINE_BUFFER_TOKENS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint's `config.json`, verbatim.
    const SHIPPED: &str = r#"{
      "architectures": ["VoxtralRealtimeForConditionalGeneration"],
      "audio_config": {
        "activation_function": "gelu", "attention_dropout": 0.0, "head_dim": 64,
        "hidden_act": "silu", "hidden_size": 1280, "initializer_range": 0.02,
        "intermediate_size": 5120, "max_position_embeddings": 1500,
        "model_type": "voxtral_realtime_encoder", "num_attention_heads": 32,
        "num_hidden_layers": 32, "num_key_value_heads": 32, "num_mel_bins": 128,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        "sliding_window": 750, "vocab_size": 131072
      },
      "audio_length_per_tok": 8,
      "default_num_delay_tokens": 6,
      "downsample_factor": 4,
      "dtype": "bfloat16",
      "hidden_size": 3072,
      "model_type": "voxtral_realtime",
      "projector_hidden_act": "gelu",
      "text_config": {
        "attention_dropout": 0.0, "bos_token_id": 1, "eos_token_id": 2, "head_dim": 128,
        "hidden_act": "silu", "hidden_size": 3072, "initializer_range": 0.02,
        "intermediate_size": 9216, "max_position_embeddings": 131072,
        "model_type": "voxtral_realtime_text", "num_attention_heads": 32,
        "num_hidden_layers": 26, "num_key_value_heads": 8, "pad_token_id": null,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        "sliding_window": 8192, "tie_word_embeddings": true, "use_cache": true,
        "vocab_size": 131072
      },
      "transformers_version": "5.2.0.dev0"
    }"#;

    #[test]
    fn parses_the_shipped_config() {
        assert!(RealtimeConfig::is_realtime(SHIPPED));
        let cfg = RealtimeConfig::from_json(SHIPPED).unwrap();
        assert_eq!(cfg.audio_config.hidden_size, 1280);
        assert_eq!(cfg.audio_config.head_dim, 64);
        assert_eq!(cfg.audio_config.sliding_window, 750);
        assert!((cfg.audio_config.rope_theta - 1e6).abs() < 1.0);
        assert_eq!(cfg.audio_config.hidden_act, Activation::Silu);
        assert_eq!(cfg.text_config.num_hidden_layers, 26);
        assert_eq!(cfg.text_config.head_dim(), 128);
        assert_eq!(cfg.text_config.sliding_window, Some(8192));
        assert_eq!(cfg.text_config.ada_rms_norm_dim, Some(32));
        assert!((cfg.text_config.rope_theta - 1e6).abs() < 1.0);
        assert!(cfg.text_config.tie_word_embeddings);
        assert_eq!(cfg.default_num_delay_tokens, 6);
        assert_eq!(cfg.mel_frames_per_block(), 1500);
    }

    #[test]
    fn a_voxtral_config_is_not_realtime() {
        assert!(!RealtimeConfig::is_realtime(
            r#"{"audio_config":{},"text_config":{}}"#
        ));
        assert!(RealtimeConfig::from_json(r#"{"audio_config":{},"text_config":{}}"#).is_err());
    }

    #[test]
    fn a_scaled_rope_is_refused() {
        let scaled = SHIPPED.replacen(r#""rope_type": "default""#, r#""rope_type": "yarn""#, 1);
        let err = RealtimeConfig::from_json(&scaled).unwrap_err();
        assert!(err.to_string().contains("yarn"), "{err}");
    }

    /// The `audio` section of the checkpoint's `tekken.json`.
    #[test]
    fn reads_the_streaming_settings() {
        let streaming = Streaming::from_tekken_json(
            r#"{"config": {}, "audio": {"sampling_rate": 16000, "frame_rate": 12.5,
                "audio_encoding_config": {"num_mel_bins": 128, "hop_length": 160, "window_size": 400},
                "transcription_delay_ms": 480, "streaming_look_ahead_ms": 2.5,
                "streaming_look_back_ms": 52.5, "streaming_n_left_pad_tokens": 32,
                "transcription_format": "streaming"}}"#,
        )
        .unwrap();
        assert_eq!(streaming.samples_per_token, 1280);
        assert_eq!(streaming.left_pad_tokens, 32);
        assert_eq!(streaming.delay_tokens, 6);
        assert_eq!(streaming.right_pad_tokens(), 17);
    }

    #[test]
    fn a_tokenizer_without_streaming_is_refused() {
        let err = Streaming::from_tekken_json(
            r#"{"audio": {"sampling_rate": 16000, "frame_rate": 12.5,
                "audio_encoding_config": {"hop_length": 160}}}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("streaming"), "{err}");
        let err = Streaming::from_tekken_json(r#"{"config": {}}"#).unwrap_err();
        assert!(err.to_string().contains("audio"), "{err}");
    }
}
