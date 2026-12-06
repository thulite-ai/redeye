//! Shared fixtures of the pre-quantized checkpoint tests:
//! synthetic encoders and heads, a deterministic writer of a
//! model's tensors into `.safetensors` shards (a Q8 layer as its `I8` weight
//! and `F32` `.q8_scale`, a binary32 one as `F32`; `ModernBERT`'s query, key
//! and value fused as `Wqkv` and its gate and up as `Wi`), the shards'
//! manifest, and the loaders that read the names back. Read in place by
//! `crates/native-model/tests/encoder_bundle.rs` and by
//! `drivers/native-model-kernels`' bundle tests: one copy. Synthetic weights
//! only.
#![allow(
    dead_code,
    reason = "each includer uses its own subset of the fixtures"
)]

use redeye_model::encoder::{
    AffineNorm, ClassifierHead, EncoderArch, EncoderConfig, EncoderError, EncoderLayer,
    EncoderModel, EncoderWeights, HEAD_NORM_EPS, HeadTrunk, MultiHeadClassifier, MultiHeadModel,
    NamedHead, OptionHead, OptionModel, Projection, Q8_SCALE_SUFFIX, WeightLoadMode,
    load_linear_as, load_linear_slice_as, load_vector,
};
use redeye_model::encoder_bundle::shard_digest;
use redeye_model::quant_i8::LinearLayer;
use redeye_model::safetensors::{Dtype, ShardSet, TensorSpec, encode_safetensors};

/// `SplitMix64` over a counter.
pub(crate) struct Gen(pub(crate) u64);

impl Gen {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in [-`scale`, `scale`), 24 bits of it.
    pub(crate) fn moderate(&mut self, scale: f32) -> f32 {
        let unit = (self.next() >> 40) as f32 / (1_u64 << 24) as f32;
        (unit * 2.0 - 1.0) * scale
    }

    pub(crate) fn values(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.moderate(scale)).collect()
    }

    pub(crate) fn norm(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 1.0 + self.moderate(0.2)).collect()
    }

    pub(crate) fn linear(&mut self, rows: usize, cols: usize, bias: bool) -> LinearLayer {
        let scale = 1.5 / (cols as f32).sqrt();
        let w = self.values(rows * cols, scale);
        let b = bias.then(|| self.values(rows, 0.1));
        LinearLayer::f32(w, b, rows, cols).unwrap()
    }

    pub(crate) fn affine(&mut self, n: usize) -> AffineNorm {
        AffineNorm {
            weight: self.norm(n),
            bias: self.values(n, 0.1),
            eps: HEAD_NORM_EPS,
        }
    }

    pub(crate) fn projection(&mut self, input: usize, inner: usize, out: usize) -> Projection {
        Projection {
            norm: self.affine(input),
            first: self.linear(inner, input, true),
            second: self.linear(out, inner, true),
        }
    }
}

/// An encoder's widths.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Widths {
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) inter: usize,
}

/// Not a multiple of 64 (36 and 50), and multiples of it (64 and 128).
pub(crate) const WIDTHS: [Widths; 2] = [
    Widths {
        hidden: 36,
        heads: 3,
        head_dim: 12,
        inter: 50,
    },
    Widths {
        hidden: 64,
        heads: 4,
        head_dim: 16,
        inter: 128,
    },
];

pub(crate) const VOCAB: usize = 40;
pub(crate) const SEQUENCES: [&[u32]; 3] = [
    &[3],
    &[1, 7, 22, 5, 9],
    &[0, 39, 12, 12, 4, 31, 8, 17, 26, 2, 11, 35, 6],
];

/// A synthetic encoder: `UltraBERT` (biases, a pre-attention norm in every
/// layer) or `ModernBERT` (no biases, an embedding norm, the first layer
/// without a pre-attention norm); a local layer, then a global one.
pub(crate) fn encoder(g: &mut Gen, arch: EncoderArch, w: Widths) -> EncoderModel {
    let modern = arch == EncoderArch::ModernBert;
    let h = w.hidden;
    let config = EncoderConfig {
        arch,
        vocab_size: VOCAB,
        hidden_size: h,
        num_layers: 2,
        num_heads: w.heads,
        head_dim: w.head_dim,
        intermediate_size: w.inter,
        norm_eps: if modern { 1e-5 } else { 1e-6 },
        layer_window_radii: vec![Some(2), None],
        layer_rope_theta: vec![10_000.0, 160_000.0],
        max_seq_len: 16,
    };
    let embeddings = g.values(VOCAB * h, 1.0);
    let embedding_norm = modern.then(|| g.norm(h));
    let layers = (0..2)
        .map(|l| EncoderLayer {
            pre_attn_norm: (!(modern && l == 0)).then(|| g.norm(h)),
            query: g.linear(h, h, !modern),
            key: g.linear(h, h, !modern),
            value: g.linear(h, h, !modern),
            output: g.linear(h, h, !modern),
            mlp_norm: g.norm(h),
            gate: g.linear(w.inter, h, !modern),
            up: g.linear(w.inter, h, !modern),
            down: g.linear(h, w.inter, !modern),
        })
        .collect();
    let final_norm = g.norm(h);
    EncoderModel::new(
        config,
        EncoderWeights {
            embeddings,
            embedding_norm,
            layers,
            final_norm,
        },
    )
    .unwrap()
}

/// `UltraBERT` behind the unified `V1+A2` trunk (heads "v1" and "a2"), and
/// again with per-head reads of the pooled vector ("lin", a linear head, and
/// "mlp", a `LayerNorm -> Linear -> GELU -> Linear` head).
pub(crate) fn ultra(g: &mut Gen, w: Widths) -> [MultiHeadModel; 2] {
    let h = w.hidden;
    let enc = encoder(g, EncoderArch::UltraBert, w);
    let trunk = HeadTrunk {
        dense: g.linear(h, h, true),
        norm: g.affine(h),
    };
    let heads = vec![
        NamedHead {
            name: "v1".into(),
            head: ClassifierHead::Linear(g.linear(3, h, true)),
        },
        NamedHead {
            name: "a2".into(),
            head: ClassifierHead::Linear(g.linear(2, h, true)),
        },
    ];
    let with_trunk = MultiHeadModel::new(
        enc.clone(),
        MultiHeadClassifier::with_trunk(h, trunk, heads).unwrap(),
    )
    .unwrap();
    let plain_heads = vec![
        NamedHead {
            name: "lin".into(),
            head: ClassifierHead::Linear(g.linear(5, h, true)),
        },
        NamedHead {
            name: "mlp".into(),
            head: ClassifierHead::Mlp(g.projection(h, 20, 3)),
        },
    ];
    let plain =
        MultiHeadModel::new(enc, MultiHeadClassifier::new(h, plain_heads).unwrap()).unwrap();
    [with_trunk, plain]
}

/// `ModernBERT` with an option head (projection width 20, inner widths 24
/// and 12).
pub(crate) fn modern(g: &mut Gen, w: Widths) -> OptionModel {
    let h = w.hidden;
    let p = 20;
    let enc = encoder(g, EncoderArch::ModernBert, w);
    let head = OptionHead::new(
        h,
        g.projection(h, 24, p),
        g.projection(h, 12, p),
        g.linear(p, 4 * p, true),
        g.linear(1, p, true),
        HEAD_NORM_EPS,
    )
    .unwrap();
    OptionModel::new(enc, head).unwrap()
}

// ---------------------------------------------------------------------------
// The writer.
// ---------------------------------------------------------------------------

/// One tensor to write.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Named {
    pub(crate) name: String,
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) bytes: Vec<u8>,
}

pub(crate) fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) fn i8_bytes(v: &[i8]) -> Vec<u8> {
    v.iter().map(|x| x.to_le_bytes()[0]).collect()
}

fn vector(out: &mut Vec<Named>, name: &str, v: &[f32]) {
    out.push(Named {
        name: name.into(),
        dtype: Dtype::F32,
        shape: vec![v.len()],
        bytes: f32_bytes(v),
    });
}

/// `name.weight` (`F32`, or `I8` and `name.weight.q8_scale`) and
/// `name.bias` if there is one, the parts' rows concatenated in order: one
/// part is a plain layer, several a fused one. The parts are all binary32
/// or all Q8.
fn fused(out: &mut Vec<Named>, name: &str, parts: &[&LinearLayer]) {
    let cols = parts[0].cols();
    let rows: usize = parts.iter().map(|p| p.rows()).sum();
    let weight = format!("{name}.weight");
    if parts[0].is_q8() {
        let mut w = Vec::new();
        let mut s = Vec::new();
        for p in parts {
            let LinearLayer::Q8 { matrix, .. } = p else {
                panic!("{name}: mixed parts");
            };
            assert_eq!(matrix.cols(), cols, "{name}");
            w.extend(i8_bytes(matrix.weights()));
            s.extend(f32_bytes(matrix.scales()));
        }
        out.push(Named {
            name: format!("{weight}{Q8_SCALE_SUFFIX}"),
            dtype: Dtype::F32,
            shape: vec![rows],
            bytes: s,
        });
        out.push(Named {
            name: weight,
            dtype: Dtype::I8,
            shape: vec![rows, cols],
            bytes: w,
        });
    } else {
        let mut w = Vec::new();
        for p in parts {
            let LinearLayer::F32 { matrix, .. } = p else {
                panic!("{name}: mixed parts");
            };
            assert_eq!(matrix.cols(), cols, "{name}");
            w.extend(f32_bytes(matrix.weights()));
        }
        out.push(Named {
            name: weight,
            dtype: Dtype::F32,
            shape: vec![rows, cols],
            bytes: w,
        });
    }
    if parts.iter().all(|p| p.bias().is_some()) {
        let b: Vec<f32> = parts
            .iter()
            .flat_map(|p| p.bias().unwrap().to_vec())
            .collect();
        vector(out, &format!("{name}.bias"), &b);
    } else {
        assert!(
            parts.iter().all(|p| p.bias().is_none()),
            "{name}: mixed biases"
        );
    }
}

fn linear(out: &mut Vec<Named>, name: &str, l: &LinearLayer) {
    fused(out, name, &[l]);
}

fn affine(out: &mut Vec<Named>, name: &str, n: &AffineNorm) {
    vector(out, &format!("{name}.weight"), &n.weight);
    vector(out, &format!("{name}.bias"), &n.bias);
}

fn projection(out: &mut Vec<Named>, name: &str, p: &Projection) {
    affine(out, &format!("{name}.norm"), &p.norm);
    linear(out, &format!("{name}.first"), &p.first);
    linear(out, &format!("{name}.second"), &p.second);
}

/// An encoder's tensors: `UltraBERT`'s projections apart, `ModernBERT`'s
/// fused as `attn.Wqkv` and `mlp.Wi`.
pub(crate) fn encoder_tensors(e: &EncoderModel) -> Vec<Named> {
    let modern = e.config().arch == EncoderArch::ModernBert;
    let w = e.weights();
    let mut out = Vec::new();
    out.push(Named {
        name: "embeddings.weight".into(),
        dtype: Dtype::F32,
        shape: vec![e.config().vocab_size, e.config().hidden_size],
        bytes: f32_bytes(&w.embeddings),
    });
    if let Some(n) = &w.embedding_norm {
        vector(&mut out, "embeddings.norm.weight", n);
    }
    for (l, layer) in w.layers.iter().enumerate() {
        let p = format!("layers.{l}");
        if let Some(n) = &layer.pre_attn_norm {
            vector(&mut out, &format!("{p}.attn_norm.weight"), n);
        }
        if modern {
            fused(
                &mut out,
                &format!("{p}.attn.Wqkv"),
                &[&layer.query, &layer.key, &layer.value],
            );
        } else {
            linear(&mut out, &format!("{p}.attn.q"), &layer.query);
            linear(&mut out, &format!("{p}.attn.k"), &layer.key);
            linear(&mut out, &format!("{p}.attn.v"), &layer.value);
        }
        linear(&mut out, &format!("{p}.attn.Wo"), &layer.output);
        vector(&mut out, &format!("{p}.mlp_norm.weight"), &layer.mlp_norm);
        if modern {
            fused(&mut out, &format!("{p}.mlp.Wi"), &[&layer.gate, &layer.up]);
        } else {
            linear(&mut out, &format!("{p}.mlp.gate"), &layer.gate);
            linear(&mut out, &format!("{p}.mlp.up"), &layer.up);
        }
        linear(&mut out, &format!("{p}.mlp.Wo"), &layer.down);
    }
    vector(&mut out, "final_norm.weight", &w.final_norm);
    out
}

/// A multi-head model's tensors: the encoder's, the trunk's and each head's.
pub(crate) fn multi_head_tensors(m: &MultiHeadModel) -> Vec<Named> {
    let mut out = encoder_tensors(m.encoder());
    let c = m.classifier();
    if let Some(t) = c.trunk() {
        linear(&mut out, "trunk.dense", &t.dense);
        affine(&mut out, "trunk.norm", &t.norm);
    }
    for h in c.heads() {
        let name = format!("heads.{}", h.name);
        match &h.head {
            ClassifierHead::Linear(l) => linear(&mut out, &name, l),
            ClassifierHead::Mlp(p) => projection(&mut out, &name, p),
        }
    }
    out
}

/// An option model's tensors: the encoder's and the head's.
pub(crate) fn option_tensors(m: &OptionModel) -> Vec<Named> {
    let mut out = encoder_tensors(m.encoder());
    let h = m.head();
    projection(&mut out, "head.scene", h.scene_projection());
    projection(&mut out, "head.option", h.option_projection());
    linear(&mut out, "head.scorer.0", h.scorer_first());
    linear(&mut out, "head.scorer.1", h.scorer_second());
    out
}

/// One shard of these tensors: the 4-byte ones first and the `I8` ones
/// after them, so every span stays aligned; otherwise in the order given.
pub(crate) fn encode(named: &[&Named]) -> Vec<u8> {
    let mut order: Vec<&Named> = named
        .iter()
        .copied()
        .filter(|t| t.dtype != Dtype::I8)
        .collect();
    order.extend(named.iter().copied().filter(|t| t.dtype == Dtype::I8));
    let specs: Vec<TensorSpec<'_>> = order
        .iter()
        .map(|t| TensorSpec {
            name: &t.name,
            dtype: t.dtype,
            shape: &t.shape,
            bytes: &t.bytes,
        })
        .collect();
    encode_safetensors(&specs).unwrap()
}

/// The tensors dealt round-robin into `n` shards, deterministically.
pub(crate) fn shards(named: &[Named], n: usize) -> Vec<Vec<u8>> {
    (0..n)
        .map(|s| {
            let mine: Vec<&Named> = named.iter().skip(s).step_by(n).collect();
            encode(&mine)
        })
        .collect()
}

/// Each shard's digest, in order: the manifest's.
pub(crate) fn digests(shards: &[Vec<u8>]) -> Vec<[u8; 32]> {
    shards.iter().map(|s| shard_digest(s)).collect()
}

/// The shards as the slices a checkpoint is given.
pub(crate) fn slices(shards: &[Vec<u8>]) -> Vec<&[u8]> {
    shards.iter().map(Vec::as_slice).collect()
}

// ---------------------------------------------------------------------------
// The loaders: every parameter from the checkpoint, only the configuration,
// the heads' names, the norms' epsilons and the layers' shapes from the
// schema model.
// ---------------------------------------------------------------------------

fn has(set: &ShardSet<'_>, name: &str) -> bool {
    set.tensor(name).is_some()
}

fn bias_of(set: &ShardSet<'_>, name: &str) -> Option<String> {
    let b = format!("{name}.bias");
    has(set, &b).then_some(b)
}

fn lin(
    set: &ShardSet<'_>,
    mode: WeightLoadMode,
    name: &str,
    like: &LinearLayer,
) -> Result<LinearLayer, EncoderError> {
    load_linear_as(
        set,
        mode,
        &format!("{name}.weight"),
        bias_of(set, name).as_deref(),
        like.rows(),
        like.cols(),
    )
}

/// The parts of a fused layer, rows in the order the writer concatenated.
fn parts(
    set: &ShardSet<'_>,
    mode: WeightLoadMode,
    name: &str,
    like: &[&LinearLayer],
) -> Result<Vec<LinearLayer>, EncoderError> {
    let weight = format!("{name}.weight");
    let bias = bias_of(set, name);
    let mut start = 0;
    let mut out = Vec::new();
    for l in like {
        out.push(load_linear_slice_as(
            set,
            mode,
            &weight,
            bias.as_deref(),
            start,
            l.rows(),
            l.cols(),
        )?);
        start += l.rows();
    }
    Ok(out)
}

fn affine_of(
    set: &ShardSet<'_>,
    name: &str,
    like: &AffineNorm,
) -> Result<AffineNorm, EncoderError> {
    Ok(AffineNorm {
        weight: load_vector(set, &format!("{name}.weight"), like.weight.len())?,
        bias: load_vector(set, &format!("{name}.bias"), like.bias.len())?,
        eps: like.eps,
    })
}

fn projection_of(
    set: &ShardSet<'_>,
    mode: WeightLoadMode,
    name: &str,
    like: &Projection,
) -> Result<Projection, EncoderError> {
    Ok(Projection {
        norm: affine_of(set, &format!("{name}.norm"), &like.norm)?,
        first: lin(set, mode, &format!("{name}.first"), &like.first)?,
        second: lin(set, mode, &format!("{name}.second"), &like.second)?,
    })
}

/// The encoder the checkpoint holds, shaped as `like`.
pub(crate) fn load_encoder(
    set: &ShardSet<'_>,
    mode: WeightLoadMode,
    like: &EncoderModel,
) -> Result<EncoderModel, EncoderError> {
    let c = like.config().clone();
    let h = c.hidden_size;
    let modern = c.arch == EncoderArch::ModernBert;
    let embeddings = set
        .read_f32("embeddings.weight")
        .map_err(EncoderError::Safetensors)?;
    let embedding_norm = has(set, "embeddings.norm.weight")
        .then(|| load_vector(set, "embeddings.norm.weight", h))
        .transpose()?;
    let mut layers = Vec::new();
    for (l, shape) in like.weights().layers.iter().enumerate() {
        let p = format!("layers.{l}");
        let norm = format!("{p}.attn_norm.weight");
        let pre_attn_norm = has(set, &norm)
            .then(|| load_vector(set, &norm, h))
            .transpose()?;
        let (query, key, value) = if modern {
            let mut qkv = parts(
                set,
                mode,
                &format!("{p}.attn.Wqkv"),
                &[&shape.query, &shape.key, &shape.value],
            )?
            .into_iter();
            (
                qkv.next().unwrap(),
                qkv.next().unwrap(),
                qkv.next().unwrap(),
            )
        } else {
            (
                lin(set, mode, &format!("{p}.attn.q"), &shape.query)?,
                lin(set, mode, &format!("{p}.attn.k"), &shape.key)?,
                lin(set, mode, &format!("{p}.attn.v"), &shape.value)?,
            )
        };
        let (gate, up) = if modern {
            let mut wi =
                parts(set, mode, &format!("{p}.mlp.Wi"), &[&shape.gate, &shape.up])?.into_iter();
            (wi.next().unwrap(), wi.next().unwrap())
        } else {
            (
                lin(set, mode, &format!("{p}.mlp.gate"), &shape.gate)?,
                lin(set, mode, &format!("{p}.mlp.up"), &shape.up)?,
            )
        };
        layers.push(EncoderLayer {
            pre_attn_norm,
            query,
            key,
            value,
            output: lin(set, mode, &format!("{p}.attn.Wo"), &shape.output)?,
            mlp_norm: load_vector(set, &format!("{p}.mlp_norm.weight"), h)?,
            gate,
            up,
            down: lin(set, mode, &format!("{p}.mlp.Wo"), &shape.down)?,
        });
    }
    let final_norm = load_vector(set, "final_norm.weight", h)?;
    EncoderModel::new(
        c,
        EncoderWeights {
            embeddings,
            embedding_norm,
            layers,
            final_norm,
        },
    )
}

/// The multi-head model the checkpoint holds, shaped as `like`.
pub(crate) fn load_multi_head(
    set: &ShardSet<'_>,
    mode: WeightLoadMode,
    like: &MultiHeadModel,
) -> Result<MultiHeadModel, EncoderError> {
    let encoder = load_encoder(set, mode, like.encoder())?;
    let c = like.classifier();
    let mut heads = Vec::new();
    for h in c.heads() {
        let name = format!("heads.{}", h.name);
        let head = match &h.head {
            ClassifierHead::Linear(l) => ClassifierHead::Linear(lin(set, mode, &name, l)?),
            ClassifierHead::Mlp(p) => ClassifierHead::Mlp(projection_of(set, mode, &name, p)?),
        };
        heads.push(NamedHead {
            name: h.name.clone(),
            head,
        });
    }
    let classifier = match c.trunk() {
        Some(t) => {
            let trunk = HeadTrunk {
                dense: lin(set, mode, "trunk.dense", &t.dense)?,
                norm: affine_of(set, "trunk.norm", &t.norm)?,
            };
            MultiHeadClassifier::with_trunk(c.hidden(), trunk, heads)?
        }
        None => MultiHeadClassifier::new(c.hidden(), heads)?,
    };
    MultiHeadModel::new(encoder, classifier)
}

/// The option model the checkpoint holds, shaped as `like`.
pub(crate) fn load_option(
    set: &ShardSet<'_>,
    mode: WeightLoadMode,
    like: &OptionModel,
) -> Result<OptionModel, EncoderError> {
    let encoder = load_encoder(set, mode, like.encoder())?;
    let h = like.head();
    let head = OptionHead::new(
        h.hidden(),
        projection_of(set, mode, "head.scene", h.scene_projection())?,
        projection_of(set, mode, "head.option", h.option_projection())?,
        lin(set, mode, "head.scorer.0", h.scorer_first())?,
        lin(set, mode, "head.scorer.1", h.scorer_second())?,
        h.norm_eps(),
    )?;
    OptionModel::new(encoder, head)
}

/// Every output a multi-head model gives for `t`: the pooled vector and
/// each head's logits, as bits.
pub(crate) fn multi_head_bits<K: redeye_model::quant_i8::Q8Kernels + ?Sized>(
    m: &MultiHeadModel,
    t: &[u32],
    k: &K,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let pooled = m.encoder().forward_hidden_with_q8(t, k).unwrap();
    let heads = m
        .classify_with_q8(t, k)
        .unwrap()
        .iter()
        .map(|l| l.iter().map(|v| v.to_bits()).collect())
        .collect();
    (pooled.iter().map(|v| v.to_bits()).collect(), heads)
}

/// Every output an option model gives for a scene: the pooled vector, each
/// option's vector and the scene's scores against them all, as bits.
pub(crate) fn option_bits<K: redeye_model::quant_i8::Q8Kernels + ?Sized>(
    m: &OptionModel,
    scene: &[u32],
    k: &K,
) -> (Vec<u32>, Vec<Vec<u32>>, Vec<u32>) {
    let pooled = m.encoder().forward_hidden_with_q8(scene, k).unwrap();
    let options: Vec<Vec<f32>> = SEQUENCES
        .iter()
        .map(|o| m.encode_option_with_q8(o, k).unwrap())
        .collect();
    let scores = m
        .score_scene_against_options_with_q8(scene, &options, k)
        .unwrap();
    (
        pooled.iter().map(|v| v.to_bits()).collect(),
        options
            .iter()
            .map(|o| o.iter().map(|v| v.to_bits()).collect())
            .collect(),
        scores.iter().map(|v| v.to_bits()).collect(),
    )
}
