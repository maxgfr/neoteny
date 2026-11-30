//! The backbone (SPEC §2.2) and the running context with its shift (§9.3).

use poucet_core::kernels::matmul;
use poucet_core::ops::{attend, rms_norm_rows, swiglu_inplace, KvCache, Rope};
use poucet_core::quant::load_f32;
use poucet_gguf::Gguf;

use crate::config::ModelConfig;
use crate::port::PortWeights;
use crate::{Error, Result};

/// One pre-norm llama block (attention, then the SwiGLU MLP `down(silu(gate(x)) ⊙ up(x))`, no
/// biases). Matrices are row-major `[out][in]`.
#[derive(Clone, Debug)]
pub struct Block {
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    /// `[ff][d]`
    pub gate: Vec<f32>,
    /// `[ff][d]`
    pub up: Vec<f32>,
    /// `[d][ff]`
    pub down: Vec<f32>,
}

impl Block {
    /// The matrix named `attn.q`, `attn.k`, `attn.v`, `attn.o`, `mlp.gate`, `mlp.up` or
    /// `mlp.down`.
    pub fn matrix_mut(&mut self, target: &str) -> Option<&mut Vec<f32>> {
        Some(match target {
            "attn.q" => &mut self.wq,
            "attn.k" => &mut self.wk,
            "attn.v" => &mut self.wv,
            "attn.o" => &mut self.wo,
            "mlp.gate" => &mut self.gate,
            "mlp.up" => &mut self.up,
            "mlp.down" => &mut self.down,
            _ => return None,
        })
    }

    pub fn matrix(&self, target: &str) -> Option<&Vec<f32>> {
        Some(match target {
            "attn.q" => &self.wq,
            "attn.k" => &self.wk,
            "attn.v" => &self.wv,
            "attn.o" => &self.wo,
            "mlp.gate" => &self.gate,
            "mlp.up" => &self.up,
            "mlp.down" => &self.down,
            _ => return None,
        })
    }
}

/// `[out, in]` PyTorch shape of a block matrix.
pub fn matrix_shape(cfg: &ModelConfig, target: &str) -> Option<[usize; 2]> {
    Some(match target {
        "attn.q" | "attn.k" | "attn.v" | "attn.o" => [cfg.d, cfg.d],
        "mlp.gate" | "mlp.up" => [cfg.ff, cfg.d],
        "mlp.down" => [cfg.d, cfg.ff],
        _ => return None,
    })
}

/// All weights, decoded to f32 at load.
#[derive(Clone, Debug)]
pub struct Model {
    pub cfg: ModelConfig,
    /// Tied token embedding `[vocab][d]`.
    pub emb: Vec<f32>,
    pub blocks: Vec<Block>,
    pub out_norm: Vec<f32>,
    pub port: PortWeights,
    pub rope: Rope,
}

fn load(g: &Gguf<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    load_f32(g, name, shape).map_err(|e| Error::Format(e.to_string()))
}

impl Model {
    pub fn from_gguf(g: &Gguf<'_>, cfg: ModelConfig) -> Result<Self> {
        let (d, ff, v) = (cfg.d, cfg.ff, cfg.vocab_size);
        let mut blocks = Vec::with_capacity(cfg.block_count);
        for i in 0..cfg.block_count {
            let n = |s: &str| format!("blk.{i}.{s}");
            blocks.push(Block {
                attn_norm: load(g, &n("attn_norm.weight"), &[d])?,
                wq: load(g, &n("attn.q.weight"), &[d, d])?,
                wk: load(g, &n("attn.k.weight"), &[d, d])?,
                wv: load(g, &n("attn.v.weight"), &[d, d])?,
                wo: load(g, &n("attn.o.weight"), &[d, d])?,
                mlp_norm: load(g, &n("mlp_norm.weight"), &[d])?,
                gate: load(g, &n("mlp.gate.weight"), &[ff, d])?,
                up: load(g, &n("mlp.up.weight"), &[ff, d])?,
                down: load(g, &n("mlp.down.weight"), &[d, ff])?,
            });
        }
        let a = cfg.address_dim;
        let port = PortWeights {
            norm: load(g, "port.norm.weight", &[d])?,
            addr_w: load(g, "port.addr.weight", &[a, d])?,
            addr_b: load(g, "port.addr.bias", &[a])?,
            q_w: load(g, "port.q.weight", &[a, d])?,
            qc_w: load(g, "port.qc.weight", &[a, d])?,
            q_b: load(g, "port.q.bias", &[a])?,
            k_w: load(g, "port.k.weight", &[a, d])?,
            kc_w: load(g, "port.kc.weight", &[a, d])?,
            k_b: load(g, "port.k.bias", &[a])?,
        };
        Ok(Model {
            emb: load(g, "tok_emb.weight", &[v, d])?,
            out_norm: load(g, "out_norm.weight", &[d])?,
            rope: Rope::new(d / cfg.heads, cfg.context_length, cfg.rope_base),
            blocks,
            port,
            cfg,
        })
    }

    /// The port and the configuration only, for an engine whose backbone runs elsewhere
    /// ([`crate::external`]): no block, embedding or output-norm weights are decoded.
    pub fn port_only_from_gguf(g: &Gguf<'_>, cfg: ModelConfig) -> Result<Self> {
        let (d, a) = (cfg.d, cfg.address_dim);
        let port = PortWeights {
            norm: load(g, "port.norm.weight", &[d])?,
            addr_w: load(g, "port.addr.weight", &[a, d])?,
            addr_b: load(g, "port.addr.bias", &[a])?,
            q_w: load(g, "port.q.weight", &[a, d])?,
            qc_w: load(g, "port.qc.weight", &[a, d])?,
            q_b: load(g, "port.q.bias", &[a])?,
            k_w: load(g, "port.k.weight", &[a, d])?,
            kc_w: load(g, "port.kc.weight", &[a, d])?,
            k_b: load(g, "port.k.bias", &[a])?,
        };
        Ok(Model {
            emb: Vec::new(),
            out_norm: Vec::new(),
            rope: Rope::new(d / cfg.heads, cfg.context_length, cfg.rope_base),
            blocks: Vec::new(),
            port,
            cfg,
        })
    }

    /// Whether the backbone weights are loaded (false for [`Model::port_only_from_gguf`]).
    pub fn has_backbone(&self) -> bool {
        !self.blocks.is_empty()
    }

    pub fn n_params(&self) -> usize {
        let b: usize = self
            .blocks
            .iter()
            .map(|b| {
                b.attn_norm.len()
                    + b.wq.len()
                    + b.wk.len()
                    + b.wv.len()
                    + b.wo.len()
                    + b.mlp_norm.len()
                    + b.gate.len()
                    + b.up.len()
                    + b.down.len()
            })
            .sum();
        b + self.emb.len() + self.out_norm.len() + self.port.n_params()
    }
}

/// The running context: tokens, KV caches and the reader states `ρ` of every position.
#[derive(Clone, Debug)]
pub struct Context {
    pub tokens: Vec<u32>,
    pub kv: Vec<KvCache>,
    /// `ρ_t = RMSNorm_port(h^R_t)`, `[cap][d]`.
    pub rho: Vec<f32>,
    /// The raw residual `h^R_t` after the reader blocks, `[cap][d]` (what an external backbone
    /// hands over, `hidden_states[n_reader]`).
    pub hidden: Vec<f32>,
    pub cap: usize,
    pub d: usize,
}

impl Context {
    pub fn new(cfg: &ModelConfig) -> Self {
        Context {
            tokens: Vec::with_capacity(cfg.context_length),
            kv: (0..cfg.block_count)
                .map(|_| KvCache::new(cfg.d, cfg.context_length))
                .collect(),
            rho: vec![0.0; cfg.context_length * cfg.d],
            hidden: vec![0.0; cfg.context_length * cfg.d],
            cap: cfg.context_length,
            d: cfg.d,
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        for c in &mut self.kv {
            c.clear();
        }
    }

    pub fn rho_at(&self, pos: usize) -> &[f32] {
        &self.rho[pos * self.d..(pos + 1) * self.d]
    }

    /// `c_t = mean(ρ_u for u in max(0, t−W+1) ..= t)`: rows summed in position order, then
    /// divided by the count.
    pub fn pooled(&self, pos: usize, window: usize, out: &mut [f32]) {
        let lo = (pos + 1).saturating_sub(window);
        out.fill(0.0);
        for u in lo..=pos {
            for (o, &r) in out.iter_mut().zip(self.rho_at(u)) {
                *o += r;
            }
        }
        let n = (pos + 1 - lo) as f32;
        for o in out.iter_mut() {
            *o /= n;
        }
    }
}

/// Reusable buffers of the forward pass.
#[derive(Default, Debug, Clone)]
pub struct Scratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    proj: Vec<f32>,
    mid: Vec<f32>,
    mid_up: Vec<f32>,
    scores: Vec<f32>,
}

fn grow(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

/// Outputs of [`Model::advance`] for each appended token, in order.
#[derive(Default, Debug, Clone)]
pub struct Advanced {
    pub n: usize,
    /// `ρ` of each new position, `[n][d]`.
    pub rho: Vec<f32>,
    /// Pooled context `c` of each new position, `[n][d]`.
    pub pooled: Vec<f32>,
    /// Closed-book logits of each new position (prediction of the following token), `[n][V]`.
    pub logits: Vec<f32>,
    /// Number of context shifts that happened.
    pub shifts: usize,
}

impl Model {
    /// Run `toks` at positions `ctx.len() ..`; they must fit in the context. Writes `ρ` of the new
    /// positions into `ctx` and, when `logits` is `Some`, the logits of every new position.
    pub fn forward(
        &self,
        ctx: &mut Context,
        toks: &[u32],
        sc: &mut Scratch,
        logits: Option<&mut [f32]>,
    ) {
        let cfg = &self.cfg;
        let (d, ff, n) = (cfg.d, cfg.ff, toks.len());
        let p0 = ctx.len();
        assert!(p0 + n <= ctx.cap, "context overflow");
        if n == 0 {
            return;
        }
        let x = grow(&mut sc.x, n * d);
        for (r, &t) in toks.iter().enumerate() {
            x[r * d..(r + 1) * d].copy_from_slice(&self.emb[t as usize * d..(t as usize + 1) * d]);
        }
        for (l, b) in self.blocks.iter().enumerate() {
            let x = &mut sc.x[..n * d];
            let xn = grow(&mut sc.xn, n * d);
            rms_norm_rows(x, d, &b.attn_norm, cfg.eps, xn);
            let q = grow(&mut sc.q, n * d);
            matmul(xn, n, d, &b.wq, d, q);
            let k = grow(&mut sc.k, n * d);
            matmul(xn, n, d, &b.wk, d, k);
            let v = grow(&mut sc.v, n * d);
            matmul(xn, n, d, &b.wv, d, v);
            let cache = &mut ctx.kv[l];
            for r in 0..n {
                self.rope.apply(&mut q[r * d..(r + 1) * d], p0 + r);
                self.rope.apply(&mut k[r * d..(r + 1) * d], p0 + r);
                let pos = p0 + r;
                cache.k[pos * d..(pos + 1) * d].copy_from_slice(&k[r * d..(r + 1) * d]);
                cache.v[pos * d..(pos + 1) * d].copy_from_slice(&v[r * d..(r + 1) * d]);
            }
            cache.len = p0 + n;
            let att = grow(&mut sc.att, n * d);
            attend(q, n, p0, cache, cfg.heads, att, &mut sc.scores);
            let proj = grow(&mut sc.proj, n * d);
            matmul(att, n, d, &b.wo, d, proj);
            for (xi, pi) in x.iter_mut().zip(proj.iter()) {
                *xi += pi;
            }
            rms_norm_rows(x, d, &b.mlp_norm, cfg.eps, xn);
            let mid = grow(&mut sc.mid, n * ff);
            matmul(xn, n, d, &b.gate, ff, mid);
            let mid_up = grow(&mut sc.mid_up, n * ff);
            matmul(xn, n, d, &b.up, ff, mid_up);
            swiglu_inplace(mid, mid_up);
            matmul(mid, n, ff, &b.down, d, proj);
            for (xi, pi) in x.iter_mut().zip(proj.iter()) {
                *xi += pi;
            }
            if l + 1 == cfg.reader_block_count {
                ctx.hidden[p0 * d..(p0 + n) * d].copy_from_slice(x);
                rms_norm_rows(
                    x,
                    d,
                    &self.port.norm,
                    cfg.eps,
                    &mut ctx.rho[p0 * d..(p0 + n) * d],
                );
            }
        }
        ctx.tokens.extend_from_slice(toks);
        if let Some(out) = logits {
            let x = &sc.x[..n * d];
            let xn = grow(&mut sc.xn, n * d);
            rms_norm_rows(x, d, &self.out_norm, cfg.eps, xn);
            matmul(
                xn,
                n,
                d,
                &self.emb,
                cfg.vocab_size,
                &mut out[..n * cfg.vocab_size],
            );
        }
    }

    /// Context shift (SPEC §9.3): drop the oldest half and recompute the rest from position 0.
    pub fn shift(&self, ctx: &mut Context, sc: &mut Scratch) {
        let keep = ctx.cap / 2;
        let tail: Vec<u32> = ctx.tokens[ctx.len() - keep..].to_vec();
        ctx.clear();
        self.forward(ctx, &tail, sc, None);
    }

    /// Append `toks`, shifting the context whenever it is full before a token, and return for each
    /// new token its `ρ`, its pooled context and its logits (computed when it was appended).
    pub fn advance(&self, ctx: &mut Context, toks: &[u32], sc: &mut Scratch, out: &mut Advanced) {
        let (d, v) = (self.cfg.d, self.cfg.vocab_size);
        let n = toks.len();
        out.n = n;
        out.shifts = 0;
        out.rho.resize(n * d, 0.0);
        out.pooled.resize(n * d, 0.0);
        out.logits.resize(n * v, 0.0);
        let mut done = 0;
        while done < n {
            if ctx.len() == ctx.cap {
                self.shift(ctx, sc);
                out.shifts += 1;
            }
            let m = (n - done).min(ctx.cap - ctx.len());
            let p0 = ctx.len();
            self.forward(
                ctx,
                &toks[done..done + m],
                sc,
                Some(&mut out.logits[done * v..(done + m) * v]),
            );
            for r in 0..m {
                let pos = p0 + r;
                out.rho[(done + r) * d..(done + r + 1) * d].copy_from_slice(ctx.rho_at(pos));
                ctx.pooled(
                    pos,
                    self.cfg.pool_window,
                    &mut out.pooled[(done + r) * d..(done + r + 1) * d],
                );
            }
            done += m;
        }
    }
}
