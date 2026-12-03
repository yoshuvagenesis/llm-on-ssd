//! Forward pass for Qwen MoE models, layer by layer.
//!
//! - Qwen3-MoE: every layer is attention + MoE.
//! - Qwen3.5/3.6-MoE: three of every four layers are Gated DeltaNet (a recurrent "linear
//!   attention" with a fixed-size state), every fourth is gated full attention; every layer
//!   ends in a MoE block with a shared expert.
//!
//! Dense weights (attention, DeltaNet, shared experts, routers, norms, output head) live
//! in RAM. Expert weights come from the ExpertStore (SSD + LRU cache + prefetch).
//! Embedding rows are read from the SSD per token.

use crate::gpu::GpuState;
use crate::kernels::{axpy_bf16, dot_bf16, matvec, matvec_f32, to_bf16, QAct, QTensor, Scales, QK};
use crate::pack::{Fmt, Pack};
use crate::pool::Pool;
use crate::store::{Block, ExpertStore};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub topk: usize,
    pub ffn: usize,
    pub eps: f32,
    pub theta: f64,
    pub vocab: usize,
    pub norm_topk: bool,
    pub eos: Vec<u32>,
    pub expert_bf16_scales: bool,
    pub qwen35: bool,       // Qwen3.5/3.6 layout (gated attention, DeltaNet, shared expert)
    pub attn: Vec<bool>,    // per layer: full attention (true) or DeltaNet (false)
    pub rot: usize,         // rotary dims at the start of each head (head_dim for Qwen3)
    pub lin: LinCfg,        // DeltaNet sizes (Qwen3.5/3.6)
    pub shared_ffn: usize,  // shared expert width (0 = none)
    pub think_open: bool,   // chat format opens "<think>\n" itself when thinking is on
    pub no_think: bool,     // model's own chat template has no thinking mode at all (e.g. Coder-Instruct);
                             // missing key defaults to false so existing packs keep today's behavior
}

#[derive(Clone, Copy, Default)]
pub struct LinCfg {
    pub hk: usize, // key heads
    pub hv: usize, // value heads
    pub dk: usize,
    pub dv: usize,
    pub kc: usize, // conv kernel
}

impl LinCfg {
    pub fn conv_dim(&self) -> usize {
        2 * self.hk * self.dk + self.hv * self.dv
    }
    /// f32 values of one DeltaNet layer's state (recurrent matrix + conv history)
    pub fn state_len(&self) -> usize {
        self.hv * self.dk * self.dv + (self.kc - 1) * self.conv_dim()
    }
}

enum OwnedScales {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

/// quantized matrix owned in RAM (q8, q4 or q4b)
pub struct QMat {
    data: Vec<u8>,
    scales: OwnedScales,
    rows: usize,
    cols: usize,
    q4: bool,
}

impl QMat {
    fn view(&self) -> QTensor<'_> {
        let scales = match &self.scales {
            OwnedScales::F32(v) => Scales::F32(v),
            OwnedScales::Bf16(v) => Scales::Bf16(v),
        };
        QTensor { data: &self.data, scales, rows: self.rows, cols: self.cols, q4: self.q4 }
    }
    fn bytes(&self) -> usize {
        self.data.len()
            + match &self.scales {
                OwnedScales::F32(v) => v.len() * 4,
                OwnedScales::Bf16(v) => v.len() * 2,
            }
    }
}

struct Attn {
    qn: Vec<f32>,
    kn: Vec<f32>,
    wq: QMat, // Qwen3.5: [query, gate] per head
    wk: QMat,
    wv: QMat,
    wo: QMat,
}

struct Lin {
    qkv: QMat,      // in_proj_qkv
    z: QMat,        // in_proj_z (output gate)
    ba: Vec<f32>,   // in_proj_b then in_proj_a, f32 [2 * hv, hidden]
    conv: Vec<f32>, // depthwise causal conv [conv_dim, kernel]
    alog: Vec<f32>,
    dtb: Vec<f32>,
    norm: Vec<f32>, // gated RMSNorm weight [dv]
    out: QMat,
}

struct Shared {
    g: QMat,
    u: QMat,
    d: QMat,
    gate: Vec<f32>, // [hidden]
}

struct Layer {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    router: Vec<f32>,
    attn: Option<Attn>,
    lin: Option<Lin>,
    shared: Option<Shared>,
}

/// DeltaNet state saved at a point in the conversation, to return to it later
struct Snapshot {
    pos: usize,
    state: Vec<Vec<f32>>,
}

pub struct Options {
    pub threads: usize,
    pub lookahead: usize,
    pub prefetch_width: usize,  // experts predicted for the next layer
    pub prefetch_width2: usize, // experts predicted for layers further ahead
    pub refine: bool,           // re-predict the next layer after each layer's experts
}

#[derive(Default, Clone)]
pub struct Timing {
    pub attn: f64,
    pub moe: f64,
    pub head: f64,
    pub predict: f64,
    pub stall: f64, // wall-clock time waiting for expert blocks
}

/// The experts every token was routed to, for offline study of cache policies (`--dump-routing FILE`). Nothing about the
/// computation changes. File: the magic "MOEROUTE1\n", then u32 layers, experts, topk (little endian), then records:
///   0x10 u32 tokens u32 position     a forward call starts (tokens = 1 while generating, more while reading a prompt)
///   0x11 u8 layer, tokens x topk u16 the experts each token of the call was routed to in that layer
///   0x12 u32 request u32 kept        a server request starts; `kept` = tokens of the conversation memory it reuses
struct RoutingLog {
    w: BufWriter<File>,
    requests: u32,
}

pub struct Model {
    pub cfg: Config,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    lm_head: QMat,
    embed_off: u64,
    pack: Pack,
    pub store: Arc<ExpertStore>,
    pub opt: Options,
    pool: Pool,
    pub dense_bytes: usize,
    pub timing: Timing,
    // state
    kcache: Vec<Vec<u16>>, // bf16, full-attention layers
    vcache: Vec<Vec<u16>>,
    state: Vec<Vec<f32>>,  // DeltaNet layers: recurrent matrix, then conv history
    snap: Option<Snapshot>,
    guesses: Vec<Vec<usize>>, // experts guessed for each layer during the current token
    pub pos: usize,
    /// --dump-acts: per layer, the float inputs of the attention / DeltaNet projections (for calibrating a quantizer)
    dump: Option<Vec<(BufWriter<File>, BufWriter<File>)>>,
    routing: Option<RoutingLog>,
    /// optional NVIDIA GPU for reading prompts (`--gpu`); None = CPU only
    pub gpu: Option<GpuState>,
}

/// An error for a NaN or infinity found in the hidden state: the answer would be garbage, and sorting NaNs used to abort the whole
/// process. The caller (server, converter tools) turns this into an error for that one request.
fn non_finite(layer: usize, pos: usize, what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("a non-finite number appeared at layer {layer}, token position {pos} ({what})"))
}

fn dump_f32(w: &mut BufWriter<File>, v: &[f32]) -> io::Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    w.write_all(&bytes)
}

fn write_u16s(w: &mut impl Write, v: &[u16]) -> io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    let mut buf: Vec<u8> = Vec::with_capacity(1 << 20);
    for c in v.chunks(1 << 19) {
        buf.clear();
        for x in c {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn write_f32s(w: &mut impl Write, v: &[f32]) -> io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    let mut buf: Vec<u8> = Vec::with_capacity(1 << 20);
    for c in v.chunks(1 << 18) {
        buf.clear();
        for x in c {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_len(r: &mut impl Read, expect: usize) -> io::Result<()> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    if u64::from_le_bytes(b) != expect as u64 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "state array has the wrong length"));
    }
    Ok(())
}

fn read_u16s(r: &mut impl Read, expect: usize) -> io::Result<Vec<u16>> {
    read_len(r, expect)?;
    let mut out: Vec<u16> = Vec::with_capacity(expect);
    let mut buf = vec![0u8; 1 << 20];
    let mut left = expect * 2;
    while left > 0 {
        let n = left.min(buf.len());
        r.read_exact(&mut buf[..n])?;
        out.extend(buf[..n].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
        left -= n;
    }
    Ok(out)
}

/// Read `dst.len()` floats straight into `dst` (no second copy of the array).
fn read_f32s_into(r: &mut impl Read, dst: &mut [f32]) -> io::Result<()> {
    read_len(r, dst.len())?;
    let mut buf = vec![0u8; 1 << 20];
    let mut i = 0;
    while i < dst.len() {
        let n = ((dst.len() - i) * 4).min(buf.len());
        r.read_exact(&mut buf[..n])?;
        for c in buf[..n].chunks_exact(4) {
            dst[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            i += 1;
        }
    }
    Ok(())
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn load_f32(p: &Pack, name: &str) -> io::Result<Vec<f32>> {
    let t = p.tensor(name)?;
    if t.fmt != Fmt::F32 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{name}: expected f32")));
    }
    Ok(f32s(&p.tensor_bytes(name)?))
}

fn load_q(p: &Pack, name: &str) -> io::Result<QMat> {
    let t = p.tensor(name)?.clone();
    let mut b = p.tensor_bytes(name)?;
    let (n, q4) = match t.fmt {
        Fmt::Q8 => (t.rows * t.cols, false),
        Fmt::Q4 | Fmt::Q4b => (t.rows * t.cols / 2, true),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{name}: expected q8/q4/q4b"))),
    };
    let scales = if t.fmt == Fmt::Q4b {
        OwnedScales::Bf16(b[n..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    } else {
        OwnedScales::F32(f32s(&b[n..]))
    };
    b.truncate(n);
    Ok(QMat { data: b, scales, rows: t.rows, cols: t.cols, q4 })
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * r * w[i];
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * r * w[i];
    }
}

/// cos/sin of every rotary frequency at one position (computed once per token)
fn rope_table(pos: usize, hd: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    (0..hd / 2)
        .map(|i| {
            let ang = pos as f64 * (1.0 / theta.powf((2 * i) as f64 / hd as f64));
            (ang.cos() as f32, ang.sin() as f32)
        })
        .unzip()
}

fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    for i in 0..half {
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos[i] - b * sin[i];
        x[i + half] = b * cos[i] + a * sin[i];
    }
}

/// Rows [s, s + out.len()) of several matrices stacked on top of each other.
fn matvec_stacked(mats: &[QTensor], x: &QAct, s: usize, out: &mut [f32]) {
    let mut done = 0;
    let mut start = 0;
    for m in mats {
        let end = start + m.rows;
        let g = s + done;
        if done < out.len() && g < end && g >= start {
            let take = (out.len() - done).min(end - g);
            matvec(m, x, g - start, &mut out[done..done + take]);
            done += take;
        }
        start = end;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn topk(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    // total_cmp is a true total order (NaNs sort consistently); partial_cmp with a fallback is not, and the sort panics on that
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// View the three 4-bit matrices inside an expert block (gate, up, down).
fn expert_views<'a>(buf: &'a Block, h: usize, f: usize, bf16: bool) -> [QTensor<'a>; 3] {
    let b = buf.as_slice();
    let ssz = if bf16 { 2 } else { 4 };
    let q4 = |rows: usize, cols: usize| rows * cols / 2 + rows * (cols / QK) * ssz;
    let (ga, gb) = (0, q4(f, h));
    let (ua, ub) = (gb, gb + q4(f, h));
    let (da, db) = (ub, ub + q4(h, f));
    let mk = |a: usize, e: usize, rows: usize, cols: usize| {
        let d = rows * cols / 2;
        let sb = &b[a + d..e];
        assert!(sb.as_ptr() as usize % ssz == 0 && sb.len() % ssz == 0);
        // Safety: alignment and length checked above.
        let scales = unsafe {
            if bf16 {
                Scales::Bf16(std::slice::from_raw_parts(sb.as_ptr() as *const u16, sb.len() / 2))
            } else {
                Scales::F32(std::slice::from_raw_parts(sb.as_ptr() as *const f32, sb.len() / 4))
            }
        };
        QTensor { data: &b[a..a + d], scales, rows, cols, q4: true }
    };
    [mk(ga, gb, f, h), mk(ua, ub, f, h), mk(da, db, h, f)]
}

impl Model {
    pub fn load(pack: Pack, store: Arc<ExpertStore>, opt: Options) -> io::Result<Model> {
        let cfg = Self::config(&pack)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut dense_bytes = 0;
        for l in 0..cfg.layers {
            let n = |s: &str| format!("L{l}.{s}");
            let attn = if cfg.attn[l] {
                let a = Attn {
                    qn: load_f32(&pack, &n("qn"))?,
                    kn: load_f32(&pack, &n("kn"))?,
                    wq: load_q(&pack, &n("wq"))?,
                    wk: load_q(&pack, &n("wk"))?,
                    wv: load_q(&pack, &n("wv"))?,
                    wo: load_q(&pack, &n("wo"))?,
                };
                dense_bytes += a.wq.bytes() + a.wk.bytes() + a.wv.bytes() + a.wo.bytes();
                Some(a)
            } else {
                None
            };
            let lin = if !cfg.attn[l] {
                let a = Lin {
                    qkv: load_q(&pack, &n("lqkv"))?,
                    z: load_q(&pack, &n("lz"))?,
                    ba: load_f32(&pack, &n("lba"))?,
                    conv: load_f32(&pack, &n("conv"))?,
                    alog: load_f32(&pack, &n("alog"))?,
                    dtb: load_f32(&pack, &n("dtb"))?,
                    norm: load_f32(&pack, &n("lnorm"))?,
                    out: load_q(&pack, &n("lout"))?,
                };
                dense_bytes += a.qkv.bytes() + a.z.bytes() + a.out.bytes() + (a.ba.len() + a.conv.len()) * 4;
                Some(a)
            } else {
                None
            };
            let shared = if cfg.shared_ffn > 0 {
                let a = Shared {
                    g: load_q(&pack, &n("sg"))?,
                    u: load_q(&pack, &n("su"))?,
                    d: load_q(&pack, &n("sd"))?,
                    gate: load_f32(&pack, &n("sgate"))?,
                };
                dense_bytes += a.g.bytes() + a.u.bytes() + a.d.bytes() + a.gate.len() * 4;
                Some(a)
            } else {
                None
            };
            let ly = Layer {
                ln1: load_f32(&pack, &n("ln1"))?,
                ln2: load_f32(&pack, &n("ln2"))?,
                router: load_f32(&pack, &n("router"))?,
                attn,
                lin,
                shared,
            };
            dense_bytes += ly.router.len() * 4;
            layers.push(ly);
        }
        let norm = load_f32(&pack, "norm")?;
        let lm_head = load_q(&pack, "lm_head")?;
        dense_bytes += lm_head.bytes();
        let et = pack.tensor("embed")?;
        if et.fmt != Fmt::Bf16 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "embed: expected bf16"));
        }
        let embed_off = pack.data_start + et.off;
        let nl = cfg.layers;
        let state = (0..nl).map(|l| if cfg.attn[l] { Vec::new() } else { vec![0f32; cfg.lin.state_len()] }).collect();
        let pool = Pool::new(opt.threads);
        Ok(Model {
            cfg,
            layers,
            norm,
            lm_head,
            embed_off,
            pack,
            store,
            opt,
            pool,
            dense_bytes,
            timing: Timing::default(),
            kcache: vec![Vec::new(); nl],
            vcache: vec![Vec::new(); nl],
            state,
            snap: None,
            guesses: vec![Vec::new(); nl],
            pos: 0,
            dump: None,
            routing: None,
            gpu: None,
        })
    }

    /// Model settings from a pack's header.
    pub fn config(pack: &Pack) -> io::Result<Config> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        let eos = pack
            .cfg_str("eos")?
            .split(',')
            .filter_map(|s| s.parse::<i64>().ok())
            .filter(|&v| v >= 0)
            .map(|v| v as u32)
            .collect();
        let layers = pack.cfg_usize("num_hidden_layers")?;
        let head_dim = pack.cfg_usize("head_dim")?;
        let qwen35 = match pack.cfg.get("arch").map(|s| s.as_str()) {
            None | Some("qwen3") => false,
            Some("qwen35") => true,
            Some(o) => return Err(bad(format!("unknown arch {o} (made by a newer converter?)"))),
        };
        let attn: Vec<bool> = match pack.cfg.get("layer_types") {
            None => vec![true; layers],
            Some(t) => t.chars().map(|c| c == 'A').collect(),
        };
        if attn.len() != layers {
            return Err(bad("layer_types does not match num_hidden_layers".into()));
        }
        let opt = |k: &str| pack.cfg.get(k).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let lin = LinCfg { hk: opt("lin_k_heads"), hv: opt("lin_v_heads"), dk: opt("lin_k_dim"), dv: opt("lin_v_dim"), kc: opt("conv_kernel") };
        if attn.iter().any(|a| !a) && (lin.hk == 0 || lin.hv % lin.hk != 0 || lin.kc < 2) {
            return Err(bad("DeltaNet layers need lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel".into()));
        }
        Ok(Config {
            hidden: pack.cfg_usize("hidden_size")?,
            layers,
            heads: pack.cfg_usize("num_attention_heads")?,
            kv_heads: pack.cfg_usize("num_key_value_heads")?,
            head_dim,
            experts: pack.cfg_usize("num_experts")?,
            topk: pack.cfg_usize("num_experts_per_tok")?,
            ffn: pack.cfg_usize("moe_intermediate_size")?,
            eps: pack.cfg_f64("rms_norm_eps")? as f32,
            theta: pack.cfg_f64("rope_theta")?,
            vocab: pack.cfg_usize("vocab_size")?,
            norm_topk: pack.cfg_usize("norm_topk_prob")? != 0,
            eos,
            expert_bf16_scales: match pack.cfg.get("expert_fmt").map(|s| s.as_str()) {
                None | Some("q4") => false,
                Some("q4b") => true,
                Some(o) => return Err(bad(format!("unknown expert_fmt {o}"))),
            },
            qwen35,
            attn,
            rot: if pack.cfg.contains_key("rotary_dim") { opt("rotary_dim") } else { head_dim },
            lin,
            shared_ffn: opt("shared_ffn"),
            think_open: opt("think_open") != 0,
            no_think: opt("no_think") != 0,
        })
    }

    /// Write, for every layer and every token processed from now on, the float32 inputs of that layer's dense
    /// projections to `dir`: `L<n>.xn.f32` (the normalized input of q/k/v or the DeltaNet in-projections, hidden
    /// values per token) and `L<n>.o.f32` (the input of the output projection, heads x head size values per token).
    /// Nothing about the computation changes. Used to measure how much a weight quantizer hurts real activations.
    pub fn enable_dump(&mut self, dir: &str) -> io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut v = Vec::with_capacity(self.cfg.layers);
        for l in 0..self.cfg.layers {
            v.push((
                BufWriter::new(File::create(format!("{dir}/L{l}.xn.f32"))?),
                BufWriter::new(File::create(format!("{dir}/L{l}.o.f32"))?),
            ));
        }
        self.dump = Some(v);
        Ok(())
    }

    /// Use an NVIDIA GPU for the arithmetic of prompt reading (see gpu.rs). Err says why not; the CPU path is then unchanged.
    pub fn enable_gpu(&mut self, min_tokens: usize, budget_mb: Option<usize>) -> Result<String, String> {
        let g = GpuState::new(min_tokens, budget_mb)?;
        let d = g.describe();
        self.gpu = Some(g);
        Ok(d)
    }

    /// Record every token's routed experts to `path` (see `RoutingLog`).
    pub fn enable_routing(&mut self, path: &str) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"MOEROUTE1\n")?;
        for v in [self.cfg.layers, self.cfg.experts, self.cfg.topk] {
            w.write_all(&(v as u32).to_le_bytes())?;
        }
        self.routing = Some(RoutingLog { w, requests: 0 });
        Ok(())
    }

    /// A server request starts and reuses `kept` tokens of the conversation memory (no-op without `--dump-routing`).
    pub fn route_mark(&mut self, kept: usize) {
        if let Some(r) = self.routing.as_mut() {
            r.requests += 1;
            let _ = r.w.write_all(&[0x12]);
            let _ = r.w.write_all(&r.requests.to_le_bytes());
            let _ = r.w.write_all(&(kept as u32).to_le_bytes());
            let _ = r.w.flush();
        }
    }

    pub fn flush_routing(&mut self) {
        if let Some(r) = self.routing.as_mut() {
            let _ = r.w.flush();
        }
    }

    pub fn flush_dump(&mut self) -> io::Result<()> {
        if let Some(d) = self.dump.as_mut() {
            for (a, b) in d.iter_mut() {
                a.flush()?;
                b.flush()?;
            }
        }
        Ok(())
    }

    /// Position of the saved DeltaNet snapshot, if there is one.
    pub fn snapshot_pos(&self) -> Option<usize> {
        self.snap.as_ref().map(|s| s.pos)
    }

    /// Back to an empty conversation: position 0, zero DeltaNet state, no snapshot.
    ///
    /// Everything is cleared here on purpose and never through `truncate`: `truncate(0)` at position 0 has nothing to cut,
    /// so it would leave a half-written (or NaN) DeltaNet state behind after a failed read or a damaged state file.
    pub fn reset(&mut self) {
        self.state.iter_mut().for_each(|s| s.iter_mut().for_each(|v| *v = 0.0));
        for l in 0..self.cfg.layers {
            self.kcache[l].clear();
            self.vcache[l].clear();
            self.guesses[l].clear();
        }
        self.snap = None;
        self.pos = 0;
    }

    /// Write the numbers that decide every future logit: the KV cache of the attention layers, the running state of the
    /// DeltaNet layers (matrix and conv history) and the DeltaNet snapshot. (Position and snapshot position travel in the
    /// state file's header.) Streams in 1 MB pieces; nothing is copied as a whole.
    pub fn write_state(&self, w: &mut impl Write) -> io::Result<()> {
        for l in 0..self.cfg.layers {
            if self.cfg.attn[l] {
                write_u16s(w, &self.kcache[l])?;
                write_u16s(w, &self.vcache[l])?;
            } else {
                write_f32s(w, &self.state[l])?;
            }
        }
        if let Some(sn) = &self.snap {
            for l in 0..self.cfg.layers {
                if !self.cfg.attn[l] {
                    write_f32s(w, &sn.state[l])?;
                }
            }
        }
        Ok(())
    }

    /// Replace the whole state with one written by `write_state` for `pos` tokens (and a snapshot at `snap_pos`). The
    /// previous conversation is dropped first and the arrays are read straight into place, so memory use does not double.
    /// On an error the state is reset to an empty conversation.
    pub fn read_state(&mut self, r: &mut impl Read, pos: usize, snap_pos: Option<usize>) -> io::Result<()> {
        let res = self.read_state_inner(r, pos, snap_pos);
        if res.is_err() {
            self.reset(); // never leave a half-written state to a caller that forgets to
        }
        res
    }

    fn read_state_inner(&mut self, r: &mut impl Read, pos: usize, snap_pos: Option<usize>) -> io::Result<()> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if !self.has_recurrent() && snap_pos.is_some() {
            return Err(bad("a snapshot in a model without DeltaNet layers"));
        }
        if snap_pos.is_some_and(|p| p > pos) {
            return Err(bad("snapshot is past the saved position"));
        }
        self.reset();
        let row = self.cfg.kv_heads * self.cfg.head_dim;
        for l in 0..self.cfg.layers {
            if self.cfg.attn[l] {
                self.kcache[l] = read_u16s(r, pos * row)?;
                self.vcache[l] = read_u16s(r, pos * row)?;
            } else {
                read_f32s_into(r, &mut self.state[l])?;
            }
        }
        if let Some(sp) = snap_pos {
            let mut st: Vec<Vec<f32>> = vec![Vec::new(); self.cfg.layers];
            for l in 0..self.cfg.layers {
                if !self.cfg.attn[l] {
                    st[l] = vec![0f32; self.cfg.lin.state_len()];
                    read_f32s_into(r, &mut st[l])?;
                }
            }
            self.snap = Some(Snapshot { pos: sp, state: st });
        }
        self.pos = pos;
        for g in self.guesses.iter_mut() {
            g.clear();
        }
        Ok(())
    }

    /// True if some layers keep a running state (DeltaNet) instead of a KV cache.
    pub fn has_recurrent(&self) -> bool {
        self.cfg.attn.iter().any(|a| !a)
    }

    fn embed(&self, tok: u32) -> io::Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut b = vec![0u8; h * 2];
        self.pack.file().read_exact_at(&mut b, self.embed_off + tok as u64 * (h as u64 * 2))?;
        Ok(b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect())
    }

    fn probs_topk(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
        let s: f32 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= s);
        let idx = topk(&p, k);
        let w = idx.iter().map(|&i| p[i]).collect();
        (idx, w)
    }

    /// Go back to the first `n` tokens of the conversation (0 = start fresh), so a new
    /// message that repeats them continues from there. Returns how many tokens were kept.
    /// Attention layers can go back anywhere (the KV cache is cut). DeltaNet layers keep a
    /// running state that cannot be cut, so with them the model can only stay where it is
    /// or return to its saved snapshot (if that is not past `n`), otherwise to the start.
    pub fn truncate(&mut self, n: usize) -> usize {
        let mut n = n.min(self.pos);
        if self.has_recurrent() && n != self.pos {
            match &self.snap {
                Some(sn) if sn.pos <= n => {
                    n = sn.pos;
                    for (dst, src) in self.state.iter_mut().zip(&sn.state) {
                        dst.copy_from_slice(src);
                    }
                }
                _ => {
                    // back to the start: the old snapshot belongs to a conversation that is gone, and must not be
                    // restored later next to the KV rows of a different one
                    self.reset();
                    return 0;
                }
            }
        }
        let row = self.cfg.kv_heads * self.cfg.head_dim;
        for l in 0..self.cfg.layers {
            self.kcache[l].truncate(n * row);
            self.vcache[l].truncate(n * row);
            self.guesses[l].clear();
        }
        self.pos = n;
        n
    }

    /// Remember the DeltaNet state at the current position (no-op for attention-only
    /// models). `truncate` can later return here, e.g. to answer the same message again.
    pub fn save_snapshot(&mut self) {
        if !self.has_recurrent() {
            return;
        }
        match &mut self.snap {
            Some(sn) => {
                sn.pos = self.pos;
                for (dst, src) in sn.state.iter_mut().zip(&self.state) {
                    dst.copy_from_slice(src);
                }
            }
            None => self.snap = Some(Snapshot { pos: self.pos, state: self.state.clone() }),
        }
    }

    /// Run one token (decode). Returns the logits for the next token.
    pub fn forward(&mut self, tok: u32) -> io::Result<Vec<f32>> {
        Ok(self.forward_batch(&[tok], false)?.pop().unwrap())
    }

    /// Run several consecutive tokens layer by layer (prompt reading), so every expert is
    /// read once per layer for the whole batch. Per token the math is exactly the same as
    /// in single-token decoding (same kernels, same order), so results are bit-identical.
    /// Returns logits for the last token, or for every token if `all_logits`.
    pub fn forward_batch(&mut self, toks: &[u32], all_logits: bool) -> io::Result<Vec<Vec<f32>>> {
        self.forward_batch_with(toks, all_logits, &mut || {})
    }

    /// Like `forward_batch`, and calls `between_layers` before each layer starts (before the
    /// layer's timing begins, so a pause inside it is not counted as compute). Reading a
    /// long prompt takes minutes on a small CPU, so the heat guard hooks in here instead of
    /// waiting for the end of the batch. The hook must not change the result.
    pub fn forward_batch_with(
        &mut self,
        toks: &[u32],
        all_logits: bool,
        between_layers: &mut dyn FnMut(),
    ) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let (hdim, nh, nkv, hd, nl) = (c.hidden, c.heads, c.kv_heads, c.head_dim, c.layers);
        let (eps, theta, kk, ff, ne) = (c.eps, c.theta, c.topk, c.ffn, c.experts);
        let bt = toks.len();
        let pool = &self.pool;
        let pos0 = self.pos;
        let bf16 = self.cfg.expert_bf16_scales;
        let la = if self.opt.prefetch_width == 0 { 0 } else { self.opt.lookahead };
        let kvd = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut hs: Vec<Vec<f32>> = toks.iter().map(|&t| self.embed(t)).collect::<io::Result<_>>()?;
        if let Some(r) = self.routing.as_mut() {
            let _ = r.w.write_all(&[0x10]);
            let _ = r.w.write_all(&(bt as u32).to_le_bytes());
            let _ = r.w.write_all(&(pos0 as u32).to_le_bytes());
        }
        let rot = self.cfg.rot;
        let ropes: Vec<(Vec<f32>, Vec<f32>)> = (0..bt).map(|b| rope_table(pos0 + b, rot, theta)).collect();
        let gated = self.cfg.qwen35; // Qwen3.5: q projection is [query, gate] per head
        let qw = if gated { 2 * hd } else { hd };
        let mut xn = vec![0f32; hdim];
        let mut xa = QAct::new(hdim);
        let mut qkv = vec![0f32; nh * qw + 2 * nkv * hd];
        let mut att = vec![0f32; nh * hd];
        let mut atq = QAct::new(nh * hd);
        let mut o = vec![0f32; hdim];
        // per token: router inputs/logits (this layer + guesses), routing, quantized input, expert outputs
        let mut rx: Vec<Vec<f32>> = vec![vec![0f32; hdim]; bt * (1 + la)];
        let mut rlog: Vec<Vec<f32>> = vec![vec![0f32; ne]; bt * (1 + la)];
        let mut xq: Vec<QAct> = (0..bt).map(|_| QAct::new(hdim)).collect();
        let mut outs: Vec<Vec<f32>> = vec![vec![0f32; hdim]; bt * kk];
        let mut last_routes: Vec<(usize, Vec<usize>)> = Vec::new(); // (layer, experts of the last tokens)

        for l in 0..nl {
            between_layers();
            self.store.tick();
            let t0 = Instant::now();
            let ly = &self.layers[l];
            if let Some(at) = &ly.attn {
                let wo = at.wo.view();
                let stacked = [at.wq.view(), at.wk.view(), at.wv.view()];
                // With the GPU, the projections of all tokens are done at once (they only need this layer's input states), and the
                // output projection after the loop; the loop keeps the part that has to go token by token.
                let gpu_l = bt > 1 && self.dump.is_none() && self.gpu.as_ref().is_some_and(|g| g.active_for(bt));
                let mut pre: Option<Vec<Vec<f32>>> = None;
                let mut atqs: Vec<QAct> = Vec::new();
                if gpu_l {
                    let xas: Vec<QAct> = hs
                        .iter()
                        .map(|h| {
                            rmsnorm(h, &ly.ln1, eps, &mut xn);
                            let mut a = QAct::new(hdim);
                            a.set(&xn);
                            a
                        })
                        .collect();
                    let refs: Vec<&QAct> = xas.iter().collect();
                    let g = self.gpu.as_mut().unwrap();
                    let parts: Vec<Option<Vec<f32>>> = stacked.iter().map(|w| g.dense(w, &refs)).collect();
                    if parts.iter().all(|p| p.is_some()) {
                        let parts: Vec<Vec<f32>> = parts.into_iter().map(|p| p.unwrap()).collect();
                        pre = Some(
                            (0..bt)
                                .map(|b| stacked.iter().zip(&parts).flat_map(|(w, p)| p[b * w.rows..(b + 1) * w.rows].iter().copied()).collect())
                                .collect(),
                        );
                    } else {
                        g.note_fallback();
                    }
                }
                // ---- attention, token by token (each token sees the ones before it)
                for b in 0..bt {
                    let h = &mut hs[b];
                    let (rc, rs) = (&ropes[b].0, &ropes[b].1);
                    if let Some(p) = &pre {
                        qkv.copy_from_slice(&p[b]);
                    } else {
                        rmsnorm(h, &ly.ln1, eps, &mut xn);
                        if let Some(d) = self.dump.as_mut() {
                            dump_f32(&mut d[l].0, &xn)?;
                        }
                        xa.set(&xn);
                        pool.chunks(&mut qkv, 16, |r0, out| matvec_stacked(&stacked, &xa, r0, out));
                    }
                    let (q, kv) = qkv.split_at_mut(nh * qw);
                    let (k, v) = kv.split_at_mut(kvd);
                    for hh in 0..nh {
                        let qh = &mut q[hh * qw..hh * qw + hd];
                        rmsnorm_inplace(qh, &at.qn, eps);
                        rope(&mut qh[..rot], rc, rs);
                    }
                    for hh in 0..nkv {
                        let kh = &mut k[hh * hd..(hh + 1) * hd];
                        rmsnorm_inplace(kh, &at.kn, eps);
                        rope(&mut kh[..rot], rc, rs);
                    }
                    // KV cache in bfloat16 (the models' native precision): half the RAM
                    self.kcache[l].extend(k.iter().map(|&x| to_bf16(x)));
                    self.vcache[l].extend(v.iter().map(|&x| to_bf16(x)));
                    let (kc, vc) = (&self.kcache[l], &self.vcache[l]);
                    let npos = pos0 + b + 1;
                    let qref = &*q;
                    pool.chunks(&mut att, hd, |i0, out| {
                        let mut sc = vec![0f32; npos];
                        for (j, oh) in out.chunks_mut(hd).enumerate() {
                            let hh = i0 / hd + j;
                            let g = hh / (nh / nkv);
                            let qh = &qref[hh * qw..hh * qw + hd];
                            let mut m = f32::NEG_INFINITY;
                            for p in 0..npos {
                                let s = dot_bf16(qh, &kc[p * kvd + g * hd..p * kvd + (g + 1) * hd]) * scale;
                                sc[p] = s;
                                m = m.max(s);
                            }
                            let mut tot = 0f32;
                            for s in sc.iter_mut() {
                                *s = (*s - m).exp();
                                tot += *s;
                            }
                            oh.iter_mut().for_each(|x| *x = 0.0);
                            for p in 0..npos {
                                axpy_bf16(sc[p] / tot, &vc[p * kvd + g * hd..p * kvd + (g + 1) * hd], oh);
                            }
                        }
                    });
                    if gated {
                        // Qwen3.5: output gate, sigmoid of the second half of each q head
                        for hh in 0..nh {
                            for i in 0..hd {
                                att[hh * hd + i] *= sigmoid(q[hh * qw + hd + i]);
                            }
                        }
                    }
                    if let Some(d) = self.dump.as_mut() {
                        dump_f32(&mut d[l].1, &att)?;
                    }
                    atq.set(&att);
                    if gpu_l {
                        let mut a = QAct::new(nh * hd);
                        a.q.copy_from_slice(&atq.q);
                        a.s.copy_from_slice(&atq.s);
                        atqs.push(a);
                        continue; // the output projection is done for all tokens after the loop
                    }
                    pool.chunks(&mut o, 16, |r0, out| matvec(&wo, &atq, r0, out));
                    for i in 0..hdim {
                        h[i] += o[i];
                    }
                }
                if gpu_l {
                    let refs: Vec<&QAct> = atqs.iter().collect();
                    let y = self.gpu.as_mut().unwrap().dense(&wo, &refs);
                    for b in 0..bt {
                        match &y {
                            Some(y) => hs[b].iter_mut().zip(&y[b * hdim..(b + 1) * hdim]).for_each(|(h, v)| *h += v),
                            None => {
                                pool.chunks(&mut o, 16, |r0, out| matvec(&wo, &atqs[b], r0, out));
                                for i in 0..hdim {
                                    hs[b][i] += o[i];
                                }
                            }
                        }
                    }
                }
            } else {
                // ---- Gated DeltaNet (Qwen3.5/3.6), token by token: a running state
                // replaces the KV cache, so the cost per token does not grow with length
                let li = ly.lin.as_ref().expect("DeltaNet layer without weights");
                let lc = self.cfg.lin;
                let (hk, hv, dk, dv, kc) = (lc.hk, lc.hv, lc.dk, lc.dv, lc.kc);
                let (cd, kd, vd) = (lc.conv_dim(), hk * dk, hv * dv);
                let stacked = [li.qkv.view(), li.z.view()];
                let outw = li.out.view();
                let mut proj = vec![0f32; cd + vd];
                let mut ba = vec![0f32; 2 * hv];
                let mut y = vec![0f32; cd];
                let mut o_all = vec![0f32; vd];
                let mut oq = QAct::new(vd);
                let mut beta = vec![0f32; hv];
                let mut decay = vec![0f32; hv];
                let (smat, hist) = self.state[l].split_at_mut(hv * dk * dv);
                let qscale = 1.0 / (dk as f32).sqrt();
                let gpu_l = bt > 1 && self.dump.is_none() && self.gpu.as_ref().is_some_and(|g| g.active_for(bt));
                let mut pre: Option<Vec<Vec<f32>>> = None;
                let mut xnb: Vec<Vec<f32>> = Vec::new();
                let mut oqs: Vec<QAct> = Vec::new();
                if gpu_l {
                    let mut xas: Vec<QAct> = Vec::with_capacity(bt);
                    for h in hs.iter() {
                        rmsnorm(h, &ly.ln1, eps, &mut xn);
                        let mut a = QAct::new(hdim);
                        a.set(&xn);
                        xas.push(a);
                        xnb.push(xn.clone());
                    }
                    let refs: Vec<&QAct> = xas.iter().collect();
                    let g = self.gpu.as_mut().unwrap();
                    let parts: Vec<Option<Vec<f32>>> = stacked.iter().map(|w| g.dense(w, &refs)).collect();
                    if parts.iter().all(|p| p.is_some()) {
                        let parts: Vec<Vec<f32>> = parts.into_iter().map(|p| p.unwrap()).collect();
                        pre = Some(
                            (0..bt)
                                .map(|b| stacked.iter().zip(&parts).flat_map(|(w, p)| p[b * w.rows..(b + 1) * w.rows].iter().copied()).collect())
                                .collect(),
                        );
                    } else {
                        g.note_fallback();
                    }
                }
                for b in 0..bt {
                    let h = &mut hs[b];
                    if let Some(p) = &pre {
                        proj.copy_from_slice(&p[b]);
                        xn.copy_from_slice(&xnb[b]);
                    } else {
                        rmsnorm(h, &ly.ln1, eps, &mut xn);
                        if let Some(d) = self.dump.as_mut() {
                            dump_f32(&mut d[l].0, &xn)?;
                        }
                        xa.set(&xn);
                        pool.chunks(&mut proj, 16, |r0, out| matvec_stacked(&stacked, &xa, r0, out));
                    }
                    matvec_f32(&li.ba, hdim, &xn, &mut ba);
                    // causal depthwise conv over the last `kc` inputs (oldest first), then silu
                    let x = &proj[..cd];
                    for c in 0..cd {
                        let w = &li.conv[c * kc..(c + 1) * kc];
                        let mut acc = 0f32;
                        for j in 0..kc - 1 {
                            acc += w[j] * hist[j * cd + c];
                        }
                        acc += w[kc - 1] * x[c];
                        y[c] = silu(acc);
                    }
                    hist.copy_within(cd.., 0);
                    hist[(kc - 2) * cd..].copy_from_slice(x);
                    // l2-normalize q and k per key head; q also by 1/sqrt(dk)
                    for hh in 0..2 * hk {
                        let v = &mut y[hh * dk..(hh + 1) * dk];
                        let r = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() + 1e-6).sqrt();
                        let f = if hh < hk { r * qscale } else { r };
                        v.iter_mut().for_each(|a| *a *= f);
                    }
                    for hh in 0..hv {
                        beta[hh] = sigmoid(ba[hh]);
                        decay[hh] = (-li.alog[hh].exp() * softplus(ba[hv + hh] + li.dtb[hh])).exp();
                    }
                    // delta rule per value head (heads are independent), then gated RMSNorm
                    {
                        let (sbase, obase) = (smat.as_mut_ptr() as usize, o_all.as_mut_ptr() as usize);
                        let (yr, pr, br, gr) = (&y, &proj, &beta, &decay);
                        let rep = hv / hk;
                        pool.run(hv, |hh| {
                            // Safety: each task touches only its own head's state and output.
                            let s = unsafe { std::slice::from_raw_parts_mut((sbase as *mut f32).add(hh * dk * dv), dk * dv) };
                            let o = unsafe { std::slice::from_raw_parts_mut((obase as *mut f32).add(hh * dv), dv) };
                            let kh = hh / rep; // key heads are shared by consecutive value heads
                            let q = &yr[kh * dk..(kh + 1) * dk];
                            let k = &yr[kd + kh * dk..kd + (kh + 1) * dk];
                            let v = &yr[2 * kd + hh * dv..2 * kd + (hh + 1) * dv];
                            let g = gr[hh];
                            s.iter_mut().for_each(|a| *a *= g);
                            let mut delta = vec![0f32; dv];
                            for i in 0..dk {
                                let ki = k[i];
                                for (d, &sv) in delta.iter_mut().zip(&s[i * dv..(i + 1) * dv]) {
                                    *d += sv * ki;
                                }
                            }
                            for j in 0..dv {
                                delta[j] = (v[j] - delta[j]) * br[hh];
                            }
                            o.iter_mut().for_each(|a| *a = 0.0);
                            for i in 0..dk {
                                let (ki, qi) = (k[i], q[i]);
                                for ((sv, &d), ov) in s[i * dv..(i + 1) * dv].iter_mut().zip(&delta).zip(o.iter_mut()) {
                                    *sv += ki * d;
                                    *ov += *sv * qi;
                                }
                            }
                            let z = &pr[cd + hh * dv..cd + (hh + 1) * dv];
                            let r = 1.0 / (o.iter().map(|a| a * a).sum::<f32>() / dv as f32 + eps).sqrt();
                            for j in 0..dv {
                                o[j] = o[j] * r * li.norm[j] * silu(z[j]);
                            }
                        });
                    }
                    if let Some(d) = self.dump.as_mut() {
                        dump_f32(&mut d[l].1, &o_all)?;
                    }
                    oq.set(&o_all);
                    if gpu_l {
                        let mut a = QAct::new(vd);
                        a.q.copy_from_slice(&oq.q);
                        a.s.copy_from_slice(&oq.s);
                        oqs.push(a);
                        continue; // the output projection is done for all tokens after the loop
                    }
                    pool.chunks(&mut o, 16, |r0, out| matvec(&outw, &oq, r0, out));
                    for i in 0..hdim {
                        h[i] += o[i];
                    }
                }
                if gpu_l {
                    let refs: Vec<&QAct> = oqs.iter().collect();
                    let y = self.gpu.as_mut().unwrap().dense(&outw, &refs);
                    for b in 0..bt {
                        match &y {
                            Some(y) => hs[b].iter_mut().zip(&y[b * hdim..(b + 1) * hdim]).for_each(|(h, v)| *h += v),
                            None => {
                                pool.chunks(&mut o, 16, |r0, out| matvec(&outw, &oqs[b], r0, out));
                                for i in 0..hdim {
                                    hs[b][i] += o[i];
                                }
                            }
                        }
                    }
                }
            }
            for b in 0..bt {
                if !hs[b].iter().all(|v| v.is_finite()) {
                    return Err(non_finite(l, pos0 + b, if self.cfg.attn[l] { "after the attention layer" } else { "after the DeltaNet layer" }));
                }
            }
            let t1 = Instant::now();
            self.timing.attn += (t1 - t0).as_secs_f64();

            // ---- routers for every token: this layer's, plus guesses for the next layers
            let nr = (0..=la).take_while(|&d| l + d < nl).count();
            for b in 0..bt {
                for d in 0..nr {
                    rmsnorm(&hs[b], &self.layers[l + d].ln2, eps, &mut rx[b * (1 + la) + d]);
                }
            }
            {
                let lb: Vec<usize> = rlog.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                let (layers, rxr) = (&self.layers, &rx);
                pool.run(bt * nr, |t| {
                    let (b, d) = (t / nr, t % nr);
                    let i = b * (1 + la) + d;
                    // Safety: each task writes only its own logits vector.
                    let out = unsafe { std::slice::from_raw_parts_mut(lb[i] as *mut f32, ne) };
                    matvec_f32(&layers[l + d].router, hdim, &rxr[i], out);
                });
            }
            let mut routes: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(bt);
            for b in 0..bt {
                let (idx, mut w) = Self::probs_topk(&rlog[b * (1 + la)], kk);
                if self.cfg.norm_topk {
                    let s: f32 = w.iter().sum();
                    w.iter_mut().for_each(|x| *x /= s);
                }
                xq[b].set(&rx[b * (1 + la)]);
                routes.push((idx, w));
            }
            if let Some(r) = self.routing.as_mut() {
                let _ = r.w.write_all(&[0x11, l as u8]);
                for (idx, _) in routes.iter() {
                    for &e in idx {
                        let _ = r.w.write_all(&(e as u16).to_le_bytes());
                    }
                }
            }
            if bt > 1 {
                let mut es: Vec<usize> = routes[bt.saturating_sub(8)..].iter().flat_map(|(i, _)| i.iter().copied()).collect();
                es.sort_unstable();
                es.dedup();
                last_routes.push((l, es));
            }
            // experts needed now (union over the batch), in order of first use
            let mut order: Vec<usize> = Vec::new();
            let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
            for (b, (idx, _)) in routes.iter().enumerate() {
                for (j, &e) in idx.iter().enumerate() {
                    if users[e].is_empty() {
                        order.push(e);
                    }
                    users[e].push((b, j));
                }
            }
            for &e in &order {
                self.store.prefetch(l * ne + e, 2, true); // read before any guesses
            }
            // guesses for the next layers (queued behind this layer's reads)
            for d in 1..nr {
                let width = if d == 1 { self.opt.prefetch_width } else { self.opt.prefetch_width2 };
                if width == 0 {
                    break;
                }
                for b in 0..bt {
                    let (pidx, _) = Self::probs_topk(&rlog[b * (1 + la) + d], width.min(ne));
                    for e in pidx {
                        self.store.prefetch((l + d) * ne + e, (d + 1) as u64, false);
                        if bt == 1 && !self.guesses[l + d].contains(&e) {
                            self.guesses[l + d].push(e);
                        }
                    }
                }
            }
            let t2 = Instant::now();
            self.timing.predict += (t2 - t1).as_secs_f64();

            // ---- shared expert (Qwen3.5/3.6): weights in RAM, computed while the routed
            // experts are being read; added after them, scaled by sigmoid(gate . x)
            let mut sh_out: Vec<(f32, Vec<f32>)> = Vec::new();
            if let Some(sh) = &self.layers[l].shared {
                let fs = self.cfg.shared_ffn;
                let gu = [sh.g.view(), sh.u.view()];
                let dn = sh.d.view();
                let mut gu_out = vec![0f32; 2 * fs];
                let mut hm = vec![0f32; fs];
                let mut hq = QAct::new(fs);
                // on the GPU: gate and up for all tokens, silu on the CPU (as always), then down for all tokens
                let gpu_s = bt > 1 && self.dump.is_none() && self.gpu.as_ref().is_some_and(|g| g.active_for(bt));
                let mut sh_done = false;
                if gpu_s {
                    let g = self.gpu.as_mut().unwrap();
                    let refs: Vec<&QAct> = xq.iter().collect();
                    let (yg, yu) = (g.dense(&sh.g.view(), &refs), g.dense(&sh.u.view(), &refs));
                    let yd = match (&yg, &yu) {
                        (Some(yg), Some(yu)) => {
                            let hqs: Vec<QAct> = (0..bt)
                                .map(|b| {
                                    for i in 0..fs {
                                        hm[i] = silu(yg[b * fs + i]) * yu[b * fs + i];
                                    }
                                    let mut a = QAct::new(fs);
                                    a.set(&hm);
                                    a
                                })
                                .collect();
                            let hr: Vec<&QAct> = hqs.iter().collect();
                            g.dense(&dn, &hr)
                        }
                        _ => None,
                    };
                    match yd {
                        Some(yd) => {
                            sh_done = true;
                            for b in 0..bt {
                                let mut gl = [0f32; 1];
                                matvec_f32(&sh.gate, hdim, &rx[b * (1 + la)], &mut gl);
                                sh_out.push((sigmoid(gl[0]), yd[b * hdim..(b + 1) * hdim].to_vec()));
                            }
                        }
                        None => g.note_fallback(),
                    }
                }
                for b in 0..bt {
                    if sh_done {
                        break; // done on the GPU
                    }
                    pool.chunks(&mut gu_out, 16, |r0, out| matvec_stacked(&gu, &xq[b], r0, out));
                    for i in 0..fs {
                        hm[i] = silu(gu_out[i]) * gu_out[fs + i];
                    }
                    hq.set(&hm);
                    let mut y = vec![0f32; hdim];
                    pool.chunks(&mut y, 16, |r0, out| matvec(&dn, &hq, r0, out));
                    let mut gl = [0f32; 1];
                    matvec_f32(&sh.gate, hdim, &rx[b * (1 + la)], &mut gl);
                    sh_out.push((sigmoid(gl[0]), y));
                }
            }

            // ---- experts: blocks already in RAM first, then in arrival order; each expert
            // is computed for all of its tokens as soon as its block is there
            // Readiness is read ONCE per expert, before sorting. Sorting with a key that asks the cache (which the reader threads change
            // while the sort runs) is an inconsistent order, and the sort aborts the process when it notices (it did, on long prompts).
            let not_ready: Vec<(bool, usize)> = order.iter().map(|&e| (!self.store.is_ready(l * ne + e), e)).collect();
            let mut not_ready = not_ready;
            not_ready.sort_by_key(|&(nr, _)| nr); // stable: ready experts first, the rest in order of first use
            order = not_ready.into_iter().map(|(_, e)| e).collect();
            let compute_ns = AtomicU64::new(0);
            let gpu_e = bt > 1 && self.dump.is_none() && self.gpu.as_ref().is_some_and(|g| g.active_for(bt));
            if gpu_e {
                // routed experts on the GPU, one after the other in order of arrival from the SSD: the block is copied to the card, the
                // gate and up products run for all its tokens, silu and the re-quantization on the CPU (as always), then the down product
                let tg = Instant::now();
                let g = self.gpu.as_mut().unwrap();
                for &e in &order {
                    let blk = self.store.get(l * ne + e);
                    let [wg, wu, wd] = expert_views(&blk, hdim, ff, bf16);
                    let toks = &users[e];
                    let acts: Vec<&QAct> = toks.iter().map(|&(b, _)| &xq[b]).collect();
                    let done = (|| -> Option<()> {
                        if !g.load_expert(&wg, &wu, &wd) {
                            return None;
                        }
                        let yg = g.expert_product(0, &acts)?;
                        let yu = g.expert_product(1, &acts)?;
                        let mut gv = vec![0f32; ff];
                        let hqs: Vec<QAct> = (0..toks.len())
                            .map(|t| {
                                for i in 0..ff {
                                    gv[i] = silu(yg[t * ff + i]) * yu[t * ff + i];
                                }
                                let mut a = QAct::new(ff);
                                a.set(&gv);
                                a
                            })
                            .collect();
                        let hr: Vec<&QAct> = hqs.iter().collect();
                        let yd = g.expert_product(2, &hr)?;
                        for (t, &(b, j)) in toks.iter().enumerate() {
                            outs[b * kk + j].copy_from_slice(&yd[t * hdim..(t + 1) * hdim]);
                        }
                        Some(())
                    })();
                    if done.is_none() {
                        g.note_fallback();
                        let (mut gv, mut uv, mut hq) = (vec![0f32; ff], vec![0f32; ff], QAct::new(ff));
                        for &(b, j) in toks.iter() {
                            matvec(&wg, &xq[b], 0, &mut gv);
                            matvec(&wu, &xq[b], 0, &mut uv);
                            for i in 0..ff {
                                gv[i] = silu(gv[i]) * uv[i];
                            }
                            hq.set(&gv);
                            matvec(&wd, &hq, 0, &mut outs[b * kk + j]);
                        }
                    }
                }
                compute_ns.fetch_add(tg.elapsed().as_nanos() as u64 * pool.threads.min(order.len().max(1)) as u64, Ordering::Relaxed);
            } else {
                let obase: Vec<usize> = outs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                let (store, users, xq, order) = (&self.store, &users, &xq, &order);
                let cns = &compute_ns;
                pool.run(order.len(), |t| {
                    let e = order[t];
                    let blk = store.get(l * ne + e);
                    let tc = Instant::now();
                    let [wg, wu, wd] = expert_views(&blk, hdim, ff, bf16);
                    let mut g = vec![0f32; ff];
                    let mut u = vec![0f32; ff];
                    let mut hq = QAct::new(ff);
                    for &(b, j) in &users[e] {
                        matvec(&wg, &xq[b], 0, &mut g);
                        matvec(&wu, &xq[b], 0, &mut u);
                        for i in 0..ff {
                            g[i] = silu(g[i]) * u[i];
                        }
                        hq.set(&g);
                        // Safety: each (token, slot) output is written by exactly one task.
                        let y = unsafe { std::slice::from_raw_parts_mut(obase[b * kk + j] as *mut f32, hdim) };
                        matvec(&wd, &hq, 0, y);
                    }
                    cns.fetch_add(tc.elapsed().as_nanos() as u64, Ordering::Relaxed);
                });
            }
            // fixed summation order per token: identical for any batch size or thread count
            for (b, (idx, w)) in routes.iter().enumerate() {
                let h = &mut hs[b];
                for j in 0..idx.len() {
                    let y = &outs[b * kk + j];
                    for i in 0..hdim {
                        h[i] += w[j] * y[i];
                    }
                }
                if let Some((g, y)) = sh_out.get(b) {
                    for i in 0..hdim {
                        h[i] += g * y[i];
                    }
                }
            }
            for b in 0..bt {
                if !hs[b].iter().all(|v| v.is_finite()) {
                    return Err(non_finite(l, pos0 + b, "after the experts and the shared expert"));
                }
            }
            // ---- refine the guess for the next layer from the newer hidden state: add what
            // it now expects, withdraw queued guesses it now finds unlikely (decode only)
            if bt == 1 && self.opt.refine && la > 0 && l + 1 < nl {
                let tr = Instant::now();
                let w1 = self.opt.prefetch_width.min(ne);
                let mut xr = vec![0f32; hdim];
                rmsnorm(&hs[0], &self.layers[l + 1].ln2, eps, &mut xr);
                let mut lg = vec![0f32; ne];
                matvec_f32(&self.layers[l + 1].router, hdim, &xr, &mut lg);
                let (keep, _) = Self::probs_topk(&lg, (w1 + 4).min(ne)); // generous: cancel only clearly unlikely
                for &e in &keep[..w1] {
                    self.store.prefetch((l + 1) * ne + e, 2, false);
                }
                for &e in &self.guesses[l + 1] {
                    if !keep.contains(&e) {
                        self.store.cancel_guess((l + 1) * ne + e);
                    }
                }
                self.timing.predict += tr.elapsed().as_secs_f64();
            }
            self.guesses[l].clear();
            let wall = t2.elapsed().as_secs_f64();
            let busy = compute_ns.load(Ordering::Relaxed) as f64 / 1e9 / pool.threads.min(order.len().max(1)) as f64;
            self.timing.moe += wall;
            self.timing.stall += (wall - busy).max(0.0);
            if let Ok(path) = std::env::var("MOE_DEBUG_DUMP") {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
                for h in &hs {
                    let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
                    f.write_all(&bytes)?;
                }
            }
        }

        // ---- after reading a prompt: keep the experts of its last tokens, layer 0 last
        // (most recent), because generation starts with them
        if bt > 1 {
            let keys: Vec<usize> = last_routes.iter().rev().flat_map(|(l, es)| es.iter().map(move |&e| l * ne + e)).collect();
            self.store.touch(&keys);
        }

        // ---- output head: only where logits are needed (prompt reading needs just the last)
        let t0 = Instant::now();
        let lm = self.lm_head.view();
        let mut res = Vec::new();
        for b in 0..bt {
            if !all_logits && b + 1 != bt {
                continue;
            }
            rmsnorm(&hs[b], &self.norm, eps, &mut xn);
            xa.set(&xn);
            let mut logits = vec![0f32; self.cfg.vocab];
            pool.chunks(&mut logits, 16, |r0, out| matvec(&lm, &xa, r0, out));
            res.push(logits);
        }
        self.timing.head += t0.elapsed().as_secs_f64();
        self.pos += bt;
        Ok(res)
    }
}
