//! Saving a conversation's complete numeric state to a file and loading it back, so that picking a conversation up again
//! costs reading one file instead of reading the whole conversation through the model again.
//!
//! What a state file holds: the tokens the model has read, the model's state after them (the KV cache of the attention
//! layers, the DeltaNet layers' running state and conv history, and the DeltaNet snapshot used to answer the same message
//! again), and the exact tokens of recent answers (so the next turn's history matches the saved tokens even after a restart).
//! Loading restores the state exactly: the next logits are bit-identical to those of a model that never stopped.
//!
//! Safety: a file is used only if its fingerprint (pack, tokenizer, kernels, model shape) matches the running engine and its
//! checksum verifies; anything else is refused and the caller reads the conversation again. A refused or failed load leaves
//! the model in a clean empty state, never a half-loaded one. Files are written to a temporary name, flushed to disk and
//! renamed, with mode 0600 (they contain the user's conversations).
//!
//! Layout: "MOESTAT1" | u32 version | u32 header length | header | model state | u64 checksum of everything before it.

use crate::model::Model;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"MOESTAT1";
pub const VERSION: u32 = 1;
const NONE: u64 = u64::MAX;

/// A fast streaming hash for detecting corruption and mismatches (not cryptographic). The result does not depend on how the
/// input is cut into calls.
#[derive(Clone)]
pub struct StreamHash {
    h: u64,
    tail: [u8; 8],
    tl: usize,
}

impl StreamHash {
    pub fn new() -> StreamHash {
        StreamHash { h: 0xcbf29ce484222325, tail: [0; 8], tl: 0 }
    }
    fn word(&mut self, w: u64) {
        self.h = (self.h ^ w).wrapping_mul(0x9E3779B97F4A7C15);
        self.h ^= self.h >> 29;
    }
    pub fn update(&mut self, mut b: &[u8]) {
        if self.tl > 0 {
            let take = (8 - self.tl).min(b.len());
            self.tail[self.tl..self.tl + take].copy_from_slice(&b[..take]);
            self.tl += take;
            b = &b[take..];
            if self.tl < 8 {
                return;
            }
            let w = u64::from_le_bytes(self.tail);
            self.word(w);
            self.tl = 0;
        }
        let mut it = b.chunks_exact(8);
        for c in &mut it {
            self.word(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let r = it.remainder();
        self.tail[..r.len()].copy_from_slice(r);
        self.tl = r.len();
    }
    pub fn finish(&self) -> u64 {
        let mut s = self.clone();
        let mut last = [0u8; 8];
        last[..s.tl].copy_from_slice(&s.tail[..s.tl]);
        s.word(u64::from_le_bytes(last) ^ ((s.tl as u64) << 56));
        s.word(0xA5A5_5A5A_DEAD_BEEF);
        s.h
    }
}

/// Hash of a file's bytes (used for the tokenizer in the fingerprint).
pub fn hash_file(path: &str) -> u64 {
    let mut h = StreamHash::new();
    if let Ok(mut f) = File::open(path) {
        let mut buf = vec![0u8; 1 << 20];
        while let Ok(n) = f.read(&mut buf) {
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
    }
    h.finish()
}

struct HashWrite<W: Write> {
    inner: W,
    hash: StreamHash,
}
impl<W: Write> Write for HashWrite<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(b)?;
        self.hash.update(&b[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct HashRead<R: Read> {
    inner: R,
    hash: StreamHash,
}
impl<R: Read> Read for HashRead<R> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(b)?;
        self.hash.update(&b[..n]);
        Ok(n)
    }
}

/// Everything about a saved state except the model arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub fingerprint: u64,
    pub pos: usize,
    pub snap_pos: Option<usize>,
    pub ids: Vec<u32>,                   // the tokens the model has read (ids.len() == pos)
    pub answers: Vec<(String, Vec<u32>)>, // recent answers: text -> the exact tokens generated
}

fn w32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn w64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn r32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn r64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

fn write_header(w: &mut impl Write, m: &Meta) -> io::Result<()> {
    let mut h: Vec<u8> = Vec::new();
    w64(&mut h, m.fingerprint)?;
    w64(&mut h, m.pos as u64)?;
    w64(&mut h, m.snap_pos.map_or(NONE, |p| p as u64))?;
    w32(&mut h, m.ids.len() as u32)?;
    for &t in &m.ids {
        w32(&mut h, t)?;
    }
    w32(&mut h, m.answers.len() as u32)?;
    for (text, toks) in &m.answers {
        w32(&mut h, text.len() as u32)?;
        h.extend_from_slice(text.as_bytes());
        w32(&mut h, toks.len() as u32)?;
        for &t in toks {
            w32(&mut h, t)?;
        }
    }
    w.write_all(MAGIC)?;
    w32(w, VERSION)?;
    w32(w, h.len() as u32)?;
    w.write_all(&h)
}

fn read_header(r: &mut impl Read) -> io::Result<Meta> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(bad("not a state file"));
    }
    if r32(r)? != VERSION {
        return Err(bad("state file version differs"));
    }
    let hl = r32(r)? as usize;
    if hl > 1 << 28 {
        return Err(bad("state header too large"));
    }
    let mut h = vec![0u8; hl];
    r.read_exact(&mut h)?;
    let mut c = &h[..];
    let fingerprint = r64(&mut c)?;
    let pos = r64(&mut c)? as usize;
    let sp = r64(&mut c)?;
    let n = r32(&mut c)? as usize;
    if n > 1 << 26 || n * 4 > c.len() {
        return Err(bad("bad token count"));
    }
    let mut ids = Vec::with_capacity(n);
    for _ in 0..n {
        ids.push(r32(&mut c)?);
    }
    let na = r32(&mut c)? as usize;
    let mut answers = Vec::new();
    for _ in 0..na {
        let tl = r32(&mut c)? as usize;
        if tl > c.len() {
            return Err(bad("bad answer"));
        }
        let text = String::from_utf8(c[..tl].to_vec()).map_err(|_| bad("answer is not UTF-8"))?;
        c = &c[tl..];
        let nt = r32(&mut c)? as usize;
        if nt * 4 > c.len() {
            return Err(bad("bad answer tokens"));
        }
        let mut toks = Vec::with_capacity(nt);
        for _ in 0..nt {
            toks.push(r32(&mut c)?);
        }
        answers.push((text, toks));
    }
    Ok(Meta { fingerprint, pos, snap_pos: if sp == NONE { None } else { Some(sp as usize) }, ids, answers })
}

/// Read only the header (to list saved states without reading their arrays).
pub fn read_meta(path: &Path) -> io::Result<Meta> {
    read_header(&mut BufReader::new(File::open(path)?))
}

/// Write the state to `path`: temporary file, flush to disk, rename. Returns the file size.
pub fn save(path: &Path, meta: &Meta, m: &Model) -> io::Result<u64> {
    if meta.ids.len() != meta.pos || meta.pos != m.pos {
        return Err(bad("tokens and model position disagree"));
    }
    let tmp = path.with_extension("tmp");
    let file = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
    let result = (|| {
        let mut w = HashWrite { inner: BufWriter::with_capacity(1 << 20, &file), hash: StreamHash::new() };
        write_header(&mut w, meta)?;
        m.write_state(&mut w)?;
        let sum = w.hash.finish();
        w64(&mut w.inner, sum)?;
        w.inner.flush()?;
        drop(w);
        file.sync_all()?;
        fs::rename(&tmp, path)?;
        file.metadata().map(|md| md.len())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Load a state file into the model. The file must carry `fingerprint` and fit in `max_ctx` tokens; the checksum is verified
/// after the arrays are read. On any failure the model is left empty (position 0), so the caller can read the conversation
/// from the start.
pub fn load(path: &Path, fingerprint: u64, max_ctx: usize, m: &mut Model) -> io::Result<Meta> {
    let file = File::open(path)?;
    let mut r = HashRead { inner: BufReader::with_capacity(1 << 20, file), hash: StreamHash::new() };
    let meta = read_header(&mut r)?;
    if meta.fingerprint != fingerprint {
        return Err(bad("state belongs to a different pack, tokenizer or kernel"));
    }
    if meta.pos > max_ctx || meta.ids.len() != meta.pos {
        return Err(bad("state is longer than --max-context"));
    }
    if let Err(e) = m.read_state(&mut r, meta.pos, meta.snap_pos) {
        m.reset();
        return Err(e);
    }
    let want = r.hash.finish();
    let got = r64(&mut r.inner).map_err(|e| {
        m.reset();
        e
    })?;
    if got != want {
        m.reset();
        return Err(bad("checksum mismatch (the file is damaged)"));
    }
    Ok(meta)
}

/// Fingerprint of everything that decides whether a saved state is valid for this engine: the pack (size, header and content),
/// the tokenizer, the kernels (AVX2 and SSE are not bit-identical) and the model's shape.
pub fn fingerprint(pack_len: u64, pack_header_hash: u64, pack_content_hash: u64, tokenizer_hash: u64, kernels: &str, shape: &[usize]) -> u64 {
    let mut h = StreamHash::new();
    h.update(&(VERSION as u64).to_le_bytes());
    h.update(&pack_len.to_le_bytes());
    h.update(&pack_header_hash.to_le_bytes());
    h.update(&pack_content_hash.to_le_bytes());
    h.update(&tokenizer_hash.to_le_bytes());
    h.update(kernels.as_bytes());
    for s in shape {
        h.update(&(*s as u64).to_le_bytes());
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_does_not_depend_on_chunking() {
        let data: Vec<u8> = (0..10_000u32).map(|i| (i * 31 % 251) as u8).collect();
        let mut a = StreamHash::new();
        a.update(&data);
        let mut b = StreamHash::new();
        for c in data.chunks(7) {
            b.update(c);
        }
        let mut c = StreamHash::new();
        for (i, ch) in data.chunks(1).enumerate() {
            if i % 3 == 0 {
                c.update(ch);
            } else {
                c.update(ch);
            }
        }
        assert_eq!(a.finish(), b.finish());
        assert_eq!(a.finish(), c.finish());
        let mut d = StreamHash::new();
        let mut flipped = data.clone();
        flipped[5000] ^= 1;
        d.update(&flipped);
        assert_ne!(a.finish(), d.finish());
        let mut e = StreamHash::new();
        e.update(&data[..9_999]);
        assert_ne!(a.finish(), e.finish(), "a shorter input must hash differently");
    }

    #[test]
    fn header_round_trips() {
        let m = Meta {
            fingerprint: 0x1234_5678_9abc_def0,
            pos: 3,
            snap_pos: Some(2),
            ids: vec![1, 2, 3],
            answers: vec![("héllo".to_string(), vec![9, 8, 7]), (String::new(), vec![])],
        };
        let mut buf: Vec<u8> = Vec::new();
        write_header(&mut buf, &m).unwrap();
        assert_eq!(read_header(&mut &buf[..]).unwrap(), m);
        let none = Meta { snap_pos: None, ..m.clone() };
        let mut buf2: Vec<u8> = Vec::new();
        write_header(&mut buf2, &none).unwrap();
        assert_eq!(read_header(&mut &buf2[..]).unwrap().snap_pos, None);
        // garbage and truncation are refused, not trusted
        assert!(read_header(&mut &b"NOTASTATE_____"[..]).is_err());
        assert!(read_header(&mut &buf[..buf.len() - 3]).is_err());
    }
}
