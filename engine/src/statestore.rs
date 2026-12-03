//! A folder of saved conversation states (`--state-dir`) and the rules for using it.
//!
//! The chat API is stateless: every request carries the whole conversation. The server keeps ONE conversation in memory. When a
//! request is for a different conversation, the one in memory is written to this folder (if enough of it would be lost), and
//! when a request continues a conversation that is in the folder, its state is loaded instead of reading it through the model
//! again. Which saved state fits a request is decided purely by comparing token lists, with the same rules the in-memory
//! conversation follows (`reuse_len`), so a restored conversation behaves exactly like one that never left memory.
//!
//! Also kept here: a log of recent answers (text and the exact tokens that were generated), so the history of a conversation
//! re-renders to the same tokens after a restart or after other conversations have pushed its answers out of memory.
//! Everything in the folder is private (mode 0600, folder 0700): it contains the user's conversations.

use crate::model::Model;
use crate::statefile::{self, Meta};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// Do not bother saving conversations shorter than this (reading them again is quick).
pub const MIN_SAVE_TOKENS: usize = 64;
/// A restore must win at least this many tokens over what is already in memory.
pub const MIN_GAIN: usize = 16;
/// Answers kept for re-rendering histories.
pub const MAX_ANSWERS: usize = 2048;

pub struct Saved {
    pub path: PathBuf,
    pub pos: usize,
    pub snap_pos: Option<usize>,
    pub ids: Vec<u32>,
    pub bytes: u64,
    pub used: u64, // last use (a counter), for eviction
}

pub fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// How many tokens of a state (the one in memory, or a saved one) can be kept for `prompt`, given that the state's own tokens
/// share `lcp_len` leading tokens with the prompt. At least one new token must be left to read, so the model produces fresh
/// logits. A model with only attention layers can use any common prefix (the KV cache is cut back); a model with DeltaNet layers
/// can only keep its whole state or go back to its snapshot, because a recurrent state cannot be cut.
pub fn reuse_len(recurrent: bool, pos: usize, snap_pos: Option<usize>, lcp_len: usize, prompt_len: usize) -> usize {
    let cap = prompt_len.saturating_sub(1);
    if !recurrent {
        return lcp_len.min(cap).min(pos);
    }
    if lcp_len >= pos && pos <= cap {
        return pos;
    }
    if let Some(sp) = snap_pos {
        if sp <= lcp_len && sp <= cap {
            return sp;
        }
    }
    0
}

/// The saved state that saves the most reading for `prompt`: (index, tokens kept). Ties go to the most recently used.
pub fn best_restore(entries: &[Saved], prompt: &[u32], recurrent: bool) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (i, e) in entries.iter().enumerate() {
        let u = reuse_len(recurrent, e.pos, e.snap_pos, lcp(&e.ids, prompt), prompt.len());
        if u == 0 {
            continue;
        }
        if best.is_none_or(|(bi, bu)| u > bu || (u == bu && e.used > entries[bi].used)) {
            best = Some((i, u));
        }
    }
    best
}

pub struct StateStore {
    pub dir: PathBuf,
    pub fp: u64,
    pub max_bytes: u64,
    pub entries: Vec<Saved>,
    clock: u64,
    counter: u64,
    answers_path: PathBuf,
    pub writable: bool,
}

fn file_name(counter: u64, pos: usize) -> String {
    let ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("c{:x}_{:x}_{}.state", ns, counter, pos)
}

/// One log per fingerprint: the logged tokens only mean something for the tokenizer (and pack) that generated them, and
/// one folder can be used with several models in turn. (Before 0.9.1 a single `answers.log` was shared by all of them.)
fn answers_file_name(fp: u64) -> String {
    format!("answers-{fp:016x}.log")
}

impl StateStore {
    /// Open (creating it, private) the folder and index the saved states that belong to this engine. States made by another pack,
    /// tokenizer or kernels, or too long for `max_ctx`, are left alone and ignored. Leftover temporary files are removed.
    pub fn open(dir: &Path, fp: u64, max_bytes: u64, max_ctx: usize) -> io::Result<StateStore> {
        fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        let mut entries = Vec::new();
        let mut counter = 0;
        for ent in fs::read_dir(dir)?.flatten() {
            let p = ent.path();
            match p.extension().and_then(|e| e.to_str()) {
                Some("tmp") => {
                    let _ = fs::remove_file(&p);
                }
                Some("state") => {
                    counter += 1;
                    let Ok(meta) = statefile::read_meta(&p) else { continue };
                    if meta.fingerprint != fp || meta.pos > max_ctx || meta.ids.len() != meta.pos {
                        continue;
                    }
                    let bytes = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    entries.push(Saved { path: p, pos: meta.pos, snap_pos: meta.snap_pos, ids: meta.ids, bytes, used: 0 });
                }
                _ => {}
            }
        }
        // oldest files first = least recently used first
        entries.sort_by_key(|e| fs::metadata(&e.path).and_then(|m| m.modified()).ok());
        for (i, e) in entries.iter_mut().enumerate() {
            e.used = i as u64;
        }
        let clock = entries.len() as u64;
        let writable = {
            let probe = dir.join(".write-test");
            let ok = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&probe).is_ok();
            let _ = fs::remove_file(&probe);
            ok
        };
        Ok(StateStore { dir: dir.to_path_buf(), fp, max_bytes, entries, clock, counter, answers_path: dir.join(answers_file_name(fp)), writable })
    }

    pub fn total_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    fn remove(&mut self, i: usize) {
        let e = self.entries.remove(i);
        let _ = fs::remove_file(&e.path);
    }

    /// Save the model's state. States that are only an older, shorter copy of the same conversation are deleted; if a longer copy
    /// is already saved nothing is written. Least recently used states go when the folder would grow past its limit.
    /// Returns the bytes written (0 if nothing needed saving).
    pub fn save(&mut self, ids: &[u32], m: &Model) -> io::Result<u64> {
        if !self.writable {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "the state folder is not writable"));
        }
        if self.entries.iter().any(|e| e.ids.len() >= ids.len() && e.ids[..ids.len()] == *ids) {
            return Ok(0); // a copy that already contains this conversation
        }
        let meta = Meta { fingerprint: self.fp, pos: m.pos, snap_pos: m.snapshot_pos(), ids: ids.to_vec(), answers: Vec::new() };
        self.counter += 1;
        let path = self.dir.join(file_name(self.counter, m.pos));
        let bytes = statefile::save(&path, &meta, m)?;
        // older copies of this conversation (their tokens are a prefix of these) are redundant now
        let mut i = 0;
        while i < self.entries.len() {
            if ids.len() >= self.entries[i].ids.len() && ids[..self.entries[i].ids.len()] == self.entries[i].ids[..] {
                self.remove(i);
            } else {
                i += 1;
            }
        }
        self.clock += 1;
        self.entries.push(Saved { path, pos: meta.pos, snap_pos: meta.snap_pos, ids: meta.ids, bytes, used: self.clock });
        // stay within the limit: drop the least recently used, never the one just written
        while self.total_bytes() > self.max_bytes && self.entries.len() > 1 {
            let oldest = (0..self.entries.len() - 1).min_by_key(|&k| self.entries[k].used).unwrap();
            self.remove(oldest);
        }
        Ok(bytes)
    }

    /// Load saved state `i` into the model. On a failure the file is deleted (it would fail again) and the model is left empty.
    pub fn restore(&mut self, i: usize, max_ctx: usize, m: &mut Model) -> io::Result<Meta> {
        match statefile::load(&self.entries[i].path, self.fp, max_ctx, m) {
            Ok(meta) => {
                self.clock += 1;
                self.entries[i].used = self.clock;
                Ok(meta)
            }
            Err(e) => {
                self.remove(i);
                Err(e)
            }
        }
    }

    // ---- the log of answers

    /// All logged answers, oldest first (the last `MAX_ANSWERS`). A damaged tail (a write cut short) is ignored. A log that has
    /// grown far past what is kept is rewritten.
    pub fn load_answers(&self) -> Vec<(String, Vec<u32>)> {
        let mut data = Vec::new();
        if let Ok(mut f) = File::open(&self.answers_path) {
            let _ = f.read_to_end(&mut data);
        }
        let mut out: Vec<(String, Vec<u32>)> = Vec::new();
        let mut c = &data[..];
        let rd32 = |c: &mut &[u8]| -> Option<u32> {
            let (h, t) = c.split_at_checked(4)?;
            *c = t;
            Some(u32::from_le_bytes(h.try_into().ok()?))
        };
        while !c.is_empty() {
            let Some(tl) = rd32(&mut c) else { break };
            let Some((text, rest)) = c.split_at_checked(tl as usize) else { break };
            c = rest;
            let Ok(text) = String::from_utf8(text.to_vec()) else { break };
            let Some(nt) = rd32(&mut c) else { break };
            if (nt as usize) * 4 > c.len() {
                break;
            }
            let mut toks = Vec::with_capacity(nt as usize);
            for _ in 0..nt {
                toks.push(rd32(&mut c).unwrap());
            }
            out.push((text, toks));
        }
        if out.len() > MAX_ANSWERS * 2 {
            out.drain(..out.len() - MAX_ANSWERS);
            let _ = self.rewrite_answers(&out);
        }
        out
    }

    fn encode_answer(text: &str, toks: &[u32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(8 + text.len() + toks.len() * 4);
        b.extend_from_slice(&(text.len() as u32).to_le_bytes());
        b.extend_from_slice(text.as_bytes());
        b.extend_from_slice(&(toks.len() as u32).to_le_bytes());
        for t in toks {
            b.extend_from_slice(&t.to_le_bytes());
        }
        b
    }

    fn rewrite_answers(&self, list: &[(String, Vec<u32>)]) -> io::Result<()> {
        let tmp = self.answers_path.with_extension("tmp");
        let mut f = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        for (t, k) in list {
            f.write_all(&Self::encode_answer(t, k))?;
        }
        f.sync_all()?;
        fs::rename(&tmp, &self.answers_path)
    }

    /// Append one answer (best effort: a failure only means the history may be re-tokenized after a restart).
    pub fn append_answer(&self, text: &str, toks: &[u32]) {
        if !self.writable {
            return;
        }
        if let Ok(mut f) = OpenOptions::new().append(true).create(true).mode(0o600).open(&self.answers_path) {
            let _ = f.write_all(&Self::encode_answer(text, toks));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved(ids: Vec<u32>, snap: Option<usize>, used: u64) -> Saved {
        Saved { path: PathBuf::from("x"), pos: ids.len(), snap_pos: snap, ids, bytes: 1, used }
    }

    #[test]
    fn attention_models_keep_any_common_prefix() {
        assert_eq!(reuse_len(false, 100, None, 40, 200), 40);
        assert_eq!(reuse_len(false, 100, None, 100, 100), 99, "one token must stay to be read");
        assert_eq!(reuse_len(false, 100, None, 0, 200), 0);
        assert_eq!(reuse_len(false, 30, None, 30, 200), 30);
    }

    #[test]
    fn deltanet_models_keep_the_whole_state_or_the_snapshot() {
        // the whole saved conversation is a prefix of the new prompt: keep all of it
        assert_eq!(reuse_len(true, 100, Some(60), 100, 150), 100);
        // diverged after the snapshot: back to the snapshot
        assert_eq!(reuse_len(true, 100, Some(60), 70, 150), 60);
        // diverged before the snapshot: nothing can be kept
        assert_eq!(reuse_len(true, 100, Some(60), 50, 150), 0);
        // the same message again (prompt = the saved prompt): the state past it is not usable, the snapshot is
        assert_eq!(reuse_len(true, 100, Some(59), 60, 60), 59);
        // no snapshot and a diverging prompt: start over
        assert_eq!(reuse_len(true, 100, None, 99, 150), 0);
        // a state as long as the prompt leaves no token to read: use the snapshot instead
        assert_eq!(reuse_len(true, 100, Some(99), 100, 100), 99);
    }

    #[test]
    fn picks_the_saved_state_that_saves_most_reading() {
        let a: Vec<u32> = (0..100).collect();
        let mut b: Vec<u32> = (0..10).collect();
        b.extend(1000..1090);
        let entries = vec![saved(a.clone(), None, 1), saved(b.clone(), None, 2)];
        let mut prompt = a.clone();
        prompt.extend(5000..5020);
        assert_eq!(best_restore(&entries, &prompt, true), Some((0, 100)));
        // attention-only model: the second state shares only 10 tokens, the first 100
        assert_eq!(best_restore(&entries, &prompt, false), Some((0, 100)));
        // nothing in common: nothing to restore
        assert_eq!(best_restore(&entries, &[7777, 7778, 7779], false), None);
        // equal gains: the more recently used one wins
        let twin = vec![saved(a.clone(), None, 1), saved(a.clone(), None, 9)];
        assert_eq!(best_restore(&twin, &prompt, true), Some((1, 100)));
    }

    #[test]
    fn answers_log_survives_a_cut_tail_and_rewrites_when_huge() {
        let dir = std::env::temp_dir().join(format!("moe-state-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let st = StateStore::open(&dir, 1, 1 << 30, 1000).unwrap();
        st.append_answer("Hello, 世界", &[1, 2, 3]);
        st.append_answer("second", &[4]);
        let mut raw = fs::read(&st.answers_path).unwrap();
        raw.extend_from_slice(&[9, 0, 0, 0, b'x']); // an incomplete record, as after a crash
        fs::write(&st.answers_path, &raw).unwrap();
        let got = st.load_answers();
        assert_eq!(got, vec![("Hello, 世界".to_string(), vec![1, 2, 3]), ("second".to_string(), vec![4])]);
        let m = fs::metadata(&dir).unwrap();
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(m.permissions().mode() & 0o777, 0o700, "the state folder is private");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_huge_answers_log_is_cut_back_to_the_newest() {
        let dir = std::env::temp_dir().join(format!("moe-state-test-huge-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let st = StateStore::open(&dir, 3, 1 << 30, 1000).unwrap();
        let n = MAX_ANSWERS * 2 + 10;
        for i in 0..n {
            st.append_answer(&format!("a{i}"), &[i as u32]);
        }
        let big = fs::metadata(&st.answers_path).unwrap().len();
        let got = st.load_answers();
        assert_eq!(got.len(), MAX_ANSWERS, "only the newest are kept");
        assert_eq!(got.last().unwrap().0, format!("a{}", n - 1));
        assert_eq!(got[0].0, format!("a{}", n - MAX_ANSWERS));
        assert!(fs::metadata(&st.answers_path).unwrap().len() < big, "the file on disk was rewritten smaller");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn answers_of_another_model_are_not_used() {
        let dir = std::env::temp_dir().join(format!("moe-state-test-fp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let a = StateStore::open(&dir, 1, 1 << 30, 1000).unwrap();
        a.append_answer("hello", &[11, 12]);
        // the same folder with another pack/tokenizer must not re-render history with the first one's token ids
        let b = StateStore::open(&dir, 2, 1 << 30, 1000).unwrap();
        assert!(b.load_answers().is_empty(), "another fingerprint sees no answers");
        b.append_answer("hello", &[99]);
        assert_eq!(a.load_answers(), vec![("hello".to_string(), vec![11, 12])]);
        assert_eq!(b.load_answers(), vec![("hello".to_string(), vec![99])]);
        // reopening finds each one's own log again
        assert_eq!(StateStore::open(&dir, 1, 1 << 30, 1000).unwrap().load_answers().len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
