//! The index: pieces of text with their vectors and where they come from,
//! searched by meaning and by words together, and kept in a file,
//! encrypted when a key is given.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read as _, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use chacha20poly1305::aead::{Aead as _, KeyInit as _};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use serde::{Deserialize, Serialize};

use crate::embed;
use crate::text;

/// What an index file starts with, then a byte saying whether it is
/// encrypted, and the format's version.
const MAGIC: &[u8; 4] = b"HSEM";
const FORMAT: u8 = 1;

/// The model the vectors were made with: an index of another is made
/// again.
pub const MODEL: &str = "intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3";

/// How many of each ranking take part in the fused ranking.
const CANDIDATES: usize = 50;

/// Reciprocal rank fusion's constant.
const FUSION_K: f32 = 60.0;

/// When a record found by meaning alone is given: its cosine with the
/// query at least `MEANING_FLOOR`, `MEANING_ONLY` of them at most, the
/// nearest first. The model's cosines are close together, the more so
/// across languages and for a few words: what answers a Chinese question
/// about an English sentence was measured from 0.75 to 0.83, and as the
/// second to fourth nearest for a query of two words, unrelated text from
/// 0.70 to 0.79. Nor is the nearest a yardstick: the question itself, just
/// asked in a chat, is near 0.97, and anything measured from it would leave
/// the answers out. So the nearest few are given, for the agent to judge,
/// and only text far from the query is left out.
pub(crate) const MEANING_FLOOR: f32 = 0.70;
const MEANING_ONLY: usize = 5;

/// A record found by words is given when its keyword score is at least
/// this share of the best.
const WORDS_SHARE: f32 = 0.5;

/// BM25's constants.
const K1: f32 = 1.2;
const B: f32 = 0.75;

/// Where a piece of text is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Place {
    /// Lines `from` to `to` of a file of the workspace.
    Lines { path: String, from: u32, to: u32 },
    /// A turn of a chat, or a piece of a long one.
    Turn {
        chat: String,
        turn: String,
        time: String,
        role: String,
    },
}

/// A piece of text and its vector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    /// The source it is part of: a file's path, a chat's id.
    pub source: String,
    pub place: Place,
    pub text: String,
    pub vector: embed::Quantized,
}

/// What the index has of a source, to tell when it changed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    /// A file's size and modification time; a chat's last turn.
    pub stamp: String,
    /// A chat's turns indexed.
    pub count: u64,
    /// A chat's title.
    pub title: String,
}

#[derive(Serialize, Deserialize)]
struct Saved {
    model: String,
    sources: BTreeMap<String, Source>,
    records: Vec<Record>,
}

/// A record found.
pub struct Hit<'a> {
    pub record: &'a Record,
}

#[derive(Default)]
pub struct Index {
    pub sources: BTreeMap<String, Source>,
    records: Vec<Option<Record>>,
    /// The records of each source.
    of_source: HashMap<String, Vec<u32>>,
    /// Each word's records and how often it is in each.
    postings: HashMap<String, Vec<(u32, u16)>>,
    /// Each record's number of words.
    lengths: Vec<u32>,
    live: usize,
    total_length: u64,
}

impl Index {
    /// The index in `path`, decrypted with `key` when given; an empty one
    /// when there is none, or it is of another model or format. A file
    /// that does not decrypt is an error: it is not this server's, or was
    /// changed.
    pub fn open(path: &Path, key: Option<&[u8; 32]>) -> Result<Self> {
        // Not through a link, nor waiting on a pipe, put in its place.
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path);
        let mut file = match file {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        if !file.metadata()?.is_file() {
            bail!("{} is not a file", path.display());
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .with_context(|| format!("reading {}", path.display()))?;
        if bytes.len() < 6 || &bytes[..4] != MAGIC || bytes[5] != FORMAT {
            eprintln!(
                "havn-semantic: {} is of another format, indexing again",
                path.display()
            );
            return Ok(Self::default());
        }
        let body = match (bytes[4], key) {
            (0, None) => bytes[6..].to_vec(),
            (1, Some(key)) => {
                if bytes.len() < 6 + 24 {
                    bail!("{} is cut short", path.display());
                }
                let (nonce, sealed) = bytes[6..].split_at(24);
                XChaCha20Poly1305::new(key.into())
                    .decrypt(XNonce::from_slice(nonce), sealed)
                    .map_err(|_| {
                        anyhow::anyhow!(
                            "{} does not decrypt with this server's key",
                            path.display()
                        )
                    })?
            }
            _ => {
                eprintln!(
                    "havn-semantic: {} is encrypted otherwise, indexing again",
                    path.display()
                );
                return Ok(Self::default());
            }
        };
        let saved: Saved = postcard::from_bytes(&body).context("reading the index")?;
        let mut index = Self::default();
        if saved.model != MODEL {
            eprintln!("havn-semantic: the index is of another model, indexing again");
            return Ok(index);
        }
        index.sources = saved.sources;
        for record in saved.records {
            index.add(record);
        }
        Ok(index)
    }

    /// Write the index to `path`, encrypted with `key` when given: to a
    /// file beside it first, then renamed over it.
    pub fn save(&self, path: &Path, key: Option<&[u8; 32]>) -> Result<()> {
        let saved = Saved {
            model: MODEL.into(),
            sources: self.sources.clone(),
            records: self.records.iter().flatten().cloned().collect(),
        };
        let body = postcard::to_stdvec(&saved).context("writing the index")?;
        let mut bytes = MAGIC.to_vec();
        match key {
            None => {
                bytes.extend([0, FORMAT]);
                bytes.extend(body);
            }
            Some(key) => {
                let mut nonce = [0_u8; 24];
                getrandom::fill(&mut nonce).map_err(|e| anyhow::anyhow!("random nonce: {e}"))?;
                let sealed = XChaCha20Poly1305::new(key.into())
                    .encrypt(XNonce::from_slice(&nonce), body.as_slice())
                    .map_err(|_| anyhow::anyhow!("encrypting the index"))?;
                bytes.extend([1, FORMAT]);
                bytes.extend(nonce);
                bytes.extend(sealed);
            }
        }
        // Its own: a server of a runtime gone may still save while the
        // next one's starts.
        let part = PathBuf::from(format!("{}.{}.part", path.display(), std::process::id()));
        if let Some(dir) = path.parent() {
            // The agent's tools write the workspace: a link put in the place
            // of the index's directory, or of the one it is in
            // (`.havn/semantic`), is not written through.
            let linked =
                |d: &Path| std::fs::symlink_metadata(d).is_ok_and(|m| m.file_type().is_symlink());
            let above = dir.parent().unwrap_or(dir);
            if linked(above) || linked(dir) {
                bail!("{} is reached through a link", dir.display());
            }
            std::fs::create_dir_all(dir)?;
            if linked(above) || linked(dir) {
                bail!("{} is reached through a link", dir.display());
            }
        }
        let _ = std::fs::remove_file(&part);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&part)
            .with_context(|| format!("writing {}", part.display()))?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&part, path).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn add(&mut self, record: Record) {
        let id = u32::try_from(self.records.len()).unwrap_or(u32::MAX);
        let mut counts: HashMap<String, u16> = HashMap::new();
        let words = text::words(&record.text);
        for word in &words {
            *counts.entry(word.clone()).or_default() += 1;
        }
        for (word, count) in counts {
            self.postings.entry(word).or_default().push((id, count));
        }
        let length = u32::try_from(words.len()).unwrap_or(u32::MAX);
        self.lengths.push(length);
        self.total_length += u64::from(length);
        self.of_source
            .entry(record.source.clone())
            .or_default()
            .push(id);
        self.records.push(Some(record));
        self.live += 1;
    }

    /// Take out the records of `source`, and what the index knew of it.
    pub fn remove(&mut self, source: &str) {
        self.sources.remove(source);
        for id in self.of_source.remove(source).unwrap_or_default() {
            if let Some(slot) = self.records.get_mut(id as usize)
                && slot.take().is_some()
            {
                self.live -= 1;
                self.total_length -= u64::from(self.lengths[id as usize]);
            }
        }
        // Rebuilt without what was taken out once it is most of it.
        if self.records.len() > 1024 && self.live * 2 < self.records.len() {
            let records: Vec<Record> = std::mem::take(&mut self.records)
                .into_iter()
                .flatten()
                .collect();
            let sources = std::mem::take(&mut self.sources);
            *self = Self {
                sources,
                ..Self::default()
            };
            for record in records {
                self.add(record);
            }
        }
    }

    /// The records nearest `query` (its vector `vector`) by meaning and by
    /// words together, best first, at most `limit`; a record is given when
    /// it is near by meaning or shares the query's words, as the constants
    /// above say, and none when nothing is near.
    pub fn search(&self, query: &str, vector: &[f32], limit: usize) -> Vec<Hit<'_>> {
        let mut by_meaning: Vec<(u32, f32)> = self
            .records
            .iter()
            .enumerate()
            .filter_map(|(id, r)| {
                r.as_ref()
                    .map(|r| (id as u32, embed::similarity(vector, &r.vector)))
            })
            .collect();
        by_meaning.sort_by(|a, b| b.1.total_cmp(&a.1));
        by_meaning.truncate(CANDIDATES);
        // Where the nearest are, not what they say: the agent's log is no
        // place for the owner's chats.
        if crate::debug() {
            for (id, cosine) in by_meaning.iter().take(8) {
                if let Some(r) = &self.records[*id as usize] {
                    eprintln!("havn-semantic: {cosine:.4} {:?}", r.place);
                }
            }
        }
        let cosines: HashMap<u32, f32> = by_meaning.iter().copied().collect();

        let keyword = self.keyword_scores(query);
        let best_words = keyword.values().fold(0.0_f32, |m, s| m.max(*s));
        let mut by_words: Vec<(u32, f32)> = keyword.iter().map(|(id, s)| (*id, *s)).collect();
        by_words.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        by_words.truncate(CANDIDATES);

        let mut fused: HashMap<u32, f32> = HashMap::new();
        for ranking in [&by_meaning, &by_words] {
            for (rank, (id, _)) in ranking.iter().enumerate() {
                *fused.entry(*id).or_default() += 1.0 / (FUSION_K + rank as f32 + 1.0);
            }
        }
        let mut fused: Vec<(u32, f32)> = fused.into_iter().collect();
        fused.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut by_meaning_alone = 0;
        fused
            .into_iter()
            .filter_map(|(id, _)| {
                let record = self.records[id as usize].as_ref()?;
                let words = keyword.get(&id).copied().unwrap_or(0.0);
                if words > 0.0 && words >= best_words * WORDS_SHARE {
                    return Some(Hit { record });
                }
                let cosine = cosines
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| embed::similarity(vector, &record.vector));
                if cosine < MEANING_FLOOR || by_meaning_alone >= MEANING_ONLY {
                    return None;
                }
                by_meaning_alone += 1;
                Some(Hit { record })
            })
            .take(limit)
            .collect()
    }

    /// BM25 of each record with any word of `query`.
    fn keyword_scores(&self, query: &str) -> HashMap<u32, f32> {
        let mut scores = HashMap::new();
        if self.live == 0 {
            return scores;
        }
        let mut words = text::words(query);
        words.sort();
        words.dedup();
        let n = self.live as f32;
        let average = self.total_length as f32 / n;
        for word in words {
            let Some(postings) = self.postings.get(&word) else {
                continue;
            };
            let live: Vec<&(u32, u16)> = postings
                .iter()
                .filter(|(id, _)| self.records[*id as usize].is_some())
                .collect();
            let df = live.len() as f32;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for (id, count) in live {
                let tf = f32::from(*count);
                let length = self.lengths[*id as usize] as f32;
                let score = idf * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * length / average));
                *scores.entry(*id).or_default() += score;
            }
        }
        scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(source: &str, text: &str, vector: &[f32]) -> Record {
        Record {
            source: source.into(),
            place: Place::Lines {
                path: source.into(),
                from: 1,
                to: 1,
            },
            text: text.into(),
            vector: embed::quantize(vector),
        }
    }

    /// A unit vector along dimension `axis`.
    fn axis(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0; embed::DIMENSIONS];
        v[axis] = 1.0;
        v
    }

    #[test]
    fn meaning_and_words_both_find() {
        let mut index = Index::default();
        index.add(record("a", "the trip to Rotterdam in December", &axis(0)));
        index.add(record("b", "staging listens on port 6544", &axis(1)));
        index.add(record("c", "the weather was cold", &axis(2)));
        // Near "a" by meaning, and naming "b" by a word; "c" is neither.
        let hits = index.search("6544", &axis(0), 3);
        let mut sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        sources.sort_unstable();
        assert_eq!(sources, ["a", "b"]);
        // Found both ways, first.
        let hits = index.search("port 6544", &axis(1), 3);
        assert_eq!(hits[0].record.source, "b");
        // Nothing near, no word shared: nothing.
        assert!(index.search("zebracorn", &axis(5), 3).is_empty());
    }

    #[test]
    fn only_the_nearest_by_meaning_alone_are_given() {
        let mut index = Index::default();
        let near = |share: f32| {
            let mut v = vec![0.0; embed::DIMENSIONS];
            v[0] = share;
            v[1] = (1.0 - share * share).sqrt();
            v
        };
        for (source, share) in [
            ("a", 0.95),
            ("b", 0.94),
            ("c", 0.935),
            ("d", 0.93),
            ("e", 0.925),
            ("f", 0.92),
            ("g", 0.85),
        ] {
            index.add(record(source, "words", &near(share)));
        }
        let hits = index.search("nothing shared", &axis(0), 10);
        let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        // The nearest five.
        assert_eq!(sources, ["a", "b", "c", "d", "e"]);
    }

    /// The question itself, just asked in a chat and so in the index, is
    /// the nearest by far: the answers further off are given with it.
    #[test]
    fn the_question_itself_does_not_hide_its_answers() {
        let mut index = Index::default();
        let near = |share: f32| {
            let mut v = vec![0.0; embed::DIMENSIONS];
            v[0] = share;
            v[1] = (1.0 - share * share).sqrt();
            v
        };
        for (source, share) in [
            ("asked", 0.97),
            ("answer", 0.82),
            ("also", 0.80),
            ("far", 0.60),
        ] {
            index.add(record(source, "words", &near(share)));
        }
        let hits = index.search("nothing shared", &axis(0), 10);
        let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        assert_eq!(sources, ["asked", "answer", "also"]);
    }

    #[test]
    fn a_word_shared_weakly_is_not_enough() {
        let mut index = Index::default();
        index.add(record(
            "a",
            "kestrel kestrel kestrel moved to neon",
            &axis(1),
        ));
        for n in 0..20 {
            index.add(record(
                &format!("log{n}"),
                &format!("request {n} served by neon"),
                &axis(2),
            ));
        }
        let hits = index.search("kestrel neon", &axis(0), 10);
        let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        assert_eq!(
            sources,
            ["a"],
            "the common word alone scores under half the best"
        );
    }

    #[test]
    fn a_source_taken_out_is_not_found() {
        let mut index = Index::default();
        index.add(record("a", "kestrel runs postgres", &axis(0)));
        index.add(record("b", "kestrel moved to neon", &axis(1)));
        index.remove("a");
        assert_eq!(index.len(), 1);
        let hits = index.search("kestrel postgres", &axis(0), 5);
        assert!(hits.iter().all(|h| h.record.source == "b"));
    }

    #[test]
    fn an_index_is_saved_and_opened_encrypted_or_not() {
        let dir = tempfile::tempdir().expect("dir");
        let mut index = Index::default();
        index.sources.insert(
            "chat".into(),
            Source {
                stamp: "t2".into(),
                count: 2,
                title: "trip".into(),
            },
        );
        index.add(record(
            "chat",
            "我 12 月 9 号到 12 号要去鹿特丹出差",
            &axis(3),
        ));

        let plain = dir.path().join("plain.idx");
        index.save(&plain, None).expect("save");
        let opened = Index::open(&plain, None).expect("open");
        assert_eq!(opened.len(), 1);
        assert_eq!(opened.sources["chat"].title, "trip");

        let key = [7_u8; 32];
        let sealed = dir.path().join("sealed.idx");
        index.save(&sealed, Some(&key)).expect("save");
        let bytes = std::fs::read(&sealed).expect("read");
        assert!(
            !bytes
                .windows("鹿特丹".len())
                .any(|w| w == "鹿特丹".as_bytes()),
            "the text is not in the file"
        );
        let opened = Index::open(&sealed, Some(&key)).expect("open");
        assert_eq!(
            opened.search("鹿特丹", &axis(3), 1)[0].record.source,
            "chat"
        );
        assert!(
            Index::open(&sealed, Some(&[8_u8; 32])).is_err(),
            "another key"
        );
        assert_eq!(
            Index::open(&dir.path().join("none.idx"), Some(&key))
                .expect("open")
                .len(),
            0
        );
    }
}
