//! The index: pieces of text with their vectors and where they come from,
//! searched by meaning and by words together, and kept in a file,
//! encrypted when a key is given.

use std::collections::{BTreeMap, HashMap, HashSet};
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

/// The cosine with the query a place found by meaning alone has at least;
/// the nearest of those are given, as many as the search asks for. The
/// model's cosines are close together, the more so across languages and
/// for a few words: what answers a Chinese question about an English
/// sentence was measured from 0.75 to 0.83, and as the second to fourth
/// nearest for a query of two words, unrelated text from 0.70 to 0.79. So
/// the nearest are given, for the agent to judge, and only text far from
/// the query is left out.
pub(crate) const MEANING_FLOOR: f32 = 0.70;

/// A record found by words is given when it has a rare word of the query,
/// or covers at least this share of the query by its words' idf.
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

/// How records match a query's words.
#[derive(Default)]
struct Words {
    /// BM25 of each record with any of them, to rank by.
    scores: HashMap<u32, f32>,
    /// The records with a rare one: a name, a number, an identifier.
    rare: HashSet<u32>,
    /// The idf of those each record has, and of all of them, words no
    /// record has included: how much of the query a record covers.
    covered: HashMap<u32, f32>,
    total: f32,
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
                "lanting-semantic: {} is of another format, indexing again",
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
                    "lanting-semantic: {} is encrypted otherwise, indexing again",
                    path.display()
                );
                return Ok(Self::default());
            }
        };
        let saved: Saved = postcard::from_bytes(&body).context("reading the index")?;
        let mut index = Self::default();
        if saved.model != MODEL {
            eprintln!("lanting-semantic: the index is of another model, indexing again");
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
            // (`.lanting/semantic`), is not written through.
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

    /// The places nearest `query` (its vector `vector`) by meaning and by
    /// words together, best first, at most `limit`, each once (a turn, or a
    /// file's lines, cut into pieces is given by its best). A place is given
    /// when it shares enough of the query's words, or is among the `limit`
    /// nearest by meaning above [`MEANING_FLOOR`]: chosen by meaning, so that
    /// text sharing a common word with the query does not take their place.
    /// The question just asked, in the index as the owner's latest turn,
    /// takes no part. Something is given even when nothing answers.
    pub fn search(&self, query: &str, vector: &[f32], limit: usize) -> Vec<Hit<'_>> {
        let asked = self.asked();
        let mut by_meaning: Vec<(u32, f32)> = self
            .records
            .iter()
            .enumerate()
            .filter(|(id, _)| !asked.contains(&(*id as u32)))
            .filter_map(|(id, r)| {
                r.as_ref()
                    .map(|r| (id as u32, embed::similarity(vector, &r.vector)))
            })
            .collect();
        by_meaning.sort_by(|a, b| b.1.total_cmp(&a.1));
        by_meaning.truncate(CANDIDATES);

        // A record shares enough words when it has one of the query's rare
        // words (a name, a number, an identifier), or covers a share of the
        // query by its words' idf, those no record has included: not a
        // share of the best record, which with no record sharing the
        // question's telling words (a question in another language) shares
        // only a common one.
        let words = self.words(query, &asked);
        let mut keyword = words.scores;
        keyword.retain(|id, _| !asked.contains(id));
        let by_words_enough = |id: &u32| {
            keyword.contains_key(id)
                && (words.rare.contains(id)
                    || words
                        .covered
                        .get(id)
                        .is_some_and(|c| *c >= words.total * WORDS_SHARE))
        };
        // Only text sharing enough words ranks by them: one sharing a common
        // word ("the", 什么) is not raised above what answers by meaning.
        let mut by_words: Vec<(u32, f32)> = keyword
            .iter()
            .filter(|(id, _)| by_words_enough(id))
            .map(|(id, s)| (*id, *s))
            .collect();
        by_words.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        by_words.truncate(CANDIDATES);

        // The places given by meaning: the nearest, by their cosine alone,
        // but for those given by their words.
        let worded: HashSet<String> = by_words
            .iter()
            .filter_map(|(id, _)| self.records[*id as usize].as_ref().map(place_of))
            .collect();
        let mut near_places = HashSet::new();
        let mut near = HashSet::new();
        for (id, cosine) in &by_meaning {
            if *cosine < MEANING_FLOOR {
                break;
            }
            let Some(record) = &self.records[*id as usize] else {
                continue;
            };
            let place = place_of(record);
            if worded.contains(&place) {
                continue;
            }
            if near_places.len() >= limit && !near_places.contains(&place) {
                break;
            }
            near_places.insert(place);
            near.insert(*id);
        }
        // Where the nearest are, not what they say: the agent's log is no
        // place for the owner's chats.
        if crate::debug() {
            for (id, cosine) in by_meaning.iter().take(8) {
                if let Some(r) = &self.records[*id as usize] {
                    let given = if near.contains(id) {
                        "by meaning"
                    } else if by_words_enough(id) {
                        "by words"
                    } else {
                        "not given"
                    };
                    eprintln!("lanting-semantic: {cosine:.4} {given} {:?}", r.place);
                }
            }
        }

        let mut fused: HashMap<u32, f32> = HashMap::new();
        for ranking in [&by_meaning, &by_words] {
            for (rank, (id, _)) in ranking.iter().enumerate() {
                *fused.entry(*id).or_default() += 1.0 / (FUSION_K + rank as f32 + 1.0);
            }
        }
        let mut fused: Vec<(u32, f32)> = fused.into_iter().collect();
        fused.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut given = HashSet::new();
        fused
            .into_iter()
            .filter(|(id, _)| by_words_enough(id) || near.contains(id))
            .filter_map(|(id, _)| {
                let record = self.records[id as usize].as_ref()?;
                given.insert(place_of(record)).then_some(Hit { record })
            })
            .take(limit)
            .collect()
    }

    /// The pieces of the question just asked: the owner's latest turn of
    /// all, written in the last ten minutes. A search of the chats is made
    /// answering it, and it is in the index as what is newest is indexed
    /// first; it says nothing of its answer, which is elsewhere. Asked to
    /// answer again, the agent answers that same turn, which is still the
    /// latest of the owner's though the earlier answer came after it. (A
    /// question not yet indexed leaves out the owner's turn before it, if
    /// recent; one asked again after ten minutes is given.)
    fn asked(&self) -> HashSet<u32> {
        const WITHIN: u64 = 10 * 60 * 1000;
        let latest = self
            .records
            .iter()
            .flatten()
            .filter_map(|r| match &r.place {
                Place::Turn { turn, role, .. } if role == "user" => {
                    written_at(turn).map(|at| (at, turn.as_str()))
                }
                Place::Turn { .. } | Place::Lines { .. } => None,
            })
            .max();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        // Within ten minutes, and not after a minute from now.
        let Some(latest) = latest
            .filter(|(at, _)| *at <= now + 60 * 1000 && now.saturating_sub(*at) <= WITHIN)
            .map(|(_, turn)| turn.to_string())
        else {
            return HashSet::new();
        };
        self.records
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                matches!(r, Some(Record { place: Place::Turn { turn, .. }, .. }) if *turn == latest)
            })
            .map(|(id, _)| id as u32)
            .collect()
    }

    /// How records match the words of `query`.
    /// The question being answered, `asked`, counts in none of it: it has
    /// every word of the query, and would make none rare.
    fn words(&self, query: &str, asked: &HashSet<u32>) -> Words {
        let mut found = Words::default();
        let counted = self.live.saturating_sub(asked.len());
        if counted == 0 {
            return found;
        }
        let mut words = text::words(query);
        words.sort();
        words.dedup();
        let n = counted as f32;
        let average = self.total_length as f32 / self.live as f32;
        // In two records at most, or one in two hundred.
        let rare = (counted / 200).max(2);
        for word in words {
            let live: Vec<&(u32, u16)> = self
                .postings
                .get(&word)
                .into_iter()
                .flatten()
                .filter(|(id, _)| self.records[*id as usize].is_some() && !asked.contains(id))
                .collect();
            // Only a word of letters and digits is told by being rare: a
            // pair of Chinese or Japanese characters across two words of a
            // sentence (个展 of 那个展会) is rare by chance.
            let telling = !word.chars().any(text::spaceless);
            let df = live.len() as f32;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            // A word no record has counts in what is covered of the query
            // too: a record sharing only "the" with a question whose telling
            // words nothing has covers little of it.
            found.total += idf;
            for (id, count) in &live {
                let tf = f32::from(*count);
                let length = self.lengths[*id as usize] as f32;
                let score = idf * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * length / average));
                *found.scores.entry(*id).or_default() += score;
                *found.covered.entry(*id).or_default() += idf;
                if telling && live.len() <= rare {
                    found.rare.insert(*id);
                }
            }
        }
        found
    }
}

/// When turn `id` was written, in milliseconds since the epoch: Lanting's turn
/// ids are UUIDv7s, which begin with it. None for an id of another kind.
fn written_at(id: &str) -> Option<u64> {
    let hex: String = id.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 || hex.as_bytes()[12] != b'7' {
        return None;
    }
    u64::from_str_radix(&hex[..12], 16).ok()
}

/// What a result is given once by: a turn, or a file's first line.
fn place_of(record: &Record) -> String {
    match &record.place {
        Place::Turn { turn, .. } => format!("turn {turn}"),
        Place::Lines { path, from, .. } => format!("{path}:{from}"),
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

    /// A vector at cosine `share` with `axis(0)`.
    fn at(share: f32) -> Vec<f32> {
        let mut v = vec![0.0; embed::DIMENSIONS];
        v[0] = share;
        v[1] = (1.0 - share * share).sqrt();
        v
    }

    #[test]
    fn only_the_nearest_by_meaning_alone_are_given() {
        let mut index = Index::default();
        for (source, share) in [
            ("a", 0.95),
            ("b", 0.94),
            ("c", 0.935),
            ("d", 0.93),
            ("e", 0.925),
            ("f", 0.92),
            ("g", 0.85),
        ] {
            index.add(record(source, "words", &at(share)));
        }
        let hits = index.search("nothing shared", &axis(0), 5);
        let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        // The nearest five, as five are asked for.
        assert_eq!(sources, ["a", "b", "c", "d", "e"]);
    }

    /// One record far nearer than the rest (as the question itself would
    /// be) does not hide those further off.
    #[test]
    fn the_nearest_by_far_does_not_hide_the_rest() {
        let mut index = Index::default();
        for (source, share) in [
            ("asked", 0.97),
            ("answer", 0.82),
            ("also", 0.80),
            ("far", 0.60),
        ] {
            index.add(record(source, "words", &at(share)));
        }
        let hits = index.search("nothing shared", &axis(0), 10);
        let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        assert_eq!(sources, ["asked", "answer", "also"]);
    }

    /// Text sharing only a common word with the question is not raised
    /// above what answers it by meaning alone: with a record sharing a
    /// telling word, and with none, as when the question is in another
    /// language.
    #[test]
    fn a_common_word_does_not_take_the_answers_place() {
        for telling in [true, false] {
            let mut index = Index::default();
            // As in chats, the question's little words are common.
            for n in 0..4 {
                index.add(record(
                    &format!("chat{n}"),
                    "what is it about then",
                    &at(0.3),
                ));
            }
            if telling {
                index.add(record("lessons", "cello lessons booked", &at(0.5)));
            }
            for n in 0..6 {
                index.add(record(
                    &format!("noise{n}"),
                    &format!("the weather on the day {n}"),
                    &at(0.72),
                ));
            }
            index.add(record("answer", "my niece plays it at school", &at(0.85)));
            let hits = index.search("what is the cello", &axis(0), 3);
            let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
            assert!(sources.contains(&"answer"), "{telling}: {sources:?}");
            assert_eq!(
                sources[0],
                if telling { "lessons" } else { "answer" },
                "{sources:?}"
            );
        }
    }

    /// A name is found by its word, mentioned once in a long record, asked
    /// for alone or in a whole question whose other words no record has.
    #[test]
    fn a_name_is_found_by_its_word() {
        let mut index = Index::default();
        for n in 0..20 {
            index.add(record(
                &format!("chat{n}"),
                "we talked about the weather and the trains today",
                &at(0.3),
            ));
        }
        let long = format!(
            "{} we will be in Rotterdam for the fair {}",
            "filler words here ".repeat(20),
            "more filler ".repeat(20)
        );
        index.add(record("trip", &long, &at(0.3)));
        for query in ["rotterdam", "我上次说的 Rotterdam 那个展会是几号"] {
            let hits = index.search(query, &axis(0), 3);
            let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
            assert_eq!(sources, ["trip"], "{query}");
        }
    }

    /// A pair of Chinese characters across two words of the question, rare
    /// by chance, does not make text that has it take the answer's place.
    #[test]
    fn a_chinese_pair_rare_by_chance_is_not_a_name() {
        let mut index = Index::default();
        index.add(record("show", "这个展览很好看", &at(0.8)));
        index.add(record("also", "那个展览人很多", &at(0.8)));
        index.add(record(
            "answer",
            "the fair is in Rotterdam on the ninth",
            &at(0.85),
        ));
        let hits = index.search("我上次说的那个展会是几号", &axis(0), 2);
        let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        assert!(sources.contains(&"answer"), "{sources:?}");
    }

    /// The question being answered has the name too: it does not make the
    /// name common.
    #[test]
    fn the_question_does_not_make_a_name_common() {
        let mut index = Index::default();
        for n in 0..20 {
            index.add(record(
                &format!("chat{n}"),
                "we talked about the weather",
                &at(0.3),
            ));
        }
        let mut old = turn("c0", &turn_id(60 * 60 * 1000, 1), "user", 0.3);
        old.text = "we will be in Rotterdam".into();
        index.add(old.clone());
        old.place = Place::Turn {
            chat: "c0".into(),
            turn: turn_id(60 * 60 * 1000 - 5, 2),
            time: "2026-12-06T04:00:00Z".into(),
            role: "assistant".into(),
        };
        old.text = "Rotterdam has a big port".into();
        index.add(old);
        let mut asked = turn("c1", &turn_id(10 * 1000, 3), "user", 0.3);
        asked.text = "when was I in Rotterdam".into();
        index.add(asked);
        let hits = index.search("when was I in Rotterdam", &axis(0), 5);
        assert_eq!(hits.len(), 2, "both earlier turns, by the name");
    }

    #[test]
    fn what_is_near_enough_is_given_and_what_is_far_is_not() {
        let mut index = Index::default();
        index.add(record("near", "words", &at(0.75)));
        index.add(record("far", "words", &at(0.68)));
        let hits = index.search("nothing shared", &axis(0), 5);
        let sources: Vec<&str> = hits.iter().map(|h| h.record.source.as_str()).collect();
        assert_eq!(sources, ["near"]);
    }

    /// A turn id as Lanting makes them, a UUIDv7 of `ago` milliseconds ago.
    fn turn_id(ago: u64, n: u16) -> String {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_millis() as u64;
        let hex = format!("{:012x}", now - ago);
        format!("{}-{}-7{n:03x}-8000-000000000000", &hex[..8], &hex[8..])
    }

    fn turn(chat: &str, turn: &str, role: &str, share: f32) -> Record {
        Record {
            source: chat.into(),
            place: Place::Turn {
                chat: chat.into(),
                turn: turn.into(),
                time: "2026-12-06T04:00:00Z".into(),
                role: role.into(),
            },
            text: "what instrument does my niece learn".into(),
            vector: embed::quantize(&at(share)),
        }
    }

    fn turns_found(index: &Index) -> Vec<String> {
        index
            .search("what instrument does my niece learn", &axis(0), 5)
            .iter()
            .map(|h| place_of(h.record))
            .collect()
    }

    /// The owner's latest turn, the question being answered, is not given:
    /// also when an answer to it came after (asked to answer again); the
    /// same question asked before, in another chat, is.
    #[test]
    fn the_question_being_answered_is_left_out() {
        let (before, answer, asked, again) = (
            turn_id(60 * 60 * 1000, 1),
            turn_id(60 * 60 * 1000 - 5, 2),
            turn_id(30 * 1000, 3),
            turn_id(20 * 1000, 4),
        );
        let mut index = Index::default();
        index.add(turn("c0", &before, "user", 0.96));
        index.add(turn("c0", &answer, "assistant", 0.82));
        index.add(turn("c1", &asked, "user", 0.97));
        let found = turns_found(&index);
        assert!(!found.contains(&format!("turn {asked}")), "{found:?}");
        assert!(found.contains(&format!("turn {before}")), "{found:?}");
        assert!(found.contains(&format!("turn {answer}")), "{found:?}");

        // The answer given before it is answered again: the question is
        // still the latest of the owner's.
        index.add(turn("c1", &again, "assistant", 0.90));
        let found = turns_found(&index);
        assert!(!found.contains(&format!("turn {asked}")), "{found:?}");
    }

    /// The owner's latest turn written long ago is no question being
    /// answered now (a search of the background's, a backlog): it is given.
    #[test]
    fn an_old_latest_turn_is_not_left_out() {
        let old = turn_id(60 * 60 * 1000, 1);
        let mut index = Index::default();
        index.add(turn("c0", &old, "user", 0.96));
        assert_eq!(turns_found(&index), [format!("turn {old}")]);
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
