//! Keeps the index up to date with its feed, and answers searches: the
//! model is loaded when there is something to embed, and let go once it is
//! idle.

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::embed::{self, Model, Role};
use crate::feed::{Change, Chats, Files};
use crate::index::{Index, Place, Record};
use crate::text;

/// How long the model stays loaded with nothing to embed.
const IDLE: Duration = Duration::from_secs(10 * 60);

/// How often the index is written, at most, while it changes.
const SAVE_EVERY: Duration = Duration::from_secs(30);

/// Pieces embedded before a search answers, at most: what was said or
/// written just now is found; the rest of a backlog is indexed afterwards.
const BEFORE_SEARCH: usize = 256;

/// Characters of a piece shown with a result.
const EXCERPT: usize = 300;

pub enum Feed {
    Files(Files),
    Chats(Chats),
}

pub struct Engine {
    feed: Feed,
    index: Index,
    path: PathBuf,
    key: Option<[u8; 32]>,
    model_dir: PathBuf,
    model: Option<Model>,
    used: Instant,
    pending: VecDeque<Change>,
    unsaved: bool,
    saved: Instant,
}

impl Engine {
    pub fn new(mut feed: Feed, path: PathBuf, model_dir: PathBuf) -> Result<Self> {
        let key = match &mut feed {
            Feed::Chats(chats) => Some(chats.key()?),
            Feed::Files(_) => None,
        };
        let index = Index::open(&path, key.as_ref())?;
        eprintln!(
            "havn-semantic: {} pieces of {} sources indexed in {}",
            index.len(),
            index.sources.len(),
            path.display()
        );
        Ok(Self {
            feed,
            index,
            path,
            key,
            model_dir,
            model: None,
            used: Instant::now(),
            pending: VecDeque::new(),
            unsaved: false,
            saved: Instant::now(),
        })
    }

    /// Pieces waiting to be embedded.
    pub fn backlog(&self) -> usize {
        self.pending
            .iter()
            .map(|c| match c {
                Change::Add { pieces, .. } => pieces.len(),
                _ => 0,
            })
            .sum()
    }

    /// Ask the feed what changed, unless changes are still waiting.
    pub fn look(&mut self) -> Result<()> {
        if !self.pending.is_empty() {
            return Ok(());
        }
        let changes = match &mut self.feed {
            Feed::Chats(chats) => chats.changes(&self.index.sources)?,
            Feed::Files(files) => files.changes(&self.index.sources),
        };
        self.pending.extend(changes);
        Ok(())
    }

    /// Apply the changes waiting, until about `budget` pieces are embedded.
    pub fn work(&mut self, budget: usize) -> Result<()> {
        let mut embedded = 0;
        while embedded < budget {
            let Some(change) = self.pending.pop_front() else {
                break;
            };
            match change {
                Change::Remove(source) => self.index.remove(&source),
                Change::Retitle { source, title } => {
                    if let Some(known) = self.index.sources.get_mut(&source) {
                        known.title = title;
                    }
                }
                Change::Add {
                    source,
                    known,
                    pieces,
                } => {
                    let texts: Vec<&str> = pieces.iter().map(|(_, t)| t.as_str()).collect();
                    let vectors = if texts.is_empty() {
                        Vec::new()
                    } else {
                        self.model()?.embed(&texts, Role::Passage)?
                    };
                    embedded += texts.len();
                    for ((place, text), vector) in pieces.into_iter().zip(vectors) {
                        self.index.add(Record {
                            source: source.clone(),
                            place,
                            text,
                            vector: embed::quantize(&vector),
                        });
                    }
                    self.index.sources.insert(source, known);
                }
            }
            self.unsaved = true;
        }
        if self.unsaved && (self.pending.is_empty() || self.saved.elapsed() >= SAVE_EVERY) {
            self.save();
        }
        Ok(())
    }

    /// Write the index if it changed.
    pub fn save(&mut self) {
        if !self.unsaved {
            return;
        }
        match self.index.save(&self.path, self.key.as_ref()) {
            Ok(()) => self.unsaved = false,
            Err(e) => eprintln!("havn-semantic: saving the index: {e:#}"),
        }
        self.saved = Instant::now();
    }

    /// Let the model go once it has been idle a while.
    pub fn rest(&mut self) {
        if self.model.is_some() && self.used.elapsed() >= IDLE {
            self.model = None;
        }
    }

    fn model(&mut self) -> Result<&Model> {
        self.used = Instant::now();
        if self.model.is_none() {
            self.model = Some(Model::load(&self.model_dir)?);
            if crate::debug() {
                let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
                let rss = status
                    .lines()
                    .find(|l| l.starts_with("VmRSS"))
                    .unwrap_or_default();
                eprintln!("havn-semantic: model loaded, {rss}");
            }
        }
        Ok(self.model.as_ref().expect("loaded"))
    }

    /// The pieces nearest `query`, as lines for the agent.
    pub fn search(&mut self, query: &str, limit: usize) -> Result<String> {
        self.look()?;
        self.work(BEFORE_SEARCH)?;
        let vector = self
            .model()?
            .embed(&[query], Role::Query)?
            .pop()
            .unwrap_or_default();
        let mut out = String::new();
        let mut shown = HashSet::new();
        for hit in self.index.search(query, &vector, limit * 2) {
            if shown.len() >= limit {
                break;
            }
            let line = match &hit.record.place {
                Place::Turn {
                    chat,
                    turn,
                    time,
                    role,
                } => {
                    if !shown.insert(turn.clone()) {
                        continue;
                    }
                    let title = self
                        .index
                        .sources
                        .get(chat)
                        .map(|s| s.title.as_str())
                        .filter(|t| !t.is_empty())
                        .map_or_else(|| "an untitled chat".to_string(), |t| format!("chat {t:?}"));
                    format!(
                        "- [{}] {role} in {title} (turn {turn}): {}",
                        time.get(..16).unwrap_or(time).replace('T', " "),
                        text::excerpt(&hit.record.text, EXCERPT)
                    )
                }
                Place::Lines { path, from, to } => {
                    shown.insert(format!("{path}:{from}"));
                    format!(
                        "- {path}:{from}-{to}: {}",
                        text::excerpt(&hit.record.text, EXCERPT)
                    )
                }
            };
            out.push_str(&line);
            out.push('\n');
        }
        if out.is_empty() {
            out.push_str("(no matches)\n");
        }
        let left = self.backlog();
        if left > 0 {
            out.push_str(&format!(
                "(still indexing: {left} pieces left, which these results do not cover yet)\n"
            ));
        }
        Ok(out)
    }
}
