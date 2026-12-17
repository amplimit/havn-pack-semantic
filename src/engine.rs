//! Keeps the index up to date with its feed, and answers searches.
//!
//! Each look at the feed takes out what is gone and renames chats at once,
//! and queues what is new or changed: a file, or a chat's turns after those
//! indexed. Work takes one queued source at a time, reads it (a file whole,
//! a chat a page at a time), embeds its pieces a batch at a time until a
//! deadline, and adds them once all are embedded, so a search waits for a
//! batch, not a source. What changed since the first look goes first. The
//! model is loaded when there is something to embed and let go once idle.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::embed::{self, Embedder, Quantized, Role};
use crate::feed::{self, Change, Chats, Files, Look};
use crate::index::{Index, Place, Record, Source};
use crate::text;

/// How long the model stays loaded with nothing to embed.
const IDLE: Duration = Duration::from_secs(10 * 60);

/// How often the index is written, at most, while it is being built; it is
/// written too when there is nothing left to index, and on exit.
const SAVE_EVERY: Duration = Duration::from_secs(5 * 60);

/// How long a search indexes before it answers, at most, past the batch
/// under way: what was just said or written is found, the rest of a
/// backlog is indexed afterwards. Well within Lanting's 60 seconds a call.
const BEFORE_SEARCH: Duration = Duration::from_secs(10);

/// Times a source may fail to be read, or a batch of it to be embedded
/// (the model loaded), before it is passed over.
const TRIES: u32 = 3;

/// Characters of a piece shown with a result.
const EXCERPT: usize = 300;

pub enum Feed {
    Files(Files),
    Chats(Chats),
}

/// What loads the model.
pub type Loader = Box<dyn Fn() -> Result<Box<dyn Embedder>> + Send>;

/// A source queued to be indexed.
struct Job {
    /// A file's stamp as it was seen.
    stamp: String,
    /// A chat's title.
    title: String,
    /// Times it failed to be read.
    tries: u32,
}

/// A source's pieces being embedded.
struct Unit {
    source: String,
    /// What the index knows of the source once they are added.
    known: Source,
    pieces: Vec<(Place, String)>,
    vectors: Vec<Quantized>,
    /// A chat with more turns after these.
    more: bool,
    failures: u32,
}

pub struct Engine {
    feed: Feed,
    index: Index,
    path: PathBuf,
    key: Option<[u8; 32]>,
    load: Loader,
    model: Option<Box<dyn Embedder>>,
    used: Instant,
    /// The sources queued, in order; one no longer in `jobs` was dropped.
    pending: VecDeque<String>,
    jobs: HashMap<String, Job>,
    current: Option<Unit>,
    looked: bool,
    unsaved: bool,
    saved: Instant,
}

impl Engine {
    /// An engine of `feed`, its index in `path`: one that does not open
    /// (another key, a file cut short or replaced) is made again.
    pub fn new(mut feed: Feed, path: PathBuf, load: Loader) -> Result<Self> {
        let key = match &mut feed {
            Feed::Chats(chats) => Some(chats.key()?),
            Feed::Files(_) => None,
        };
        let index = Index::open(&path, key.as_ref()).unwrap_or_else(|e| {
            eprintln!("lanting-semantic: {e:#}; indexing again");
            Index::default()
        });
        eprintln!(
            "lanting-semantic: {} pieces of {} sources indexed in {}",
            index.len(),
            index.sources.len(),
            path.display()
        );
        Ok(Self {
            feed,
            index,
            path,
            key,
            load,
            model: None,
            used: Instant::now(),
            pending: VecDeque::new(),
            jobs: HashMap::new(),
            current: None,
            looked: false,
            unsaved: false,
            saved: Instant::now(),
        })
    }

    /// Whether some sources are left to index.
    pub fn busy(&self) -> bool {
        self.current.is_some() || !self.jobs.is_empty()
    }

    /// Sources left to index.
    pub fn left(&self) -> usize {
        self.jobs.len() + usize::from(self.current.is_some())
    }

    /// Whether the channel of the owner's chats can no longer be trusted.
    pub fn broken(&self) -> bool {
        matches!(&self.feed, Feed::Chats(chats) if chats.broken())
    }

    /// Ask the feed what changed: take out what is gone (queued or being
    /// indexed too) and rename chats at once, queue the rest.
    pub fn look(&mut self) -> Result<()> {
        let Look { changes, listed } = match &mut self.feed {
            Feed::Chats(chats) => chats.changes(&self.index.sources)?,
            Feed::Files(files) => files.changes(&self.index.sources),
        };
        self.jobs.retain(|source, _| listed.contains(source));
        if self
            .current
            .as_ref()
            .is_some_and(|u| !listed.contains(&u.source))
        {
            self.current = None;
        }
        let chats = matches!(self.feed, Feed::Chats(_));
        let mut queued = Vec::new();
        for change in changes {
            match change {
                Change::Remove(source) => {
                    self.index.remove(&source);
                    self.jobs.remove(&source);
                    if self.current.as_ref().is_some_and(|u| u.source == source) {
                        self.current = None;
                    }
                    self.unsaved = true;
                }
                Change::Retitle { source, title } => {
                    if let Some(known) = self.index.sources.get_mut(&source) {
                        known.title.clone_from(&title);
                    }
                    if let Some(job) = self.jobs.get_mut(&source) {
                        job.title.clone_from(&title);
                    }
                    if let Some(unit) = self.current.as_mut().filter(|u| u.source == source) {
                        unit.known.title.clone_from(&title);
                    }
                    self.unsaved = true;
                }
                Change::Index {
                    source,
                    stamp,
                    title,
                } => {
                    if let Some(job) = self.jobs.get_mut(&source) {
                        job.stamp = stamp;
                        job.title = title;
                        continue;
                    }
                    if let Some(unit) = self.current.as_mut().filter(|u| u.source == source) {
                        // A chat's next page follows; a file changed since
                        // it was read is read again.
                        if chats || unit.known.stamp == stamp {
                            unit.known.title = title;
                            continue;
                        }
                        self.current = None;
                    }
                    self.jobs.insert(
                        source.clone(),
                        Job {
                            stamp,
                            title,
                            tries: 0,
                        },
                    );
                    queued.push(source);
                }
            }
        }
        // What changed lately goes before what was there, in the feed's
        // order: small files and new chats first.
        if self.looked {
            for source in queued.into_iter().rev() {
                self.pending.push_front(source);
            }
        } else {
            self.pending.extend(queued);
        }
        self.looked = true;
        Ok(())
    }

    /// Index until `until`, or until nothing is left: at least one batch.
    pub fn work(&mut self, until: Instant) -> Result<()> {
        loop {
            let mut unit = match self.current.take() {
                Some(unit) => unit,
                None => {
                    let Some(source) = self.pending.pop_front() else {
                        break;
                    };
                    let Some(job) = self.jobs.remove(&source) else {
                        continue;
                    };
                    match self.unit(&source, &job) {
                        Ok(Some(unit)) => unit,
                        Ok(None) => continue,
                        Err(e) => {
                            if job.tries + 1 < TRIES {
                                self.jobs.insert(
                                    source.clone(),
                                    Job {
                                        tries: job.tries + 1,
                                        ..job
                                    },
                                );
                                self.pending.push_front(source);
                            } else {
                                eprintln!(
                                    "lanting-semantic: {source} could not be read {TRIES} times; left until the feed is next looked at"
                                );
                            }
                            return Err(e);
                        }
                    }
                }
            };
            if unit.vectors.len() < unit.pieces.len() {
                // A model that does not load fails no source: nothing is
                // passed over until it can embed.
                if let Err(e) = self.ready() {
                    self.current = Some(unit);
                    return Err(e);
                }
                let end = (unit.vectors.len() + embed::BATCH).min(unit.pieces.len());
                let texts: Vec<&str> = unit.pieces[unit.vectors.len()..end]
                    .iter()
                    .map(|(_, t)| t.as_str())
                    .collect();
                match self.embed(&texts, Role::Passage) {
                    Ok(vectors) => {
                        unit.vectors
                            .extend(vectors.iter().map(|v| embed::quantize(v)));
                        // Failures in a row are what pass a source over.
                        unit.failures = 0;
                    }
                    Err(e) => {
                        unit.failures += 1;
                        if unit.failures < TRIES {
                            self.current = Some(unit);
                        } else {
                            self.pass_over(unit);
                        }
                        return Err(e);
                    }
                }
            }
            if unit.vectors.len() < unit.pieces.len() {
                self.current = Some(unit);
            } else {
                self.add(unit);
            }
            if Instant::now() >= until {
                break;
            }
        }
        Ok(())
    }

    /// Read `source`: a file whole, a chat's next page.
    fn unit(&mut self, source: &str, job: &Job) -> Result<Option<Unit>> {
        match &mut self.feed {
            Feed::Files(files) => {
                let pieces = files
                    .read(source)
                    .map(|text| {
                        text::pieces(&text)
                            .into_iter()
                            .map(|(from, to, piece)| {
                                (
                                    Place::Lines {
                                        path: source.to_string(),
                                        from: u32::try_from(from).unwrap_or(u32::MAX),
                                        to: u32::try_from(to).unwrap_or(u32::MAX),
                                    },
                                    piece,
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                Ok(Some(Unit {
                    source: source.to_string(),
                    known: Source {
                        stamp: job.stamp.clone(),
                        ..Source::default()
                    },
                    pieces,
                    vectors: Vec::new(),
                    more: false,
                    failures: 0,
                }))
            }
            Feed::Chats(chats) => {
                let had = self.index.sources.get(source).cloned().unwrap_or_default();
                let turns = chats.page(source, &had.stamp)?;
                let Some(last) = turns.last() else {
                    return Ok(None);
                };
                let known = Source {
                    stamp: last.id.clone(),
                    count: had.count + turns.len() as u64,
                    title: job.title.clone(),
                };
                let more = turns.len() == feed::PAGE;
                let mut pieces = Vec::new();
                for turn in turns {
                    for (_, _, piece) in text::pieces(&turn.text) {
                        pieces.push((
                            Place::Turn {
                                chat: source.to_string(),
                                turn: turn.id.clone(),
                                time: turn.time.clone(),
                                role: turn.role.clone(),
                            },
                            piece,
                        ));
                    }
                }
                Ok(Some(Unit {
                    source: source.to_string(),
                    known,
                    pieces,
                    vectors: Vec::new(),
                    more,
                    failures: 0,
                }))
            }
        }
    }

    /// Add a unit's pieces, all embedded; a chat's next page is queued
    /// first.
    fn add(&mut self, unit: Unit) {
        if matches!(self.feed, Feed::Files(_)) {
            // What a file had before it changed.
            self.index.remove(&unit.source);
        }
        for ((place, text), vector) in unit.pieces.into_iter().zip(unit.vectors) {
            self.index.add(Record {
                source: unit.source.clone(),
                place,
                text,
                vector,
            });
        }
        if unit.more {
            self.jobs.insert(
                unit.source.clone(),
                Job {
                    stamp: String::new(),
                    title: unit.known.title.clone(),
                    tries: 0,
                },
            );
            self.pending.push_front(unit.source.clone());
        }
        self.index.sources.insert(unit.source, unit.known);
        self.unsaved = true;
    }

    /// A unit a batch of which keeps failing to embed, the model loaded:
    /// what was embedded of it is added, the rest left out, said in the
    /// log, so the rest of the index goes on.
    fn pass_over(&mut self, mut unit: Unit) {
        let what = match self.feed {
            Feed::Chats(_) => format!("turns of chat {} up to {}", unit.source, unit.known.stamp),
            Feed::Files(_) => format!("file {}", unit.source),
        };
        eprintln!(
            "lanting-semantic: {} of {} pieces of the {what} left out of the index after {TRIES} failures",
            unit.pieces.len() - unit.vectors.len(),
            unit.pieces.len()
        );
        unit.pieces.truncate(unit.vectors.len());
        self.add(unit);
    }

    /// Load the model unless it is loaded.
    fn ready(&mut self) -> Result<()> {
        self.used = Instant::now();
        if self.model.is_none() {
            self.model = Some((self.load)()?);
            if crate::debug() {
                let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
                let rss = status
                    .lines()
                    .find(|l| l.starts_with("VmRSS"))
                    .unwrap_or_default();
                eprintln!("lanting-semantic: model loaded, {rss}");
            }
        }
        Ok(())
    }

    fn embed(&mut self, texts: &[&str], role: Role) -> Result<Vec<Vec<f32>>> {
        self.ready()?;
        self.model.as_ref().expect("loaded").embed(texts, role)
    }

    /// Write the index if it changed: now with `now`, else when there is
    /// nothing left to index or a while has passed.
    pub fn save(&mut self, now: bool) {
        if !self.unsaved || !(now || !self.busy() || self.saved.elapsed() >= SAVE_EVERY) {
            return;
        }
        match self.index.save(&self.path, self.key.as_ref()) {
            Ok(()) => self.unsaved = false,
            Err(e) => eprintln!("lanting-semantic: saving the index: {e:#}"),
        }
        self.saved = Instant::now();
    }

    /// Let the model go once it has been idle a while.
    pub fn rest(&mut self) {
        if self.model.is_some() && self.used.elapsed() >= IDLE {
            self.model = None;
        }
    }

    /// The pieces nearest `query`, as lines for the agent.
    pub fn search(&mut self, query: &str, limit: usize) -> Result<String> {
        self.look()?;
        if let Err(e) = self.work(Instant::now() + BEFORE_SEARCH) {
            eprintln!("lanting-semantic: {e:#}");
        }
        let vector = self.embed(&[query], Role::Query)?.pop().unwrap_or_default();
        let mut out = String::new();
        let mut shown = HashSet::new();
        for hit in self.index.search(query, &vector, limit) {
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
        if self.busy() {
            let what = match self.feed {
                Feed::Chats(_) => "chats",
                Feed::Files(_) => "files",
            };
            out.push_str(&format!(
                "(still indexing: {} {what} left, which these results may not cover yet)\n",
                self.left()
            ));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use anyhow::bail;

    use super::*;
    use crate::feed::testing::{Runtime, runtime};

    /// Vectors of a text's words, each word a direction: texts sharing
    /// words are near. Its calls numbered `failing` fail, and each waits
    /// `slow`.
    struct Words {
        calls: Arc<AtomicU32>,
        failing: Range<u32>,
        slow: Duration,
    }

    impl Embedder for Words {
        fn embed(&self, texts: &[&str], _: Role) -> Result<Vec<Vec<f32>>> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(self.slow);
            if self.failing.contains(&call) {
                bail!("the model failed");
            }
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0_f32; embed::DIMENSIONS];
                    for word in text::words(t) {
                        let h = word.bytes().fold(7_usize, |h, b| {
                            h.wrapping_mul(31).wrapping_add(usize::from(b))
                        });
                        v[h % embed::DIMENSIONS] += 1.0;
                    }
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                    v.iter().map(|x| x / norm).collect()
                })
                .collect())
        }
    }

    /// A loader of [`Words`], whose loads numbered `unloadable` fail.
    fn loader(
        unloadable: Range<u32>,
        failing: Range<u32>,
        slow: Duration,
    ) -> (Loader, Arc<AtomicU32>) {
        let calls = Arc::new(AtomicU32::new(0));
        let counted = Arc::clone(&calls);
        let loads = AtomicU32::new(0);
        let load: Loader = Box::new(move || {
            if unloadable.contains(&loads.fetch_add(1, Ordering::SeqCst)) {
                bail!("no model");
            }
            Ok(Box::new(Words {
                calls: Arc::clone(&counted),
                failing: failing.clone(),
                slow,
            }) as Box<dyn Embedder>)
        });
        (load, calls)
    }

    fn well() -> (Loader, Arc<AtomicU32>) {
        loader(0..0, 0..0, Duration::ZERO)
    }

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    fn files(root: &std::path::Path, load: Loader) -> Engine {
        Engine::new(
            Feed::Files(Files::new(root.to_path_buf())),
            root.join(".lanting/semantic/workspace.idx"),
            load,
        )
        .expect("engine")
    }

    #[test]
    fn files_not_text_and_gone_do_not_stall_it() {
        let dir = tempfile::tempdir().expect("dir");
        let root = dir.path();
        std::fs::write(
            root.join("trip.md"),
            "Rotterdam port logistics fair in December",
        )
        .expect("write");
        std::fs::write(root.join("old.md"), "the staging port is 6544").expect("write");
        std::fs::write(root.join("photo.jpg"), vec![0_u8; 8000]).expect("write");
        let mut engine = files(root, well().0);
        engine.look().expect("look");
        engine.work(far()).expect("work");
        assert!(!engine.busy(), "the photo, last, is done too");
        assert!(
            engine
                .search("staging 6544", 5)
                .expect("search")
                .contains("old.md")
        );

        // Gone: not found by the next search, which looks first.
        std::fs::remove_file(root.join("old.md")).expect("remove");
        let found = engine.search("staging 6544", 5).expect("search");
        assert!(!found.contains("old.md"), "{found}");
        engine.save(true);
        assert!(root.join(".lanting/semantic/workspace.idx").exists());

        // Changed: its new text found, not its old.
        std::fs::write(root.join("trip.md"), "Hamburg in January").expect("write");
        let found = engine.search("Hamburg January", 5).expect("search");
        assert!(found.contains("trip.md"), "{found}");
        let found = engine.search("Rotterdam", 5).expect("search");
        assert!(!found.contains("Rotterdam"), "{found}");
    }

    #[test]
    fn what_changed_lately_goes_first_smallest_first() {
        let dir = tempfile::tempdir().expect("dir");
        let root = dir.path();
        std::fs::write(root.join("a.md"), "first").expect("write");
        let mut engine = files(root, well().0);
        engine.look().expect("look");
        engine.work(far()).expect("work");
        std::fs::write(root.join("big.md"), "word ".repeat(400)).expect("write");
        std::fs::write(root.join("small.md"), "two words").expect("write");
        engine.look().expect("look");
        assert_eq!(
            engine.pending.iter().collect::<Vec<_>>(),
            ["small.md", "big.md"]
        );
    }

    #[test]
    fn a_search_waits_for_a_batch_not_a_source() {
        let dir = tempfile::tempdir().expect("dir");
        let lines: String = (0..400)
            .map(|n| format!("line {n} of a long log\n"))
            .collect();
        std::fs::write(dir.path().join("log.txt"), lines).expect("write");
        let (load, calls) = loader(0..0, 0..0, Duration::from_millis(30));
        let mut engine = files(dir.path(), load);
        engine.look().expect("look");
        engine.work(Instant::now()).expect("work");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "one batch, then the deadline"
        );
        assert!(engine.busy());
        engine.work(far()).expect("work");
        assert!(!engine.busy());
        assert!(calls.load(Ordering::SeqCst) > 1);
    }

    #[test]
    fn a_model_that_does_not_load_passes_nothing_over() {
        let dir = tempfile::tempdir().expect("dir");
        std::fs::write(dir.path().join("a.md"), "kestrel moved to neon").expect("write");
        std::fs::write(dir.path().join("b.md"), "the staging port").expect("write");
        let (load, _) = loader(0..5, 0..0, Duration::ZERO);
        let mut engine = files(dir.path(), load);
        engine.look().expect("look");
        for _ in 0..5 {
            assert!(engine.work(far()).is_err(), "no model yet");
        }
        engine.work(far()).expect("then it loads");
        assert_eq!(engine.index.len(), 2, "both files, none passed over");
    }

    #[test]
    fn a_batch_that_keeps_failing_keeps_what_was_embedded() {
        let dir = tempfile::tempdir().expect("dir");
        let lines: String = (0..400)
            .map(|n| format!("line {n} of a long log\n"))
            .collect();
        std::fs::write(dir.path().join("log.txt"), lines).expect("write");
        std::fs::write(dir.path().join("zz.md"), "after the log ".repeat(1000)).expect("write");
        // The first batch embeds; the second fails for good.
        let (load, _) = loader(0..0, 1..u32::MAX, Duration::ZERO);
        let mut engine = files(dir.path(), load);
        engine.look().expect("look");
        for _ in 0..TRIES {
            assert!(engine.work(far()).is_err());
        }
        assert_eq!(engine.index.len(), embed::BATCH, "the first batch kept");
        assert!(engine.index.sources.contains_key("log.txt"), "passed over");
        assert!(engine.busy(), "the next file is still queued");
    }

    fn chats(n: usize) -> Arc<Mutex<Runtime>> {
        let turns = (0..n)
            .map(|i| (format!("t{i:04}"), format!("turn {i} about kestrel")))
            .collect();
        Arc::new(Mutex::new(Runtime {
            chats: vec![("c1".into(), "work".into(), turns)],
            ..Runtime::default()
        }))
    }

    #[test]
    fn a_chat_of_many_pages_is_indexed_whole_and_a_failure_loses_none() {
        let state = chats(feed::PAGE * 2 + 20);
        let dir = tempfile::tempdir().expect("dir");
        let (load, _) = loader(0..0, 0..2, Duration::ZERO);
        let mut engine = Engine::new(
            Feed::Chats(runtime(Arc::clone(&state))),
            dir.path().join("chats.idx"),
            load,
        )
        .expect("engine");
        engine.look().expect("look");
        assert!(engine.work(far()).is_err(), "the first batch fails");
        assert!(engine.work(far()).is_err(), "and the second");
        engine.work(far()).expect("then it goes on");
        assert!(!engine.busy());
        assert_eq!(engine.index.len(), feed::PAGE * 2 + 20, "no turn lost");
        assert_eq!(
            engine.index.sources["c1"].count,
            (feed::PAGE * 2 + 20) as u64
        );

        // Saved encrypted.
        engine.save(true);
        let bytes = std::fs::read(dir.path().join("chats.idx")).expect("read");
        assert!(!bytes.windows(7).any(|w| w == b"kestrel"));

        // Deleted: gone from the next search at once.
        state.lock().expect("state").chats.clear();
        let found = engine.search("kestrel", 5).expect("search");
        assert_eq!(found, "(no matches)\n");
    }

    #[test]
    fn a_chat_deleted_while_its_first_page_is_embedded_is_not_added() {
        let state = chats(feed::PAGE);
        let dir = tempfile::tempdir().expect("dir");
        let mut engine = Engine::new(
            Feed::Chats(runtime(Arc::clone(&state))),
            dir.path().join("chats.idx"),
            well().0,
        )
        .expect("engine");
        engine.look().expect("look");
        engine.work(Instant::now()).expect("one batch");
        assert!(engine.current.is_some(), "the page is being embedded");
        state.lock().expect("state").chats.clear();
        let found = engine.search("kestrel", 5).expect("search");
        assert_eq!(found, "(no matches)\n");
        assert_eq!(engine.index.len(), 0);
    }

    #[test]
    fn an_index_that_does_not_open_is_made_again() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("chats.idx");
        std::fs::write(&path, b"HSEM\x01\x01not an index").expect("write");
        let mut engine =
            Engine::new(Feed::Chats(runtime(chats(3))), path, well().0).expect("starts anyway");
        assert_eq!(engine.index.len(), 0);
        engine.look().expect("look");
        engine.work(far()).expect("work");
        assert_eq!(engine.index.len(), 3);
    }

    #[test]
    fn an_answer_without_its_list_is_refused_not_taken_as_empty() {
        let state = chats(3);
        let dir = tempfile::tempdir().expect("dir");
        let mut engine = Engine::new(
            Feed::Chats(runtime(Arc::clone(&state))),
            dir.path().join("chats.idx"),
            well().0,
        )
        .expect("engine");
        engine.look().expect("look");
        engine.work(far()).expect("work");
        state.lock().expect("state").garbled = true;
        assert!(engine.look().is_err());
        assert_eq!(engine.index.len(), 3, "nothing taken out");
        assert!(!engine.broken(), "a whole answer, though wrong");
    }
}
