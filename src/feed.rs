//! What there is to index, and what changed since: the owner's chats,
//! asked of the agent's runtime over the descriptor it gives this server,
//! or the workspace's text files. A change names a source; its text is
//! read only when it is indexed.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::os::fd::{AsRawFd as _, FromRawFd as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::index::Source;

/// A change to the index.
#[derive(Debug, PartialEq, Eq)]
pub enum Change {
    /// A source gone, or to be indexed again from its start.
    Remove(String),
    /// A chat named otherwise.
    Retitle { source: String, title: String },
    /// A source to index: a file as it is now (`stamp`), or a chat's turns
    /// after those the index has.
    Index {
        source: String,
        stamp: String,
        title: String,
    },
}

/// What a look at the feed found: the changes since what the index knows,
/// and every source there is now.
#[derive(Debug, Default)]
pub struct Look {
    pub changes: Vec<Change>,
    pub listed: HashSet<String>,
}

/// A turn of a chat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub id: String,
    pub time: String,
    pub role: String,
    pub text: String,
}

/// Turns asked for at once: a page is indexed whole, so a small one keeps
/// a search from waiting on it long.
pub const PAGE: usize = 50;

/// How long the runtime may take to answer.
const ANSWER_WITHIN: Duration = Duration::from_secs(60);

/// Files of the workspace looked at, at most, and their size.
const MOST_FILES: usize = 20_000;
const MOST_BYTES: u64 = 1024 * 1024;

/// Directories not looked in, besides those whose name starts with a dot.
const SKIPPED: &[&str] = &[
    "node_modules",
    "target",
    "__pycache__",
    "venv",
    "dist",
    "build",
];

/// The owner's chats, over the descriptor named in `LANTING_CHATS_FD`.
pub struct Chats {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
    /// An answer did not come whole: the next one read might be its, so
    /// none is trusted again.
    broken: bool,
}

impl Chats {
    pub fn open() -> Result<Self> {
        let fd: i32 = std::env::var("LANTING_CHATS_FD")
            .context("LANTING_CHATS_FD is not set: give this server the owner's chats (`chats: true` in the agent's own MCP settings)")?
            .parse()
            .context("LANTING_CHATS_FD is not a descriptor")?;
        // SAFETY: the runtime started this process with that descriptor
        // open, one end of a socket pair, which nothing else in it owns.
        let writer = unsafe { UnixStream::from_raw_fd(fd) };
        // Not handed on to any process this one might start.
        // SAFETY: fcntl on a descriptor this process owns.
        unsafe { libc::fcntl(writer.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) };
        Self::over(writer)
    }

    fn over(writer: UnixStream) -> Result<Self> {
        writer.set_read_timeout(Some(ANSWER_WITHIN))?;
        let reader = BufReader::new(writer.try_clone()?);
        Ok(Self {
            reader,
            writer,
            broken: false,
        })
    }

    /// Whether the channel can no longer be trusted: the server is to
    /// exit, and be started again with the agent.
    pub fn broken(&self) -> bool {
        self.broken
    }

    fn ask(&mut self, request: &Value) -> Result<Value> {
        if self.broken {
            bail!("the channel of the owner's chats is broken");
        }
        let mut line = request.to_string();
        line.push('\n');
        let mut answer = String::new();
        let read = self
            .writer
            .write_all(line.as_bytes())
            .and_then(|()| self.reader.read_line(&mut answer));
        let answer = match read {
            Ok(n) if n > 0 && answer.ends_with('\n') => serde_json::from_str::<Value>(&answer).ok(),
            _ => None,
        };
        let Some(answer) = answer else {
            self.broken = true;
            bail!("the runtime's answer did not come whole (closed, or late)");
        };
        if let Some(error) = answer.get("error").and_then(Value::as_str) {
            bail!("the runtime: {error}");
        }
        Ok(answer)
    }

    /// The key this server's index is encrypted with.
    pub fn key(&mut self) -> Result<[u8; 32]> {
        let answer = self.ask(&json!({"op": "key"}))?;
        let key = hex::decode(answer["key"].as_str().unwrap_or_default())?;
        key.try_into()
            .map_err(|_| anyhow!("the key is not 32 bytes"))
    }

    /// What changed in the owner's chats since `known`, the newest chats
    /// first.
    pub fn changes(&mut self, known: &BTreeMap<String, Source>) -> Result<Look> {
        let answer = self.ask(&json!({"op": "chats"}))?;
        let chats = answer["chats"]
            .as_array()
            .cloned()
            .context("the runtime's answer has no chats")?;
        let listed: HashSet<String> = chats
            .iter()
            .filter_map(|c| c["id"].as_str().map(str::to_string))
            .collect();
        let mut changes: Vec<Change> = known
            .keys()
            .filter(|id| !listed.contains(id.as_str()))
            .map(|id| Change::Remove(id.clone()))
            .collect();
        for chat in chats.iter().rev() {
            let (Some(id), Some(turns)) = (chat["id"].as_str(), chat["turns"].as_u64()) else {
                continue;
            };
            let title = chat["title"].as_str().unwrap_or_default().to_string();
            let last = chat["last"].as_str().unwrap_or_default();
            let had = known.get(id).cloned().unwrap_or_default();
            if had.stamp == last && had.count == turns {
                if known.contains_key(id) && had.title != title {
                    changes.push(Change::Retitle {
                        source: id.into(),
                        title,
                    });
                }
                continue;
            }
            // Fewer turns than indexed, or as many ending elsewhere: some
            // were deleted. Indexed again from its first.
            if turns < had.count || (turns == had.count && had.stamp != last) {
                changes.push(Change::Remove(id.into()));
            }
            changes.push(Change::Index {
                source: id.into(),
                stamp: String::new(),
                title,
            });
        }
        Ok(Look { changes, listed })
    }

    /// Chat `chat`'s turns after turn `after` (from its first when empty),
    /// oldest first, [`PAGE`] at most.
    pub fn page(&mut self, chat: &str, after: &str) -> Result<Vec<Turn>> {
        let mut request = json!({"op": "turns", "chat": chat, "limit": PAGE});
        if !after.is_empty() {
            request["after"] = json!(after);
        }
        let answer = self.ask(&request)?;
        let mut turns = Vec::new();
        for turn in answer["turns"]
            .as_array()
            .cloned()
            .context("the runtime's answer has no turns")?
        {
            let text = |key: &str| turn[key].as_str().unwrap_or_default().to_string();
            let id = text("id");
            if id.is_empty() {
                bail!("the runtime gave a turn without an id");
            }
            turns.push(Turn {
                id,
                time: text("time"),
                role: text("role"),
                text: text("text"),
            });
        }
        Ok(turns)
    }
}

/// The text files of the workspace at `root`.
pub struct Files {
    root: PathBuf,
}

impl Files {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// What changed in the files since `known`, the smallest first: notes
    /// are searchable before a large log is indexed.
    pub fn changes(&self, known: &BTreeMap<String, Source>) -> Look {
        let mut found = Vec::new();
        walk(&self.root, &self.root, &mut found);
        found.sort_by_key(|(_, size, _)| *size);
        let listed: HashSet<String> = found.iter().map(|(path, _, _)| path.clone()).collect();
        let mut changes: Vec<Change> = known
            .keys()
            .filter(|path| !listed.contains(path.as_str()))
            .map(|path| Change::Remove(path.clone()))
            .collect();
        for (path, _, stamp) in found {
            if known.get(&path).is_some_and(|k| k.stamp == stamp) {
                continue;
            }
            changes.push(Change::Index {
                source: path,
                stamp,
                title: String::new(),
            });
        }
        Look { changes, listed }
    }

    /// The text of file `path` of the workspace; none when it is not a
    /// regular file (a link put in its place is not followed, a pipe not
    /// waited on), is larger than [`MOST_BYTES`], or is not UTF-8 text.
    pub fn read(&self, path: &str) -> Option<String> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.root.join(path))
            .ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.len() > MOST_BYTES {
            return None;
        }
        let mut bytes = Vec::new();
        file.take(MOST_BYTES + 1).read_to_end(&mut bytes).ok()?;
        if bytes.len() as u64 > MOST_BYTES || bytes.contains(&0) {
            return None;
        }
        String::from_utf8(bytes).ok()
    }
}

/// The files under `dir` (paths relative to `root`), each with its size
/// and a stamp of its size and modification time; links are not followed.
fn walk(root: &Path, dir: &Path, found: &mut Vec<(String, u64, String)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        if found.len() >= MOST_FILES {
            return;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = entry.path().symlink_metadata() else {
            continue;
        };
        if meta.is_dir() {
            if !SKIPPED.contains(&name.as_ref()) {
                walk(root, &entry.path(), found);
            }
        } else if meta.is_file() && meta.len() <= MOST_BYTES {
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            if let Ok(path) = entry.path().strip_prefix(root) {
                found.push((
                    path.to_string_lossy().into_owned(),
                    meta.len(),
                    format!("{}:{modified}", meta.len()),
                ));
            }
        }
    }
}

/// A runtime that answers `chats`, `turns` and `key` as the agent's does,
/// from chats and turns a test changes as it goes.
#[cfg(test)]
pub mod testing {
    use std::sync::{Arc, Mutex};

    use super::*;

    /// A chat: its id, title and turns (id, text).
    pub type Chat = (String, String, Vec<(String, String)>);

    #[derive(Default)]
    pub struct Runtime {
        pub chats: Vec<Chat>,
        /// Answer every request with this error.
        pub failing: Option<String>,
        /// Answer `chats` without them.
        pub garbled: bool,
    }

    pub fn runtime(state: Arc<Mutex<Runtime>>) -> Chats {
        let (ours, theirs) = UnixStream::pair().expect("pair");
        std::thread::spawn(move || {
            let mut reader = BufReader::new(theirs.try_clone().expect("clone"));
            let mut writer = theirs;
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                let request: Value = serde_json::from_str(&line).expect("request");
                line.clear();
                let state = state.lock().expect("state");
                let answer = if let Some(error) = &state.failing {
                    json!({"error": error})
                } else {
                    match request["op"].as_str() {
                        Some("chats") if state.garbled => json!({}),
                        Some("chats") => {
                            json!({"chats": state.chats.iter().map(|(id, title, turns)| json!({
                            "id": id, "title": title, "turns": turns.len(),
                            "last": turns.last().map(|t| t.0.clone()),
                        })).collect::<Vec<_>>()})
                        }
                        Some("turns") => {
                            let after = request["after"].as_str().unwrap_or("");
                            let limit = request["limit"].as_u64().unwrap_or(100) as usize;
                            let page: Vec<Value> = state
                                .chats
                                .iter()
                                .filter(|c| c.0 == request["chat"].as_str().unwrap_or(""))
                                .flat_map(|c| c.2.iter())
                                .filter(|t| after.is_empty() || t.0.as_str() > after)
                                .take(limit)
                                .map(|(id, text)| json!({"id": id, "time": "2026-12-01T10:00:00Z", "role": "user", "text": text}))
                                .collect();
                            json!({"turns": page})
                        }
                        _ => json!({"key": "07".repeat(32)}),
                    }
                };
                drop(state);
                if writer.write_all(format!("{answer}\n").as_bytes()).is_err() {
                    return;
                }
            }
        });
        Chats::over(ours).expect("chats")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::testing::{Runtime, runtime};
    use super::*;

    #[test]
    fn files_changed_gone_and_read() {
        let dir = tempfile::tempdir().expect("dir");
        let root = dir.path();
        std::fs::write(root.join("notes.md"), "Kestrel moved to Neon\n").expect("write");
        std::fs::write(root.join("big.txt"), "x".repeat(4000)).expect("write");
        std::fs::create_dir_all(root.join(".lanting/semantic")).expect("dir");
        std::fs::write(root.join(".lanting/semantic/x.idx"), "index").expect("write");
        std::fs::create_dir_all(root.join("node_modules/a")).expect("dir");
        std::fs::write(root.join("node_modules/a/i.js"), "x").expect("write");
        std::fs::write(root.join("photo.jpg"), [0xff, 0xd8, 0x00, 0x10]).expect("write");
        std::os::unix::fs::symlink("/etc/hostname", root.join("link.txt")).expect("link");
        let files = Files::new(root.to_path_buf());

        let changes = files.changes(&BTreeMap::new()).changes;
        let sources: Vec<&str> = changes
            .iter()
            .map(|c| match c {
                Change::Index { source, .. } => source.as_str(),
                other => panic!("only files to index at first: {other:?}"),
            })
            .collect();
        assert_eq!(
            sources,
            ["photo.jpg", "notes.md", "big.txt"],
            "smallest first, no link"
        );
        assert_eq!(
            files.read("notes.md").as_deref(),
            Some("Kestrel moved to Neon\n")
        );
        assert_eq!(files.read("photo.jpg"), None, "not text");
        assert_eq!(files.read("link.txt"), None, "a link is not followed");

        let known: BTreeMap<String, Source> = changes
            .into_iter()
            .map(|c| match c {
                Change::Index { source, stamp, .. } => (
                    source,
                    Source {
                        stamp,
                        ..Source::default()
                    },
                ),
                other => panic!("{other:?}"),
            })
            .collect();
        assert!(files.changes(&known).changes.is_empty(), "nothing changed");

        std::fs::write(root.join("notes.md"), "Kestrel moved to Neon, then back\n").expect("write");
        std::fs::remove_file(root.join("photo.jpg")).expect("remove");
        let changes = files.changes(&known).changes;
        assert!(changes.contains(&Change::Remove("photo.jpg".into())));
        assert!(
            changes
                .iter()
                .any(|c| matches!(c, Change::Index { source, .. } if source == "notes.md"))
        );
        assert_eq!(changes.len(), 2, "{changes:?}");
    }

    #[test]
    fn chats_new_retitled_gone_and_with_turns_deleted() {
        let turns = |ids: &[&str]| {
            ids.iter()
                .map(|id| ((*id).to_string(), format!("turn {id}")))
                .collect::<Vec<_>>()
        };
        let state = Arc::new(Mutex::new(Runtime {
            chats: vec![
                ("c1".into(), "trip".into(), turns(&["t1", "t2"])),
                ("c2".into(), String::new(), turns(&["t3"])),
            ],
            ..Runtime::default()
        }));
        let mut feed = runtime(Arc::clone(&state));
        assert_eq!(feed.key().expect("key"), [7_u8; 32]);

        let mut known = BTreeMap::new();
        known.insert(
            "c1".to_string(),
            Source {
                stamp: "t1".into(),
                count: 1,
                title: "trip".into(),
            },
        );
        known.insert("gone".to_string(), Source::default());
        let to_index = |source: &str, title: &str| Change::Index {
            source: source.into(),
            stamp: String::new(),
            title: title.into(),
        };
        assert_eq!(
            feed.changes(&known).expect("changes").changes,
            [
                Change::Remove("gone".into()),
                to_index("c2", ""),
                to_index("c1", "trip")
            ],
            "the newest chat first"
        );
        assert_eq!(
            feed.page("c1", "t1").expect("page"),
            [Turn {
                id: "t2".into(),
                time: "2026-12-01T10:00:00Z".into(),
                role: "user".into(),
                text: "turn t2".into(),
            }]
        );

        // Up to date, renamed: only the title changes.
        known.remove("gone");
        let c1 = known.get_mut("c1").expect("c1");
        c1.stamp = "t2".into();
        c1.count = 2;
        c1.title = "old".into();
        known.insert(
            "c2".to_string(),
            Source {
                stamp: "t3".into(),
                count: 1,
                title: String::new(),
            },
        );
        assert_eq!(
            feed.changes(&known).expect("changes").changes,
            [Change::Retitle {
                source: "c1".into(),
                title: "trip".into()
            }]
        );

        // A turn deleted and another written: as many turns, another last.
        state.lock().expect("state").chats[0].2 = turns(&["t1", "t4"]);
        known.get_mut("c1").expect("c1").title = "trip".into();
        let changes = feed.changes(&known).expect("changes").changes;
        assert_eq!(changes[0], Change::Remove("c1".into()));
        assert_eq!(changes[1], to_index("c1", "trip"));

        // A turn without an id is refused, not taken as the start.
        state.lock().expect("state").chats[0].2 = vec![(String::new(), "no id".into())];
        assert!(feed.page("c1", "").is_err());
    }
}
