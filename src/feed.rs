//! What there is to index, and what changed since: the owner's chats,
//! asked of the agent's runtime over the descriptor it gives this server,
//! or the workspace's text files.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead as _, BufReader, Write as _};
use std::os::fd::FromRawFd as _;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::index::{Place, Source};
use crate::text;

/// A change to the index.
#[derive(Debug, PartialEq)]
pub enum Change {
    /// A source gone, or to be indexed again from its start.
    Remove(String),
    /// A chat named otherwise.
    Retitle { source: String, title: String },
    /// Pieces of a source to add, and what the index then knows of it.
    Add {
        source: String,
        known: Source,
        pieces: Vec<(Place, String)>,
    },
}

/// Turns asked for at once.
const PAGE: u64 = 500;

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

/// The owner's chats, over the descriptor named in `HAVN_CHATS_FD`.
pub struct Chats {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
}

impl Chats {
    pub fn open() -> Result<Self> {
        let fd: i32 = std::env::var("HAVN_CHATS_FD")
            .context("HAVN_CHATS_FD is not set: give this server the owner's chats (`chats: true` in the agent's MCP settings)")?
            .parse()
            .context("HAVN_CHATS_FD is not a descriptor")?;
        // SAFETY: the runtime started this process with that descriptor
        // open, one end of a socket pair, which nothing else in it owns.
        let writer = unsafe { UnixStream::from_raw_fd(fd) };
        let reader = BufReader::new(writer.try_clone()?);
        Ok(Self { reader, writer })
    }

    fn ask(&mut self, request: &Value) -> Result<Value> {
        let mut line = request.to_string();
        line.push('\n');
        self.writer.write_all(line.as_bytes())?;
        let mut answer = String::new();
        if self.reader.read_line(&mut answer)? == 0 {
            bail!("the runtime closed the channel of the owner's chats");
        }
        let answer: Value = serde_json::from_str(&answer).context("the runtime's answer")?;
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

    /// What changed in the owner's chats since `known`.
    pub fn changes(&mut self, known: &BTreeMap<String, Source>) -> Result<Vec<Change>> {
        let answer = self.ask(&json!({"op": "chats"}))?;
        let chats = answer["chats"].as_array().cloned().unwrap_or_default();
        let mut changes = Vec::new();
        let listed: HashSet<&str> = chats.iter().filter_map(|c| c["id"].as_str()).collect();
        changes.extend(
            known
                .keys()
                .filter(|id| !listed.contains(id.as_str()))
                .map(|id| Change::Remove(id.clone())),
        );
        // The newest chats first: what was said lately is searchable soonest.
        for chat in chats.iter().rev() {
            let (Some(id), Some(turns)) = (chat["id"].as_str(), chat["turns"].as_u64()) else {
                continue;
            };
            let title = chat["title"].as_str().unwrap_or_default().to_string();
            let last = chat["last"].as_str().unwrap_or_default();
            let mut from = known.get(id).cloned().unwrap_or_default();
            if from.stamp == last && from.count == turns {
                if known.contains_key(id) && from.title != title {
                    changes.push(Change::Retitle {
                        source: id.into(),
                        title,
                    });
                }
                continue;
            }
            // Fewer turns than indexed: some were deleted. Index it again.
            if turns < from.count || (turns == from.count && from.stamp != last) {
                changes.push(Change::Remove(id.into()));
                from = Source::default();
            }
            loop {
                let mut request = json!({"op": "turns", "chat": id, "limit": PAGE});
                if !from.stamp.is_empty() {
                    request["after"] = json!(from.stamp);
                }
                let page = self.ask(&request)?;
                let page = page["turns"].as_array().cloned().unwrap_or_default();
                if page.is_empty() {
                    break;
                }
                let mut pieces = Vec::new();
                for turn in &page {
                    let (turn_id, time, role, said) = (
                        turn["id"].as_str().unwrap_or_default(),
                        turn["time"].as_str().unwrap_or_default(),
                        turn["role"].as_str().unwrap_or_default(),
                        turn["text"].as_str().unwrap_or_default(),
                    );
                    for (_, _, piece) in text::pieces(said) {
                        pieces.push((
                            Place::Turn {
                                chat: id.into(),
                                turn: turn_id.into(),
                                time: time.into(),
                                role: role.into(),
                            },
                            piece,
                        ));
                    }
                }
                from = Source {
                    stamp: page
                        .last()
                        .and_then(|t| t["id"].as_str())
                        .unwrap_or_default()
                        .into(),
                    count: from.count + page.len() as u64,
                    title: title.clone(),
                };
                changes.push(Change::Add {
                    source: id.into(),
                    known: from.clone(),
                    pieces,
                });
                if from.stamp == last {
                    break;
                }
            }
        }
        Ok(changes)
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

    /// What changed in the files since `known`: a file changed is taken
    /// out and added again; one that is not text is known with no pieces,
    /// so it is not read again until it changes.
    pub fn changes(&self, known: &BTreeMap<String, Source>) -> Vec<Change> {
        let mut found = Vec::new();
        walk(&self.root, &self.root, &mut found);
        // The smallest first: notes are searchable before a large log is
        // indexed.
        found.sort_by_key(|(_, stamp)| {
            stamp
                .split(':')
                .next()
                .and_then(|size| size.parse::<u64>().ok())
                .unwrap_or(u64::MAX)
        });
        let mut changes = Vec::new();
        let seen: HashSet<&str> = found.iter().map(|(path, _)| path.as_str()).collect();
        changes.extend(
            known
                .keys()
                .filter(|path| !seen.contains(path.as_str()))
                .map(|path| Change::Remove(path.clone())),
        );
        for (path, stamp) in &found {
            if known.get(path).is_some_and(|k| &k.stamp == stamp) {
                continue;
            }
            if known.contains_key(path) {
                changes.push(Change::Remove(path.clone()));
            }
            let pieces = std::fs::read(self.root.join(path))
                .ok()
                .filter(|bytes| !bytes.contains(&0))
                .and_then(|bytes| String::from_utf8(bytes).ok())
                .map(|text| {
                    text::pieces(&text)
                        .into_iter()
                        .map(|(from, to, piece)| {
                            (
                                Place::Lines {
                                    path: path.clone(),
                                    from: u32::try_from(from).unwrap_or(u32::MAX),
                                    to: u32::try_from(to).unwrap_or(u32::MAX),
                                },
                                piece,
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            changes.push(Change::Add {
                source: path.clone(),
                known: Source {
                    stamp: stamp.clone(),
                    ..Source::default()
                },
                pieces,
            });
        }
        changes
    }
}

/// The files under `dir` (paths relative to `root`) and each one's size and
/// modification time; links are not followed.
fn walk(root: &Path, dir: &Path, found: &mut Vec<(String, String)>) {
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
                    format!("{}:{modified}", meta.len()),
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_changed_gone_and_not_text() {
        let dir = tempfile::tempdir().expect("dir");
        let root = dir.path();
        std::fs::write(root.join("notes.md"), "Kestrel moved to Neon\n").expect("write");
        std::fs::create_dir_all(root.join(".havn/semantic")).expect("dir");
        std::fs::write(root.join(".havn/semantic/x.idx"), "index").expect("write");
        std::fs::create_dir_all(root.join("node_modules/a")).expect("dir");
        std::fs::write(root.join("node_modules/a/i.js"), "x").expect("write");
        std::fs::write(root.join("photo.jpg"), [0xff, 0xd8, 0x00, 0x10]).expect("write");
        let files = Files::new(root.to_path_buf());

        let changes = files.changes(&BTreeMap::new());
        let mut known = BTreeMap::new();
        let mut added = Vec::new();
        for change in changes {
            let Change::Add {
                source,
                known: k,
                pieces,
            } = change
            else {
                panic!("only additions at first: {change:?}");
            };
            added.push((source.clone(), pieces.len()));
            known.insert(source, k);
        }
        added.sort();
        assert_eq!(
            added,
            [("notes.md".to_string(), 1), ("photo.jpg".to_string(), 0)]
        );

        assert!(files.changes(&known).is_empty(), "nothing changed");

        std::fs::write(root.join("notes.md"), "Kestrel moved to Neon, then back\n").expect("write");
        std::fs::remove_file(root.join("photo.jpg")).expect("remove");
        let changes = files.changes(&known);
        assert!(changes.contains(&Change::Remove("photo.jpg".into())));
        assert!(changes.contains(&Change::Remove("notes.md".into())));
        assert!(
            changes
                .iter()
                .any(|c| matches!(c, Change::Add { source, .. } if source == "notes.md"))
        );
    }

    /// A runtime that answers `chats` and `turns` from a list, as the
    /// agent's does.
    fn runtime(chats: Value, turns: Vec<Value>) -> Chats {
        let (ours, theirs) = UnixStream::pair().expect("pair");
        std::thread::spawn(move || {
            let mut reader = BufReader::new(theirs.try_clone().expect("clone"));
            let mut writer = theirs;
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                let request: Value = serde_json::from_str(&line).expect("request");
                line.clear();
                let answer = match request["op"].as_str() {
                    Some("chats") => json!({"chats": chats}),
                    Some("turns") => {
                        let after = request["after"].as_str().unwrap_or("");
                        let limit = request["limit"].as_u64().unwrap_or(100) as usize;
                        let page: Vec<&Value> = turns
                            .iter()
                            .filter(|t| t["chat"] == request["chat"])
                            .filter(|t| t["id"].as_str().unwrap_or("") > after)
                            .take(limit)
                            .collect();
                        json!({"turns": page})
                    }
                    _ => json!({"key": "07".repeat(32)}),
                };
                writer
                    .write_all(format!("{answer}\n").as_bytes())
                    .expect("answer");
            }
        });
        Chats {
            reader: BufReader::new(ours.try_clone().expect("clone")),
            writer: ours,
        }
    }

    fn turn(chat: &str, id: &str, text: &str) -> Value {
        json!({"chat": chat, "id": id, "time": "2026-12-01T10:00:00Z", "role": "user", "text": text})
    }

    #[test]
    fn chats_new_turns_retitled_and_gone() {
        let turns = vec![
            turn("c1", "t1", "where was the trip"),
            turn("c1", "t2", "Rotterdam"),
            turn("c2", "t3", "call mum"),
        ];
        let chats = json!([
            {"id": "c1", "title": "trip", "turns": 2, "last": "t2"},
            {"id": "c2", "title": "", "turns": 1, "last": "t3"},
        ]);
        let mut feed = runtime(chats, turns);
        assert_eq!(feed.key().expect("key"), [7_u8; 32]);

        let mut known = BTreeMap::new();
        known.insert(
            "c1".to_string(),
            Source {
                stamp: "t1".into(),
                count: 1,
                title: "old".into(),
            },
        );
        known.insert("gone".to_string(), Source::default());
        let changes = feed.changes(&known).expect("changes");
        assert!(changes.contains(&Change::Remove("gone".into())));
        let added: Vec<(&str, &Source, usize)> = changes
            .iter()
            .filter_map(|c| match c {
                Change::Add {
                    source,
                    known,
                    pieces,
                } => Some((source.as_str(), known, pieces.len())),
                _ => None,
            })
            .collect();
        assert_eq!(added.len(), 2, "{changes:?}");
        let c1 = added.iter().find(|a| a.0 == "c1").expect("c1");
        assert_eq!(
            (c1.1.stamp.as_str(), c1.1.count, c1.1.title.as_str(), c1.2),
            ("t2", 2, "trip", 1)
        );

        // Up to date, renamed: only the title changes.
        let mut known = BTreeMap::new();
        known.insert(
            "c1".to_string(),
            Source {
                stamp: "t2".into(),
                count: 2,
                title: "old".into(),
            },
        );
        known.insert(
            "c2".to_string(),
            Source {
                stamp: "t3".into(),
                count: 1,
                title: String::new(),
            },
        );
        assert_eq!(
            feed.changes(&known).expect("changes"),
            [Change::Retitle {
                source: "c1".into(),
                title: "trip".into()
            }]
        );

        // Fewer turns than indexed: indexed again from its first.
        known.get_mut("c1").expect("c1").count = 3;
        let changes = feed.changes(&known).expect("changes");
        assert_eq!(changes[0], Change::Remove("c1".into()));
        assert!(matches!(&changes[1], Change::Add { known, .. } if known.count == 2));
    }
}
