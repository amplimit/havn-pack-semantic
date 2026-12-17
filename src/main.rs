//! `lanting-semantic`: an MCP server of a Lanting agent that searches by meaning
//! and by words, in any language.
//!
//! - `lanting-semantic workspace`: the text files of the agent's workspace;
//! - `lanting-semantic chats`: the owner's past chats, which the agent's
//!   runtime gives a server set `chats: true` over a descriptor of its own.
//!
//! It keeps its index in the agent's workspace, which the runtime names in
//! `LANTING_WORKSPACE`, under
//! `.lanting/semantic/`; the chats' encrypted with the key the runtime keeps
//! for it. `--model <dir>` is the model's directory
//! (`/usr/share/lanting/semantic/model` by default, which agents see
//! read-only); `--threads <n>` the threads it computes on (half the CPUs,
//! from one to four, by default).

mod embed;
mod engine;
mod feed;
mod index;
mod text;

use std::io::{BufRead as _, Write as _};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use serde_json::{Value, json};

use crate::embed::{Embedder, Model};
use crate::engine::{Engine, Feed, Loader};

const USAGE: &str = "lanting-semantic workspace|chats [--model <dir>] [--threads <n>]";

const DEFAULT_MODEL: &str = "/usr/share/lanting/semantic/model";

/// Results a search gives by default, and at most.
const LIMIT: u64 = 5;
const MOST: u64 = 20;

/// How often the feed is asked what changed, with nothing else to do.
const LOOK_EVERY: Duration = Duration::from_secs(60);

/// How long the background indexes between looks at the searches waiting.
const STEP: Duration = Duration::from_secs(2);

/// How long it waits after a failure before trying again, but for a
/// search.
const BACK_OFF: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Workspace,
    Chats,
}

impl Mode {
    fn tool(self) -> Value {
        let (name, description) = match self {
            Self::Chats => (
                "search_chats",
                "Search the owner's earlier chats by meaning and by words, in any \
                 language: a question in one language finds what was said in another, \
                 and names, numbers and code are matched as written. Use it when \
                 conversation_search finds nothing, or to find what was said in other \
                 words. Give the whole question, as a sentence that stands on its own \
                 (what \"it\" or \"that\" is said), not a few keywords: it is matched by \
                 meaning. Returns the turns that match best, with their chat, date, turn \
                 id and an excerpt, best first, also when none answers: judge which do, \
                 and say so rather than guess when none does. Pass an id to \
                 conversation_search's `turn` to read the turns around it.",
            ),
            Self::Workspace => (
                "search_files",
                "Search the text files of your workspace by meaning and by words, in any \
                 language: a question finds the passage that answers it though it uses \
                 other words, and names, numbers and code are matched as written. Give the \
                 whole question, as a sentence that stands on its own, not a few keywords: \
                 it is matched by meaning. Returns the passages that match best, each file \
                 with its lines and an excerpt, best first, also when none answers: judge \
                 which do, say so rather than guess when none does, and read the file for \
                 the rest.",
            ),
        };
        json!({
            "name": name,
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The question, in full sentences, in any language."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MOST, "description": format!("Results, {LIMIT} by default.")}
                },
                "required": ["query"]
            }
        })
    }
}

/// Whether `LANTING_SEMANTIC_DEBUG` is set: what a search weighed, and the
/// memory the model takes, go to stderr.
pub fn debug() -> bool {
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("LANTING_SEMANTIC_DEBUG").is_some())
}

struct Search {
    query: String,
    limit: usize,
    answer: mpsc::Sender<Result<String>>,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut mode = None;
    let mut model = PathBuf::from(DEFAULT_MODEL);
    let cpus = std::thread::available_parallelism().map_or(2, std::num::NonZero::get);
    let mut threads = (cpus / 2).clamp(1, 4);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "workspace" => mode = Some(Mode::Workspace),
            "chats" => mode = Some(Mode::Chats),
            "--model" => model = PathBuf::from(args.next().context("--model takes a directory")?),
            "--threads" => {
                threads = args
                    .next()
                    .and_then(|n| n.parse::<usize>().ok())
                    .filter(|n| *n > 0)
                    .context("--threads takes a number above 0")?;
            }
            "--version" => {
                println!("lanting-semantic {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            other => {
                bail!("unknown argument {other:?}: {USAGE}")
            }
        }
    }
    let Some(mode) = mode else {
        bail!("{USAGE}");
    };
    // SAFETY: no other thread runs yet. candle computes on as many threads
    // as this says, as rayon does.
    unsafe { std::env::set_var("RAYON_NUM_THREADS", threads.to_string()) };
    // The runtime names the agent's workspace. Without it (a Lanting before
    // 0.3.3) the working directory is no workspace: the gateway's own, or
    // `/`, is not to be walked or written.
    let workspace = std::env::var_os("LANTING_WORKSPACE")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .context(
            "LANTING_WORKSPACE is not set to a path: this server needs Lanting 0.4.0 or later",
        )?;
    let (feed, file) = match mode {
        Mode::Chats => {
            // Nothing of this process (its memory, its descriptor of the
            // owner's chats) to another of the same user, nor a core dump.
            // SAFETY: prctl with integer arguments.
            unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) };
            (Feed::Chats(feed::Chats::open()?), "chats.idx")
        }
        Mode::Workspace => (
            Feed::Files(feed::Files::new(workspace.clone())),
            "workspace.idx",
        ),
    };
    let path = workspace.join(".lanting/semantic").join(file);
    let load: Loader = Box::new(move || Ok(Box::new(Model::load(&model)?) as Box<dyn Embedder>));
    let engine = Engine::new(feed, path, load)?;

    let (searches, asked) = mpsc::channel::<Search>();
    let worker = std::thread::spawn(move || run(engine, &asked));
    serve(mode, &searches)?;
    drop(searches);
    let _ = worker.join();
    Ok(())
}

/// Index in the background, and answer each search as it comes.
fn run(mut engine: Engine, asked: &mpsc::Receiver<Search>) {
    if let Err(e) = engine.look() {
        eprintln!("lanting-semantic: {e:#}");
    }
    loop {
        // The owner's chats can no longer be asked for: exit, so the
        // runtime's next start of the agent starts this server afresh.
        if engine.broken() {
            eprintln!("lanting-semantic: the channel of the owner's chats is broken; exiting");
            engine.save(true);
            std::process::exit(1);
        }
        let wait = if engine.busy() {
            Duration::ZERO
        } else {
            LOOK_EVERY
        };
        match asked.recv_timeout(wait) {
            Ok(search) => {
                let _ = search
                    .answer
                    .send(engine.search(&search.query, search.limit));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let step = if engine.busy() {
                    engine.work(Instant::now() + STEP)
                } else {
                    engine.look()
                };
                engine.save(false);
                engine.rest();
                if let Err(e) = step {
                    eprintln!("lanting-semantic: {e:#}");
                    // Not again at once: at the next search, or a while on.
                    if let Ok(search) = asked.recv_timeout(BACK_OFF) {
                        let _ = search
                            .answer
                            .send(engine.search(&search.query, search.limit));
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                engine.save(true);
                return;
            }
        }
    }
}

/// Protocol versions this server speaks, the newest first.
const VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// Speak MCP on stdin and stdout, a JSON-RPC message a line.
fn serve(mode: Mode, searches: &mpsc::Sender<Search>) -> Result<()> {
    let mut stdout = std::io::stdout();
    for line in std::io::stdin().lock().split(b'\n') {
        let line = line?;
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let Ok(message) = serde_json::from_slice::<Value>(&line) else {
            write(
                &mut stdout,
                &json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "parse error"}}),
            )?;
            continue;
        };
        // A notification, or an answer to a request of ours (there are
        // none), gets no answer.
        let Some(id) = message.get("id").cloned() else {
            continue;
        };
        let Some(method) = message["method"].as_str() else {
            if message.get("result").is_none() && message.get("error").is_none() {
                write(
                    &mut stdout,
                    &json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32600, "message": "a request has a method"}}),
                )?;
            }
            continue;
        };
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let result = match method {
            "initialize" => {
                let asked = params["protocolVersion"].as_str().unwrap_or_default();
                let version = VERSIONS
                    .iter()
                    .find(|v| **v == asked)
                    .unwrap_or(&VERSIONS[0]);
                Ok(json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": "lanting-semantic", "version": env!("CARGO_PKG_VERSION")}
                }))
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": [mode.tool()]})),
            "tools/call" => {
                if params["name"] == mode.tool()["name"] {
                    Ok(call(&params, searches))
                } else {
                    Err(json!({"code": -32602, "message": format!("no tool {}", params["name"])}))
                }
            }
            other => Err(json!({"code": -32601, "message": format!("no method {other}")})),
        };
        let answer = match result {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error}),
        };
        write(&mut stdout, &answer)?;
    }
    Ok(())
}

fn call(params: &Value, searches: &mpsc::Sender<Search>) -> Value {
    let text = |text: String, error: bool| json!({"content": [{"type": "text", "text": text}], "isError": error});
    let query = params["arguments"]["query"]
        .as_str()
        .unwrap_or_default()
        .trim();
    if query.is_empty() {
        return text("give `query`: what to look for".into(), true);
    }
    let limit = params["arguments"]["limit"]
        .as_u64()
        .map_or(LIMIT, |n| n.clamp(1, MOST));
    let (answer, answered) = mpsc::channel();
    let asked = searches.send(Search {
        query: query.into(),
        limit: usize::try_from(limit).unwrap_or(5),
        answer,
    });
    match asked.ok().and_then(|()| answered.recv().ok()) {
        Some(Ok(found)) => text(found, false),
        Some(Err(e)) => text(format!("the search failed: {e:#}"), true),
        None => {
            // The worker is gone: exit, so the runtime starts this server
            // again with the agent, rather than answer nothing for good.
            eprintln!("lanting-semantic: the indexing thread stopped");
            std::process::exit(1);
        }
    }
}

fn write(stdout: &mut std::io::Stdout, message: &Value) -> Result<()> {
    let mut out = stdout.lock();
    out.write_all(message.to_string().as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}
