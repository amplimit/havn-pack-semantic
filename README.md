# lanting-pack-semantic

Lanting was called Havn up to its release 0.3.8, and this repository was `havn-pack-semantic`. This release works with Lanting 0.4.0 and later; the gateway versions this README names before 0.4.0 are Havn's.

Search by meaning for [Lanting](https://github.com/amplimit/lanting) agents: the text files of an agent's workspace, and its owner's past chats, in any language. Lanting's core searches by keyword ([amplimit/lanting#428](https://github.com/amplimit/lanting/issues/428)); this pack adds what keywords miss: a question in Chinese finds what was said in English, and "what broke last time" finds "the outage was an expired certificate".

It is one MCP server, `lanting-semantic`, that an agent runs twice:

| Server | Tool | Searches | Offered |
|---|---|---|---|
| `lanting-semantic workspace` | `search_files` | the workspace's text files | wherever the agent's MCP tools are |
| `lanting-semantic chats` | `search_chats` | the owner's past chats | only answering the owner's own message, outside groups |

Results are ranked by meaning (the vectors of [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), about 100 languages) and by words (BM25; Chinese, Japanese and Korean by pairs of characters) together, so names, numbers and code in Latin letters and digits still match as written (a name in Chinese or Japanese is found by its pairs of characters and by meaning). A result shares enough of the question's words (a rare one such as a name, a number or an identifier, or half of them by weight), or is among the nearest by meaning, as many as asked for (five by default), chosen by meaning alone so that text sharing a common word does not take their place. A model's nearness says less across languages and for a few words, so the nearest are given for the agent to judge, and only text far from the question is left out: results come also when none answers, and the tools tell the agent to say so rather than guess. They ask for the whole question, which is matched better than keywords. In the chats, the owner's latest turn, the question being answered, is left out of the results.

Needs Lanting 0.4.0 or later: MCP servers are told the agent's workspace in `LANTING_WORKSPACE`, and a server set `chats: true` gets the owner's chats.

## Install

On the gateway's host, as root:

```sh
git clone https://github.com/amplimit/lanting-pack-semantic
cd lanting-pack-semantic
sudo ./setup.sh
```

It installs, checked against pinned SHA-256s:

- `/usr/share/lanting/mcp-servers/lanting-semantic`, the static binary of this repository's release for the host's architecture: x86_64, or aarch64 with FP16 (ARMv8.2-A: Graviton2 and later, Ampere, Cortex-A76 and later such as a Raspberry Pi 5; not a Raspberry Pi 4), which `setup.sh` checks;
- `/usr/share/lanting/semantic/model-614241f622f5/`, the model's `config.json`, `tokenizer.json` and `model.safetensors` (470 MB), with `/usr/share/lanting/semantic/model` a link to it.

Agents see `/usr` read-only, so no mount or other gateway setting is needed. `--binary <path>` installs a binary built here (`cargo build --release`) instead of the release's.

## Use

In an agent's own MCP settings (the MCP section of its settings page, or its policy), with `can_use_mcp` on:

```json
"mcp_servers": {
  "semantic-files": { "binary": "lanting-semantic", "args": ["workspace"] },
  "semantic-chats": { "binary": "lanting-semantic", "args": ["chats"], "chats": true }
}
```

then restart the agent. Either can be used alone. `chats: true` is the "give it the owner's chats" switch of the settings page; it is honoured only in the agent's own settings, not in a role's.

Arguments: `--model <dir>` (default `/usr/share/lanting/semantic/model`), `--threads <n>` (half the host's CPUs, one to four, by default).

## What it keeps, and who sees what

- **The index** is in the agent's workspace, under `.lanting/semantic/`: `workspace.idx` and `chats.idx`. It is kept up to date in the background, and each search looks first: a file deleted or a chat deleted is taken out at once, a chat renamed renamed; a file changed (by its size and modification time) or a chat with new turns is queued, and indexed before older work; a chat with turns deleted is indexed again from its first. A search indexes for up to ten seconds before it answers, so what was just said or written is found, and says when some is left: the first indexing goes on in the background, small files and the newest chats first. If the index cannot be read (written over, cut short, or of another key), it is made again. It is written at most every five minutes while a first indexing goes on, when nothing is left to index, and when the agent stops: an agent killed outright loses at most five minutes of indexing, which is done again.
- **The chats index is encrypted** (XChaCha20-Poly1305) with a key the agent's runtime keeps for this server in the agent's database, out of the reach of its tools: the agent's `shell` can read the file, not the chats in it. Its vectors are encrypted too, as text can be recovered from a vector. The key is the server's by its name: an entry renamed gets a new key, and its index is made again.
- **The chats** come from the runtime over a descriptor of the server's own, which no tool or other server has. If the runtime stops answering on it (a minute without an answer), the server exits rather than risk reading one answer as another's, and `search_chats` is back when the agent next starts. They are the owner's chats that `conversation_search` searches for the owner (groups and webhooks aside), the person's and the agent's turns.
- **Who searches them:** Lanting offers `search_chats` only in a turn that answers the owner's own message outside a group, never in a scheduled run, a heartbeat or another agent's query. Strangers and groups keep core's keyword search of their own chats.
- **The workspace index** is not encrypted: the workspace is readable by the agent's tools already. Files under directories whose name starts with a dot, `node_modules`, `target`, `__pycache__`, `venv`, `dist` and `build`, files over 1 MiB and files that are not UTF-8 text are left out; 20,000 files at most.

## What it costs

- **Memory:** the model is loaded when there is something to embed and let go after ten minutes with none. Loaded, a server takes about 750 MB, and about 1.2 GB for a moment while it loads. Two servers of one agent take that twice while both are loaded; several agents, that many times. Size the host for the agents that search at once.
- **CPU:** indexing embeds about 7 pieces of text a second on two threads of a 4-vCPU VPS (a piece is up to 480 characters). The first indexing takes minutes for a few thousand pieces, and hours for a workspace of thousands of large files; after that, only what changed.
- **Threads:** each server runs the threads it computes on and two of its own. An agent's `resource_limits.pids_max` (64 by default) counts them: with both servers and many tools at once, raise it to 128.
- **Disk:** about 1 KB of index a piece, plus its text.

## Upgrading

Run a newer `setup.sh` with `--version`, then restart the agents that use it. An index made with another model is made again.

## Uninstall

Remove the agents' `lanting-semantic` entries and restart them, then:

```sh
sudo rm -rf /usr/share/lanting/mcp-servers/lanting-semantic /usr/share/lanting/semantic
```

Each agent's `.lanting/semantic/` can be deleted from its workspace.

## Building

```sh
cargo build --release
cargo test
# The test that loads the model:
LANTING_SEMANTIC_MODEL=/usr/share/lanting/semantic/model cargo test -- --ignored
```

`LANTING_SEMANTIC_DEBUG=1` writes, to stderr (the agent's log), where the nearest records of each search are and how near, not what they say, and the memory the model takes.

## Licence

Apache-2.0 (see `LICENSE`). The model is under MIT; see `NOTICE`.
