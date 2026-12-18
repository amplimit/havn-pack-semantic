#!/usr/bin/env bash
#
# lanting-pack-semantic — host installer
#
# Installs, once on the host, for all lanting agents on it:
#   /usr/share/lanting/mcp-servers/lanting-semantic
#                     the MCP server, a static binary of this repository's
#                     release (or one given with --binary)
#   /usr/share/lanting/semantic/model-<revision>
#                     multilingual-e5-small (MIT), pinned to one revision,
#                     each file checked against its SHA-256;
#                     /usr/share/lanting/semantic/model is a link to it
# Agents see /usr read-only, so no mount is needed. Every download is over
# HTTPS and checked before it is used; each piece is made complete beside
# its place and renamed into it. Idempotent: re-running keeps what matches.
#
# Usage: sudo ./setup.sh [--version vX.Y.Z] [--binary <path>]
set -euo pipefail

VERSION="v0.2.0"
BINARY=""
SHARE="${LANTING_PACK_SHARE:-/usr/share/lanting}"
REPO="amplimit/lanting-pack-semantic"

# The pinned model: intfloat/multilingual-e5-small at this revision.
MODEL_REVISION="614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_URL="https://huggingface.co/intfloat/multilingual-e5-small/resolve/$MODEL_REVISION"
MODEL_FILES=(
    "config.json 69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959"
    "tokenizer.json 0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
    "model.safetensors 1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
)
# Free space the downloads and the install take, with room to spare.
NEEDED_MB=1100
WORK=""

log() { printf '\033[1;36m[pack]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[pack]\033[0m %s\n' "$*" >&2; }
cleanup() { if [ -n "$WORK" ]; then rm -rf "$WORK"; WORK=""; fi; }
trap cleanup EXIT

while [ $# -gt 0 ]; do
    case "$1" in
        --version|--binary)
            if [ $# -lt 2 ]; then err "$1 takes a value"; exit 1; fi
            if [ "$1" = --version ]; then VERSION="$2"; else BINARY="$2"; fi
            shift 2
            ;;
        *) err "unknown argument $1 (--version vX.Y.Z, --binary <path>)"; exit 1 ;;
    esac
done

if [ "$(id -u)" -ne 0 ]; then
    err "this script writes under $SHARE — re-run with sudo"
    exit 1
fi
for tool in curl tar sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || { err "missing: $tool"; exit 2; }
done
case "$(uname -m)" in
    x86_64) TARGET="x86_64-unknown-linux-musl" ;;
    aarch64|arm64)
        TARGET="aarch64-unknown-linux-musl"
        # The aarch64 build uses half-precision instructions (FP16,
        # ARMv8.2-A): Graviton2 and later, Ampere, Cortex-A76 and later.
        if ! grep -qwE 'fphp|asimdhp' /proc/cpuinfo; then
            err "this CPU has no FP16 (ARMv8.2-A), which the aarch64 build needs (a Raspberry Pi 4 or Graviton1 does not have it)"
            exit 4
        fi
        ;;
    *) err "unsupported arch: $(uname -m) (x86_64 and aarch64 only)"; exit 4 ;;
esac
# Readable to agents whatever root's umask.
install -d -m 0755 "$SHARE" "$SHARE/semantic" "$SHARE/mcp-servers"
WORK="$(mktemp -d "$SHARE/semantic/.setup.XXXXXX")"

# Download $1 to $2 over HTTPS only.
fetch() {
    log "fetching $1"
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --retry 3 "$1" -o "$2"
}
# Check file $1 against SHA-256 $2.
check() {
    if ! echo "$2  $1" | sha256sum -c --status; then
        err "SHA-256 mismatch for $(basename "$1") — expected $2, got $(sha256sum "$1" | cut -d' ' -f1). Nothing was installed."
        exit 6
    fi
}

# Everything is fetched and checked first, then put in place, the binary
# last but for the link: a binary and a model of different releases do not
# run together (the binary checks the model's revision file).

# The binary: one given, or the release's, checked against the .sha256
# beside it, which tells a download cut short or garbled, not a release
# replaced; the model files are pinned here.
if [ -n "$BINARY" ]; then
    cp "$BINARY" "$WORK/lanting-semantic"
else
    asset="lanting-semantic-$TARGET.tar.gz"
    base="https://github.com/$REPO/releases/download/$VERSION"
    fetch "$base/$asset" "$WORK/$asset"
    fetch "$base/$asset.sha256" "$WORK/$asset.sha256"
    check "$WORK/$asset" "$(cut -d' ' -f1 "$WORK/$asset.sha256")"
    tar -xzf "$WORK/$asset" -C "$WORK" lanting-semantic
fi
chmod 0755 "$WORK/lanting-semantic"
"$WORK/lanting-semantic" --version >/dev/null || { err "the binary does not run here"; exit 7; }

# The model, unless this revision is installed whole.
model_dir="$SHARE/semantic/model-${MODEL_REVISION:0:12}"
whole=1
for entry in "${MODEL_FILES[@]}"; do
    read -r name sha <<<"$entry"
    if ! { [ -f "$model_dir/$name" ] && echo "$sha  $model_dir/$name" | sha256sum -c --status; }; then
        whole=0
    fi
done
if [ "$whole" -eq 1 ]; then
    # An install of an earlier setup.sh has its files but no revision mark.
    if [ "$(cat "$model_dir/revision" 2>/dev/null)" != "$MODEL_REVISION" ]; then
        echo "$MODEL_REVISION" > "$model_dir/revision"
        chmod 0644 "$model_dir/revision"
    fi
    log "the model is installed: $model_dir"
else
    avail_kb="$(df -Pk "$SHARE" | awk 'NR == 2 {print $4}')"
    if [ "$avail_kb" -lt $((NEEDED_MB * 1024)) ]; then
        err "only $((avail_kb / 1024)) MB free under $SHARE — the model needs about $NEEDED_MB MB"
        exit 5
    fi
    mkdir -p "$WORK/model"
    for entry in "${MODEL_FILES[@]}"; do
        read -r name sha <<<"$entry"
        fetch "$MODEL_URL/$name" "$WORK/model/$name"
        check "$WORK/model/$name" "$sha"
    done
    echo "$MODEL_REVISION" > "$WORK/model/revision"
    chmod 0755 "$WORK/model"
    chmod 0644 "$WORK/model"/*
    rm -rf "$model_dir"
    mv "$WORK/model" "$model_dir"
    log "installed the model: $model_dir"
fi
mv "$WORK/lanting-semantic" "$SHARE/mcp-servers/lanting-semantic"
log "installed $("$SHARE/mcp-servers/lanting-semantic" --version): $SHARE/mcp-servers/lanting-semantic"
ln -sfn "$(basename "$model_dir")" "$WORK/model-link"
mv -T "$WORK/model-link" "$SHARE/semantic/model"
# Models of earlier revisions: an index made with one is made again.
for old in "$SHARE"/semantic/model-*; do
    if [ -d "$old" ] && [ "$old" != "$model_dir" ]; then
        rm -rf "$old"
        log "removed $(basename "$old")"
    fi
done

cat <<EOF

Done. To use it, in an agent's own MCP settings (the dashboard's MCP
section, or its policy), with can_use_mcp on:

  "semantic-files": { "binary": "lanting-semantic", "args": ["workspace"] }
  "semantic-chats": { "binary": "lanting-semantic", "args": ["chats"], "chats": true }

then restart the agent. See README.md for what each does and what it costs.
EOF
