#!/bin/sh
# build-release.sh: build the release binary with local paths mapped out of
# it, then fail if its strings still hold an absolute home path or extra
# private pattern.
#
#   sh scripts/build-release.sh           build and scan target/release/redeye
#   REDEYE_LEAK_EXTRA=FILE sh ...         also scan the binary for the extended
#                                         regexes in FILE (one per line,
#                                         case-insensitive or prefixed with
#                                         "case:"; keep FILE outside the repo)
set -eu

cd "$(dirname "$0")/.."

sysroot=$(rustc --print sysroot)
commit=$(rustc -vV | sed -n 's/^commit-hash: //p')
if [ -z "$commit" ]; then
    echo "build-release: rustc reports no commit hash" >&2
    exit 1
fi
root=$(pwd -P)
sep=$(printf '\037')
flags=""
add() { flags="${flags:+$flags$sep}--remap-path-prefix=$1=$2"; }
# When several prefixes match, rustc applies the last: general ones first.
if [ -n "${HOME:-}" ]; then
    add "$HOME" "~"
    add "${CARGO_HOME:-$HOME/.cargo}" "/cargo"
elif [ -n "${CARGO_HOME:-}" ]; then
    add "$CARGO_HOME" "/cargo"
fi
add "$root" "."
add "$sysroot" "/rustc/$commit"
add "$sysroot/lib/rustlib/src/rust" "/rustc/$commit"

CARGO_ENCODED_RUSTFLAGS=$flags cargo build --release --locked --offline

bin=${CARGO_TARGET_DIR:-target}/release/redeye
if [ ! -f "$bin" ]; then
    echo "build-release: no binary at $bin" >&2
    exit 1
fi

hits=$(strings -a -n 4 "$bin" | grep -E '/(home|Users|Volumes)/[A-Za-z0-9_-]' | sort -u || true)
if [ -n "${HOME:-}" ] && [ "$HOME" != "/" ]; then
    home_hits=$(strings -a -n 4 "$bin" | grep -F -e "$HOME" | sort -u || true)
    hits=$(printf '%s\n%s' "$hits" "$home_hits" | sed '/^$/d' | sort -u)
fi
if [ -n "${REDEYE_LEAK_EXTRA:-}" ]; then
    while IFS= read -r p; do
        case "$p" in
            '') ;;
            case:*)
                more=$(strings -a -n 4 "$bin" | grep -E -e "${p#case:}" | sort -u || true)
                hits=$(printf '%s\n%s' "$hits" "$more" | sed '/^$/d')
                ;;
            *)
                more=$(strings -a -n 4 "$bin" | grep -i -E -e "$p" | sort -u || true)
                hits=$(printf '%s\n%s' "$hits" "$more" | sed '/^$/d')
                ;;
        esac
    done < "$REDEYE_LEAK_EXTRA"
fi
if [ -n "$hits" ]; then
    printf '%s\n' "$hits"
    echo "build-release: $(printf '%s\n' "$hits" | wc -l | tr -d ' ') hit(s) in $bin" >&2
    exit 1
fi
echo "build-release: $bin ($(wc -c < "$bin" | tr -d ' ') bytes), no home paths or leaks"
