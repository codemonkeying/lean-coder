#!/usr/bin/env bash
# Hygiene lint. One command, run before a commit.
# Flags things that shouldn't ship in source:
#   - dash-like unicode (em/en/figure/bar/box) and stray unicode arrows
#     (keep source ASCII so diffs and terminals stay clean)
#   - likely secrets / PII: non-example IPv4, real-looking emails, private keys,
#     MAC addresses
# Exits 0 when clean, 1 when anything is found. Add patterns here, not in your head.
set -u
# The \x{...} patterns need a UTF-8 locale; without one grep errors out and finds nothing.
for _l in "${LC_ALL:-${LC_CTYPE:-${LANG:-}}}" C.UTF-8 en_US.UTF-8; do
  export LC_ALL="$_l"
  printf 'a\xe2\x80\x8bb\n' | grep -qP '\x{200b}' 2>/dev/null && break
  _l=""
done
[ -n "$_l" ] || { echo "FAIL: no UTF-8 locale, the unicode checks can't run"; exit 1; }
cd "$(dirname "$0")/.." || exit 2   # repo root (this script lives in tests/)

# Lines marked "sweep-ok" are excluded from all checks - for a line that
# legitimately needs a flagged token (a load-bearing TUI glyph, a protocol
# constant, an example address). Works from a code comment (`# sweep-ok`) or a
# markdown/HTML one (`<!-- sweep-ok -->`).
nosweep() { grep -Fv 'sweep-ok'; }

# Files to scan: git-tracked source/docs (includes anything staged for the commit).
# Falls back to a full working-tree scan outside a git repo. The sweep excludes
# itself (it holds the patterns).
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  mapfile -t FILES < <(git ls-files -- '*.py' '*.md' '*.sh' | grep -vx 'tests/_sweep.sh' | sort)
else
  mapfile -t FILES < <(find . \
    \( -name '*.py' -o -name '*.md' -o -name '*.sh' \) \
    -not -name '_sweep.sh' \
    -not -path '*/tests/_smoketest_local.py' \
    -not -path '*/__pycache__/*' | sort)
fi

fails=0
report() {  # name, hits  (hits passed as an arg, not piped: keeps the counter
            # in this shell - a piped last stage would run in a subshell)
  local name="$1" hits="$2"
  if [ -n "$hits" ]; then
    echo "FAIL: $name"
    printf '%s\n' "$hits" | sed 's/^/    /'
    fails=$((fails + 1))
  else
    echo "ok:   $name"
  fi
}

# --- ASCII hygiene ---------------------------------------------------------
# No -o: keep the whole line so a `sweep-ok` marker on it survives to nosweep
# (grep -o would emit only the glyph, and the marker filter could never see it).
report "dash-like unicode (use ASCII -)" \
  "$(grep -rnP "[\x{2012}-\x{2015}\x{2212}\x{2500}]" "${FILES[@]}" | nosweep)"

report "unicode arrows (use ASCII -> )" \
  "$(grep -rnP "[\x{2190}-\x{21FF}\x{2794}\x{27A1}]" "${FILES[@]}" | nosweep)"

# Invisible / zero-width / format-control / bidi / variation-selector / unicode-tag
# chars: zero legit use in source, and the exact vector for a fingerprint/watermark
# smuggled into tracked source. Keep this set in sync with _scrub_invisible() in
# lean-tools/builtins.py (which strips the same class from model-written files).
report "invisible / zero-width / control unicode (watermark/smuggle vector)" \
  "$(grep -rnP "[\x{200b}-\x{200f}\x{2060}-\x{2065}\x{206a}-\x{206f}\x{fff9}-\x{fffb}\x{feff}\x{00ad}\x{061c}\x{180e}\x{202a}-\x{202e}\x{2066}-\x{2069}\x{fe00}-\x{fe0f}\x{E0000}-\x{E0fff}\x{034f}\x{115f}\x{1160}\x{3164}\x{ffa0}]" "${FILES[@]}" | nosweep)"

# --- likely secrets / PII --------------------------------------------------
# Any dotted-quad that is NOT localhost, 0.0.0.0, or an RFC 5737 doc range
# (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24). Use the doc ranges in examples.
report "non-example IPv4 (use 192.0.2.x / 198.51.100.x / 203.0.113.x)" \
  "$(grep -rnoE '\b([0-9]{1,3}\.){3}[0-9]{1,3}\b' "${FILES[@]}" \
     | grep -vE ':(127\.0\.0\.1|0\.0\.0\.0|192\.0\.2\.[0-9]{1,3}|198\.51\.100\.[0-9]{1,3}|203\.0\.113\.[0-9]{1,3})$' \
     | nosweep)"

# Real-looking email addresses (allow example.com and *.example placeholders).
report "email addresses (use user@host or *.example)" \
  "$(grep -rnoE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' "${FILES[@]}" \
     | grep -viE '@example\.|\.example(:|$)|@host' \
     | nosweep)"

report "private keys / public-key material" \
  "$(grep -rniE 'BEGIN [A-Z0-9 ]*PRIVATE KEY|ssh-rsa AAAA|ssh-ed25519 AAAA' "${FILES[@]}" | nosweep)"

report "MAC addresses" \
  "$(grep -rniE '\b([0-9a-f]{2}:){5}[0-9a-f]{2}\b' "${FILES[@]}" | nosweep)"

# --- private-file leak guard ----------------------------------------------
# A file that declares itself NOT for the public repo (e.g. tests/_smoketest_local.py,
# which tests private canon-only providers) must never be git-TRACKED. If it is, a
# publish push would leak it. We match the self-declaration marker in any TRACKED
# file and fail so it is caught before it ships. Fix: keep the file, untrack it
# ('git rm --cached <f>') and ensure .gitignore does NOT force-include it.
# The marker is written EXACT (no space in the parens) so this guard line and the
# sweep script itself don't self-trip.
_PRIVATE_MARKER='NEVER-PUBLISH'   # sweep-ok
report "private file is git-tracked (would leak on publish)" \
  "$(grep -rnl "Never committed to public\|$_PRIVATE_MARKER" "${FILES[@]}" | nosweep)"

# --- private-name guard ------------------------------------------------------
# Names of unpublished providers live ONLY in the gitignored tests/.private_names
# (one per line), so not even this guard reveals them. Any TRACKED file (code, docs,
# .gitignore, anything) that mentions one fails. A public checkout has no list: skip.
if [ -f tests/.private_names ] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  report "private provider name in a tracked file" \
    "$(git ls-files -z | xargs -0 grep -nIiF -f <(grep -v '^[[:space:]]*$' tests/.private_names) 2>/dev/null)"
fi
# Private infra/employer words: gitignored tests/.private_words, whole-word match.
if [ -f tests/.private_words ] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  report "private infra/employer word in a tracked file" \
    "$(git ls-files -z | xargs -0 grep -nIiwF -f <(grep -v '^[[:space:]]*$' tests/.private_words) 2>/dev/null | nosweep)"
fi
echo
if [ "$fails" -eq 0 ]; then
  echo "SWEEP CLEAN"
  exit 0
fi
echo "SWEEP FOUND $fails categor(y/ies) of issues"
exit 1
