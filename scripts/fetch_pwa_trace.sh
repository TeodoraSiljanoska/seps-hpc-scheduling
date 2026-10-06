#!/usr/bin/env bash
# Download a public SWF (Parallel Workloads Archive mirrors) or build a PWA-compatible fallback.
# Saves to ../data/traces/pwa_default.swf for `python3 -m src.main --use-default-trace`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/traces/pwa_default.swf"
mkdir -p "$(dirname "$DEST")"

UA='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'

is_html_blob() {
  local f="$1"
  [[ -s "$f" ]] || return 1
  head -c 64 "$f" | grep -qiE '<!DOCTYPE|<html|Something went wrong' && return 0
  return 1
}

try_fetch() {
  local url="$1"
  echo "Trying: $url"
  local tmp
  tmp="$(mktemp)"
  if ! curl -fsSL -A "$UA" --connect-timeout 25 --max-time 180 -L -o "$tmp" "$url"; then
    rm -f "$tmp"
    return 1
  fi
  if is_html_blob "$tmp"; then
    echo "  (server returned HTML block page — often geo/WAF; try VPN, campus network, or manual download — see data/traces/README.md)"
    rm -f "$tmp"
    return 1
  fi
  if file "$tmp" | grep -qi gzip || [[ "$(file -b "$tmp")" == *gzip* ]]; then
    gunzip -c "$tmp" > "$DEST" || { rm -f "$tmp" "$DEST"; return 1; }
    rm -f "$tmp"
  else
    mv "$tmp" "$DEST"
  fi
  if is_html_blob "$DEST"; then
    rm -f "$DEST"
    return 1
  fi
  if [[ -s "$DEST" ]] && [[ "$(wc -l < "$DEST" | tr -d ' ')" -ge 50 ]]; then
    echo "OK: $(wc -l < "$DEST") lines from HTTP."
    return 0
  fi
  rm -f "$DEST"
  return 1
}

# Ordered list — verify paths on https://www.cs.huji.ac.il/labs/parallel/workload/logs.html
# (older nested paths like l_nasa_ipsc/l_nasa_ipsc/ often 404).
URLS=(
  "https://www.cs.huji.ac.il/labs/parallel/workload/l_nasa_ipsc/NASA-iPSC-1993-3.1-cln.swf.gz"
  "https://www.cs.huji.ac.il/labs/parallel/workload/l_metacentrum/metacentrum-g.swf"
  "https://www.cs.huji.ac.il/labs/parallel/workload/l_sharcnet/moose.swf"
)

for u in "${URLS[@]}"; do
  try_fetch "$u" && exit 0
  rm -f "$DEST"
done

echo "HTTP fetch failed; writing PWA-compatible fallback SWF (replace with real archive file for defense)."
python3 "$ROOT/scripts/write_fallback_swf.py"
echo "Run: python3 -m src.main --jobs 3000 --use-default-trace"
