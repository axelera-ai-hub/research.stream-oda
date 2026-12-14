#!/bin/bash
# Downloads the Real-Time Visual Understanding archives of StreamingBench (public Hugging Face dataset
# mjuicem/StreamingBench, no token) into $STREAMODA_SB_DATA/zips and checks each against the sha256 that the
# dataset's own file listing gives. Resumable: run again to continue.
# usage: bash evaluation/streamingbench/download_sb.sh [sample range ...]      default: all ten ranges
# Then unpack: python3 -I evaluation/streamingbench/unpack_sb.py $STREAMODA_SB_DATA/videos $STREAMODA_SB_DATA/zips/*.zip
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$here/../../env.sh"
T=$STREAMODA_SB_DATA
mkdir -p "$T/zips" && cd "$T/zips" || exit 1
[[ -s $T/hf_listing.json ]] || curl -sS -m 120 "https://huggingface.co/api/datasets/mjuicem/StreamingBench/tree/main?recursive=false" > "$T/hf_listing.json" || { echo "listing failed"; exit 1; }
rc=0
[[ $# -ge 1 ]] || set -- 1-50 51-100 101-150 151-200 201-250 251-300 301-350 351-400 401-450 451-500
for r in "$@"; do
  name="Real-Time Visual Understanding_$r.zip"
  read -r want size < <(python3 -I - "$T/hf_listing.json" "$name" <<'PY'
import json, sys
for x in json.load(open(sys.argv[1])):
    if x["path"] == sys.argv[2]: print(x["lfs"]["oid"], x["lfs"]["size"])
PY
)
  [[ -n ${want:-} ]] || { echo "$name: not in the listing"; rc=1; continue; }
  if [[ -e "$name.ok" ]]; then echo "$name: already verified"; continue; fi
  echo "$(date -u +%FT%TZ) START $name ($size bytes)"
  url="https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/main/Real-Time%20Visual%20Understanding_$r.zip"
  for try in 1 2 3 4 5; do
    curl -sS -L -C - --retry 5 --retry-delay 20 -o "$name" "$url" && break
    echo "$(date -u +%FT%TZ) curl stopped (try $try), continuing"; sleep 30
  done
  have=$(stat -c %s "$name" 2>/dev/null || echo 0)
  [[ $have == "$size" ]] || { echo "$name: SIZE $have, expected $size"; rc=1; continue; }
  got=$(sha256sum "$name" | cut -d' ' -f1)
  if [[ $got == "$want" ]]; then echo "$got" > "$name.ok"; echo "$(date -u +%FT%TZ) VERIFIED $name $got"
  else echo "$name: SHA256 $got, expected $want"; rc=1; fi
done
echo "$(date -u +%FT%TZ) DOWNLOAD ENDED rc=$rc"
exit $rc
