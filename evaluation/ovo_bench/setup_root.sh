#!/bin/bash
# Builds the folder layout the base evaluator expects (links only, nothing is copied) and the annotation shards.
# Run once: bash evaluation/ovo_bench/setup_root.sh
#   root/streamoadaptive2.0/evaluation/ovo_bench -> algorithm/inference of this repository
#   root/streamoadaptive2.0/output               -> $STREAMODA_WORK/ovo_bench/output
#   root/archive                                 -> $STREAMODA_OVO_ARCHIVE (holds OVO-Bench/data/chunked_videos)
#   root/scope.json, root/media_manifest.json    -> $STREAMODA_OVO_SCOPE, $STREAMODA_OVO_MANIFEST
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$here/../../env.sh"
X=$STREAMODA_WORK/ovo_bench
[[ -d $STREAMODA_OVO_ARCHIVE/OVO-Bench/data/chunked_videos ]] || { echo "no OVO-Bench/data/chunked_videos under $STREAMODA_OVO_ARCHIVE"; exit 2; }
[[ -s $STREAMODA_OVO_SCOPE && -s $STREAMODA_OVO_MANIFEST ]] || { echo "scope.json or the media manifest is missing"; exit 2; }
mkdir -p "$X/output" "$X/logs" "$X/results" "$STREAMODA_OVO_ROOT/streamoadaptive2.0/evaluation"
ln -sfn "$STREAMODA_REPO/algorithm/inference" "$STREAMODA_OVO_ROOT/streamoadaptive2.0/evaluation/ovo_bench"
ln -sfn "$X/output" "$STREAMODA_OVO_ROOT/streamoadaptive2.0/output"
ln -sfn "$STREAMODA_OVO_ARCHIVE" "$STREAMODA_OVO_ROOT/archive"
ln -sfn "$STREAMODA_OVO_SCOPE" "$STREAMODA_OVO_ROOT/scope.json"
ln -sfn "$STREAMODA_OVO_MANIFEST" "$STREAMODA_OVO_ROOT/media_manifest.json"
python3 -I "$here/make_shards.py" "$STREAMODA_OVO_SCOPE" "$X/shards" 8
ls -la "$STREAMODA_OVO_ROOT" "$STREAMODA_OVO_ROOT/streamoadaptive2.0" | grep -- '->'
