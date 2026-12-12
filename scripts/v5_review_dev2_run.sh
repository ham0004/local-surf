#!/usr/bin/env bash
# Runs one reviewer over the six dev2 review batches (docs/v5/dev2_review.md). Usage: v5_review_dev2_run.sh gpt62|gemini_neon <gemini_dir>
# Skips a batch whose answer file already has at least 80 JSON lines; one retry per batch.
set -u
REV=$1
GDIR=${2:-}
OUT=/d/local-surf/runs/v5/review_dev2/$REV
mkdir -p "$OUT"
ask() {
  local b=$1 f=$OUT/batch_$1.jsonl
  local msg="Reviewer. Read collab/review_dev2/batch_$b.md and answer exactly as it asks: one JSON line per question, nothing else. Open the slide images where the figure decides. Read-only. Do not read any other file in collab/ or runs/."
  if [ "$REV" = gpt62 ]; then
    codex exec -s read-only -C 'd:\local-surf' -c model_reasoning_effort="xhigh" -o "$f" "$msg" > "$OUT/batch_$b.log" 2>&1
  else
    (cd "$GDIR" && /c/Users/USERAS/.gemini/bin/agy.exe --model gemini-4-neon-high --mode plan --sandbox \
      -p "Reviewer. Use only your file-reading tool: never run a terminal command, shell or script. Read batch_$b.md in this folder and answer exactly as it asks: one JSON line per question, nothing else. Open the slide images (paths relative to this folder) with the file-reading tool where the figure decides. Do not modify any file." \
      > "$f" 2> "$OUT/batch_$b.log")
  fi
}
for b in 1 2 3 4 5 6; do
  for try in 1 2; do
    n=$(cat "$OUT/batch_$b.jsonl" 2>/dev/null | grep -c '"qa_id"'); n=${n:-0}
    [ "$n" -ge 80 ] && break
    echo "$(date +%T) $REV batch $b try $try"
    ask "$b"
  done
  echo "$(date +%T) $REV batch $b lines $(grep -c '"qa_id"' "$OUT/batch_$b.jsonl" 2>/dev/null || echo 0)"
done
