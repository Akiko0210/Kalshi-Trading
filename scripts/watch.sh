#!/usr/bin/env bash
# Watch-along runner (Phase 2): perception + shadow gate in the background,
# one interleaved log stream you can glance at next to the game.
#
#   scripts/watch.sh --video screen --keypoints kp.json \
#       --team0 CRO --team1 POR --attack CRO=1,POR=-1 \
#       --tickers CRO=KXWC26-CRO,POR=KXWC26-POR
#
# --video: "screen" captures this Mac's display (watch the match in a
# browser window; needs Screen Recording permission for your terminal),
# a device index for a capture card/camera, or a file path.
# Make kp.json first by clicking landmarks:  dpbot keypoints --video screen
#
# detect runs always (no Kalshi keys needed). shadow starts too when
# KALSHI_KEY_ID + KALSHI_PRIVATE_KEY_PATH are set — gate verdicts only,
# never orders. Ctrl-C stops everything; shadow prints its opportunity
# summary on the way out. Full logs land in logs/<timestamp>/.

set -euo pipefail
cd "$(dirname "$0")/.."

VIDEO="" KEYPOINTS="" MODEL="yolov8n.pt" COCO="--coco"
TEAM0="" TEAM1="" ATTACK="" TICKERS="" CONFIG="" WARMUP=30 FLIP_AFTER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --video)      VIDEO="$2"; shift 2 ;;
    --keypoints)  KEYPOINTS="$2"; shift 2 ;;
    --model)      MODEL="$2"; COCO=""; shift 2 ;;   # custom model: real class ids
    --team0)      TEAM0="$2"; shift 2 ;;
    --team1)      TEAM1="$2"; shift 2 ;;
    --attack)     ATTACK="$2"; shift 2 ;;
    --tickers)    TICKERS="$2"; shift 2 ;;
    --config)     CONFIG="$2"; shift 2 ;;
    --warmup)     WARMUP="$2"; shift 2 ;;
    --flip-after) FLIP_AFTER="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done
for req in VIDEO KEYPOINTS TEAM0 TEAM1 ATTACK TICKERS; do
  [[ -n "${!req}" ]] || { echo "missing --$(echo "$req" | tr '[:upper:]' '[:lower:]')" >&2; exit 1; }
done

DIR="logs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$DIR"
DPBOT=".venv/bin/dpbot"
export PYTHONUNBUFFERED=1   # prints reach tee immediately, not on buffer flush

PIDS=()
cleanup() {
  trap - INT TERM
  # INT (not KILL) so shadow's finally-block prints its summary.
  for pid in "${PIDS[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
  echo
  echo "session logs: $DIR/"
  [[ -f "$DIR/market.jsonl" ]] && echo "next: $DPBOT latency --events $DIR/market.jsonl --video-goals <goal times file>"
}
trap cleanup INT TERM

DETECT_ARGS=(--video "$VIDEO" --keypoints "$KEYPOINTS" --model "$MODEL"
             --team0 "$TEAM0" --team1 "$TEAM1" --attack "$ATTACK"
             --tickers "$TICKERS" --out "$DIR/signals.jsonl"
             --warmup "$WARMUP" --realtime)
[[ -n "$COCO" ]] && DETECT_ARGS+=("$COCO")
[[ -n "$FLIP_AFTER" ]] && DETECT_ARGS+=(--flip-after "$FLIP_AFTER")

"$DPBOT" detect "${DETECT_ARGS[@]}" 2>&1 \
  | tee "$DIR/detect.log" | sed -u 's/^/[detect] /' &
PIDS+=($!)

if [[ -n "${KALSHI_KEY_ID:-}" && -n "${KALSHI_PRIVATE_KEY_PATH:-}" ]]; then
  # tickers arg for shadow = the market tickers (values of team=ticker pairs)
  MARKET_TICKERS=$(echo "$TICKERS" | tr ',' '\n' | cut -d= -f2 | paste -sd, -)
  SHADOW_ARGS=(--tickers "$MARKET_TICKERS" --signals "$DIR/signals.jsonl"
               --evlog "$DIR/evlog.shadow.jsonl" --record "$DIR/market.jsonl")
  CFG_ARGS=(); [[ -n "$CONFIG" ]] && CFG_ARGS=(--config "$CONFIG")
  "$DPBOT" "${CFG_ARGS[@]}" shadow "${SHADOW_ARGS[@]}" 2>&1 \
    | tee "$DIR/shadow.log" | sed -u 's/^/[shadow] /' &
  PIDS+=($!)
else
  echo "[watch] no KALSHI_KEY_ID/KALSHI_PRIVATE_KEY_PATH -> detect-only (no gate verdicts)"
fi

echo "[watch] running; logs -> $DIR/ ; ctrl-c to stop"
wait
cleanup
