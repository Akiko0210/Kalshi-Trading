# dpbot — Dangerous-Possession Trading Bot (Kalshi, World Cup 2026)

Detect a dangerous attacking possession from live video and — while a
thin, human-driven Kalshi market is still stale — buy the attacking team
with a **resting take-profit** that fills into the goal spike
automatically. Implementation of the [project plan](docs/project-plan.md)
(v3).

**The loop:** DETECT → GATE → ENTER → resting TP → manage fizzle.

1. **DETECT** — perception emits a calibrated `danger_score` per possession
   ([perception/](src/dpbot/perception/)).
2. **GATE** (load-bearing) — verify the market has *not already reacted*
   within the last `video_lag + margin` seconds: no jump, no volume burst,
   not already elevated, sane spread ([gate.py](src/dpbot/gate.py)).
3. **ENTER** — IOC buy at the stale ask, chase-protected
   ([engine.py](src/dpbot/engine.py)).
4. **RESTING EXIT** — the instant the entry fills at `X`, rest a sell at
   `X + TARGET_JUMP` (default +6¢ ≈ +6 pp win probability, absolute, not
   relative). The goal spike fills it at exchange speed; our video lag is
   irrelevant to this leg. Pays on onside *and* disallowed goals — we're
   out before any VAR revert.
5. **FIZZLE EXIT** — attack dies → cancel the TP, cut at market, accept a
   small bounded loss.

Every skip/entry/exit logs every term of the EV equation
([evlog.py](src/dpbot/evlog.py)) — the strategy is a hypothesis to be
proven or killed with data.

## Layout

| Component (plan §) | Where |
|---|---|
| Already-priced gate (§1) | [src/dpbot/gate.py](src/dpbot/gate.py) |
| TARGET_JUMP, ceiling clamp, fee floor (§1a) | [src/dpbot/engine.py](src/dpbot/engine.py) |
| Danger score + calibration (§2) | [src/dpbot/perception/danger.py](src/dpbot/perception/danger.py) |
| Offside read, fade inputs (§2, §6) | [src/dpbot/perception/offside.py](src/dpbot/perception/offside.py) |
| Homography / pitch coords (§5) | [src/dpbot/perception/homography.py](src/dpbot/perception/homography.py) |
| Detection / team split (§5, optional deps) | [src/dpbot/perception/detection.py](src/dpbot/perception/detection.py), [teams.py](src/dpbot/perception/teams.py) |
| Signal lifecycle | [src/dpbot/perception/pipeline.py](src/dpbot/perception/pipeline.py) |
| Frame → PitchState glue (Phase 2) | [src/dpbot/perception/statebuilder.py](src/dpbot/perception/statebuilder.py) |
| Shadow gate — verdicts only, no orders (Phase 2) | [src/dpbot/shadow.py](src/dpbot/shadow.py) |
| Video ingest (§Phase 0) | [src/dpbot/video/frame_source.py](src/dpbot/video/frame_source.py) |
| Orderbook / history (WS state) | [src/dpbot/market/book.py](src/dpbot/market/book.py), [history.py](src/dpbot/market/history.py) |
| Kalshi WS + REST + RSA-PSS auth (§7) | [src/dpbot/market/](src/dpbot/market/) |
| Decision engine / kill switch (§4) | [src/dpbot/engine.py](src/dpbot/engine.py) |
| Paper broker w/ queue + thin-book fills (Phase 3) | [src/dpbot/execution/paper.py](src/dpbot/execution/paper.py) |
| Live broker (Phase 4) | [src/dpbot/execution/kalshi_broker.py](src/dpbot/execution/kalshi_broker.py) |
| Latency estimator (§5) | [src/dpbot/latency.py](src/dpbot/latency.py) |
| Session recorder / replay (Phases 0–3) | [src/dpbot/recording.py](src/dpbot/recording.py), [replay.py](src/dpbot/replay.py) |
| Risk caps & sizing (§4) | [src/dpbot/risk.py](src/dpbot/risk.py) |

## Broadcast-feed reality (measured on real World Cup footage)

The perception defaults were tuned against three full-match broadcast
rips (1080p30, 2014/2018 World Cups), not guessed:

- **Shot filter** ([shotfilter.py](src/dpbot/perception/shotfilter.py)):
  broadcast feeds cut ~8×/min between wide play, replays, close-ups and
  crowd shots. Only the wide tactical shot is usable — everything else is
  dropped (grass-ratio, hard-cut cooldown, player-scale checks). Measured
  separation is clean: pans move the frame histogram ~0.02–0.08 vs 0.9+
  for real cuts; wide-shot players are ~12% of frame height vs 50%+ in
  close-ups.
- **Ball recall**: a stock `yolov8n.pt` at default 640px finds the ball in
  only 28% of wide frames; at `--imgsz 1280 --ball-conf 0.15` (the
  defaults) it's 65%, running ~10 fps on Apple-Silicon CPU — real-time for
  the screen-capture source. The state builder coasts through short ball
  dropouts (`ball_memory_s`).
- **Team k-means** ([teams.py](src/dpbot/perception/teams.py)): cleanly
  separates distinct kits (tested white vs dark) from torso color alone.
- **Homography drift is the known open gap**: the broadcast camera pans
  and zooms continuously, so a single calibrated homography is only valid
  near the calibrated framing. Per-frame calibration (TVCalib/PnLCalib,
  plan §5) is the planned fix; until then `detect` quality degrades
  gracefully via the shot filter rather than emitting garbage.

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[dev]'          # trading core (no GPU deps)
uv pip install -e '.[vision]'       # + OpenCV/ultralytics for perception
pytest
```

Auth: create an API key on Kalshi, save the RSA private key PEM, then set
`KALSHI_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH` (or put them in the config).
**Use the demo exchange (`demo-api.kalshi.co`, the default) until Phase 4.**

## Roadmap workflow (plan §8)

```bash
# Phase 0/2 — record every tick for the matches you care about
dpbot record --tickers KXWC26-CRO --out data/match1.jsonl

# Phase 2 — perception on live/recorded video → signal tap (no Kalshi keys)
dpbot detect --video match.mp4 --keypoints kp.json --model yolo-football.pt \
  --team0 CRO --team1 POR --attack CRO=1,POR=-1 \
  --tickers CRO=KXWC26-CRO,POR=KXWC26-POR --out signals.jsonl
#   kp.json: {"image": {"corner_bl": [x,y], ...}} or explicit image/pitch arrays
#   --flip-after <s> flips attack directions at half-time; --swap-teams if the
#   kit clusters came out reversed; capture card = --video <device index>

# Phase 2 — shadow the gate on live data + signals: verdicts only, NO orders.
# Prints opportunity_rate = fraction of dangerous possessions with a stale
# entry available — the go/no-go number.
dpbot --config configs/default.toml shadow --tickers KXWC26-CRO \
  --signals signals.jsonl --record data/match1.jsonl

# Phase 2 — measure video_lag from real goals (then set gate.video_lag_s)
dpbot latency --events data/match1.jsonl --video-goals data/match1.goals.txt

# Phase 1/3 — tune the gate + measure EV offline
dpbot --config configs/default.toml replay --events data/match1.jsonl --evlog ev.jsonl

# Phase 3 — live data, paper fills; signals tail a JSONL tap from perception
dpbot --config configs/default.toml paper --tickers KXWC26-CRO --signals signals.jsonl

# Phase 4 — demo exchange first; production needs --prod --i-accept-losses
dpbot --config configs/default.toml live --tickers KXWC26-CRO --signals signals.jsonl
```

### Watch-along mode

Watch the match in a browser window on this Mac; dpbot reads the screen —
no capture card needed. One-time per camera angle, click 4+ visible pitch
landmarks to calibrate the homography:

```bash
dpbot keypoints --video screen --out kp.json \
  --names box_right_bottom,box_right_top,corner_br,corner_tr
```

then run the watch-along (glance at this terminal during the game):

```bash
scripts/watch.sh --video screen --keypoints kp.json \
  --team0 CRO --team1 POR --attack CRO=1,POR=-1 \
  --tickers CRO=KXWC26-CRO,POR=KXWC26-POR
```

`--video` takes `screen` / `screen:N` (macOS screen capture — grant your
terminal Screen Recording permission), a capture-card/camera device
index, or a file path (paced at native FPS). The script runs `detect` in
the background and, when `KALSHI_KEY_ID`/`KALSHI_PRIVATE_KEY_PATH` are
set, `shadow` alongside it — `[detect]`/`[shadow]`-prefixed lines
interleaved on one terminal, full logs plus the signal tap, gate ev-log,
and a market recording under `logs/<timestamp>/`. Ctrl-C stops both;
shadow prints its opportunity summary, and the market recording feeds
`dpbot latency` afterwards. Without keys it degrades to detect-only.
Uses stock `yolov8n.pt` + `--coco` classes unless you pass `--model`
(then real football class ids are assumed).

**Broadcast-feed assumption:** the homography is calibrated for the wide
tactical camera. A shot filter ([shotfilter.py](src/dpbot/perception/shotfilter.py))
drops replays, close-ups, crowd/studio shots and post-cut frames so they
emit nothing instead of garbage (`--no-shot-filter` disables). It does
NOT correct for the wide camera's own pan/zoom — pitch coordinates
degrade as the framing drifts from the calibrated one; recalibrate with
`dpbot keypoints` if it changes a lot. Per-frame auto-calibration
(TVCalib/PnLCalib, plan §5) is the proper fix, not yet wired.

Phase gates from the plan: don't go live until (Phase 2) stale-entry
opportunities exist at a workable rate for your measured latency, and
(Phase 3) expectancy is positive across many signals *including boring
fizzles* with realistic TP fill rates.

## Status

- [x] Phase 0 skeleton: frame source, session recorder, WS listener, tests
- [x] Phase 1 core: danger score + calibration, homography, gate, offline replay
- [ ] Phase 1 exit: calibrate `danger_score` on real possession→goal data
- [x] Phase 2 tooling: `detect` (video → signals, keyless), `shadow` (gate
      verdicts, no orders), `latency` (video_lag from real goals)
- [ ] Phase 2 exit: run it on real matches — stale-entry `opportunity_rate`
      workable at measured `video_lag` → go/no-go
- [ ] Phase 3: paper trading EV positive at realistic fill rates
- [ ] Phase 4: demo → live, tiny size, hard daily loss cap
- [ ] Secondary offside-fade overlay (§6) — inputs exist (`p_offside`),
      separate trade/risk budget not yet wired

Not financial advice; at-risk capital. Kalshi is CFTC-regulated and
permits automated trading — stay within its terms (plan §9.8).
