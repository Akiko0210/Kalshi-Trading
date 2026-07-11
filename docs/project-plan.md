# Project Plan v3 — Dangerous-Possession Trading Bot (Kalshi, World Cup 2026)

> Detect a dangerous attacking possession from live video, and — while a thin, human-driven market is still stale — buy the attacking team with a resting take-profit that fills into the goal spike automatically. The offside read is a secondary signal, not the core.

---

## 0. Strategy in one page

**Core thesis.** On a thin Kalshi single-match market, most participants are humans watching a delayed broadcast. A fast automated system that recognizes a dangerous possession and acts before the human crowd re-prices has a genuine **speed/reaction edge**. This is a testable hypothesis, and the plan is built to prove or kill it with your own match data.

**Primary strategy — Back the dangerous possession, exit on the spike.**

1. **DETECT.** Vision flags a dangerous attacking possession (danger score above threshold), tagged with confidence and — if available — an offside read.
2. **GATE (load-bearing).** Before entering, verify the market has **not already reacted**. If the price already moved or a volume burst already hit within the last `video_lag` seconds, **skip** — we're late, there's nothing left.
3. **ENTER.** Buy the attacking team (`CRO to win`, or the most goal-sensitive instrument) at the stale price.
4. **RESTING EXIT (latency-immune).** The instant we're filled at entry price **X**, place a **resting sell limit at `X + TARGET_JUMP`**, where `TARGET_JUMP` is the expected goal-driven jump in win probability, **measured in percentage points and added to the price absolutely** (Kalshi price in cents ≈ implied win-prob %). Default `TARGET_JUMP = 6` pp → enter at 40¢, rest the sell at **46¢** (this is `X + $0.06`, **not** 6% of X). When the goal hits, the market jumps and the resting order fills automatically at exchange speed — no reaction needed, our video lag is irrelevant to this leg. See §1a for how to set and clamp `TARGET_JUMP`.
5. **FIZZLE EXIT.** If no goal and the attack dies, cancel the resting order and sell at market for a small loss + fees. We accept this cost.

**Why it profits on both onside and offside goals.** The resting take-profit fills into the *initial* goal spike, before any offside/VAR revert. So a disallowed goal still pays — we're out at `X + TARGET_JUMP` before the price craters back. A modest `TARGET_JUMP` (6 pp) sits well below the *full* jump a goal usually produces, so the resting order fills near-instantly as the price rockets through it — we deliberately capture a reliable slice rather than reach for the top. The only losing case is **no goal at all** (fizzle), which is small and bounded.

**Secondary strategy — Offside fade (complementary).** When the vision offside read is *highly* confident, the disallowal-revert is itself tradeable (buy the defending side on the dip, exit on revert). This is a different trade with a different trigger; keep it as an optional overlay, sized by offside confidence. Detailed in §6.

**The EV question (measure, don't assume):**
```
EV_per_signal ≈ P_goal · P_fill(TARGET_JUMP) · TARGET_JUMP  −  P_fizzle · (adverse_drift + fees + spread)
```
where `TARGET_JUMP = 6` pp (your profit target) and `P_fill` is the probability the resting sell actually fills at that level given book liquidity. Everything in the plan exists to (a) keep the entry stale enough that the goal spike clears `X + TARGET_JUMP`, and (b) log every term so you get the real number from real matches.

*(Not financial advice; at-risk capital. Your strategy, your call — the plan's job is to make it measurable.)*

---

## 1. The already-priced gate (now the most important component)

This single component decides whether every trade is +EV or a fee-bleeding coin flip. Design it carefully.

**Inputs:** live orderbook + trade prints (Kalshi WebSocket), your measured `video_lag`, the current vision signal timestamp.

**Entry is allowed only if ALL hold at signal time:**
- **No jump:** current mid ≈ baseline mid, where baseline = mid as of `now − W`, and `W = video_lag + margin`. (The real-world event you just saw on video happened ~`video_lag` ago; if the market were going to react to it, it would have started by now.)
- **No burst:** trade volume in the last `W` seconds is within normal range (no goal-sized print already went through).
- **Not already elevated:** current mid is not already high vs a longer lookback (means an earlier attack/goal is already priced).
- **Spread sane:** bid/ask spread is inside a max threshold (thin-market protection).

**Chase protection:** if mid moves more than `k` ticks between signal and fill attempt, abort the entry — do not chase.

**Tuning is the whole game.** Too loose → you buy tops that already moved (the losing side). Too tight → you never trade. Tune it offline on recorded market+video pairs (§7, Phase 2) against your measured latency, not by guessing.

---

## 1a. The profit target (`TARGET_JUMP`)

You take profit at a **fixed absolute jump in win probability**, not a percentage of the entry price.

- **Definition:** enter at price `X` cents → rest a sell at `X + TARGET_JUMP` cents. Default `TARGET_JUMP = 6` (i.e. +6 percentage points, `+$0.06`). Example: buy at 40¢, sell at 46¢; buy at 22¢, sell at 28¢.
- **Why fixed and modest:** a real goal usually moves win prob by *more* than 6 pp, so a 6 pp target sits below the full spike and the resting order fills reliably as price shoots past it. You're trading a smaller, near-certain-to-fill capture for not reaching the top. Raise it only if data shows spikes consistently overshoot and liquidity is there.
- **Ceiling clamp (required):** price caps near 99¢, so `X + TARGET_JUMP` must be clamped, and entries where there's no room are pointless. **Enforce an entry constraint:** only enter when `X + TARGET_JUMP ≤ CEILING` (e.g. `X ≤ 92¢` for a 6 pp target with margin). Backing a team already at 95¢ for a 6 pp jump is not a trade.
- **State-dependence (upgrade path):** a goal's true win-prob impact depends on scoreline and time remaining — an 88th-minute equalizer moves the market far more than a goal in a blowout. A flat 6 pp is a fine v1 default, but a small lookup/model of `goal → Δwin-prob(scoreline, minute)` lets you set `TARGET_JUMP` per situation: modest when the natural jump is small (so it still fills), larger when a big swing is near-certain (so you capture more). Add this once the flat version is validated.
- **Fee/spread floor:** `TARGET_JUMP` must clear `2 × $0.02` round-trip fee + spread with margin, or the capture is negative after costs. At 6 pp this is comfortable; if you ever lower it, re-check this floor.

---

## 2. What the vision system must produce

The center of gravity shifts from *precise offside geometry* to a **calibrated danger score**.

- **Dangerous-possession detector (primary output).** A per-moment `danger_score ∈ [0,1]`: attacker in possession/receiving in a threatening area, defenders beaten, clear path/shot developing. Build from player+ball positions in pitch coordinates (via homography) + simple tactical features (attacker beyond defensive line, distance to goal, numerical advantage). This replaces "is it exactly offside?" as the trade trigger.
- **Offside read (secondary output).** `P_offside` + confidence, for the fade overlay and for flagging goals likely to be disallowed. Precise-line accuracy is only needed for the secondary fade, so it no longer gates the primary trade.
- **Both must be calibrated.** A `danger_score` of 0.7 should mean ~70% of such moments lead to a goal within a few seconds, empirically. Calibrate on historical possessions → goal outcomes.

---

## 3. Timing (why the resting exit saves the strategy)

- `T+0`  ball played / dangerous possession begins (venue + live traders aware).
- `T+3`  goal scored → market jumps → **your resting limit fills automatically** (~exchange speed).
- `T+8`  your delayed video shows you the possession → too late to *enter* on the goal, but you already entered earlier when the market was stale, and your **exit already fired** without you.

**Entry** is the only latency-exposed leg, guarded by the gate. **Exit** (the profit leg) is a resting order and is latency-immune. **Cutting losses** on fizzles is latency-exposed but is the small-loss leg. Cutting `video_lag` (capture card off a low-latency feed) widens the stale-entry window and remains the highest-leverage infra investment.

---

## 4. Architecture

```
   VIDEO SOURCE                         KALSHI MARKET (WebSocket, ~100 ms)
 (capture card / stream / file)                 │ orderbook + ticker + trade
        │                                        │
        ▼                                        ▼
 ┌───────────────────────────┐        ┌────────────────────────────────┐
 │   PERCEPTION PIPELINE      │        │        MARKET LISTENER         │
 │  player/ball detection     │        │  already-priced GATE (§1)      │
 │  team classification       │        │  baseline/burst/spread checks  │
 │  pitch keypoints → homog.  │        │  market clock (latency est.)   │
 │  danger_score (primary)    │        └───────────────┬────────────────┘
 │  P_offside  (secondary)    │                        │
 └────────────┬──────────────┘                         │
              │ danger signal (delayed ~video_lag)      │ gate verdict + prices
              ▼                                         ▼
        ┌──────────────────────────────────────────────────────────┐
        │                  DECISION / SYNC LAYER                    │
        │  DETECT → GATE → ENTER → place RESTING TP → manage fizzle │
        │  size ∝ danger_score (+ offside overlay, §6)              │
        │  risk caps · kill switch · per-signal logging (§7)        │
        └───────────────────────────┬──────────────────────────────┘
                                     ▼
                    KALSHI EXECUTION (REST/FIX, RSA-PSS)
             market-buy entry + resting limit-sell TP + cancel/cut
```

---

## 5. Component priorities

| Component | Role | Accuracy | Speed | Notes |
|---|---|---|---|---|
| **Already-priced gate (§1)** | Makes entries +EV | **Highest** | **Highest** | Tune offline on recorded market+video. The whole edge lives here. |
| **Resting-TP execution** | Latency-immune profit leg | — | **Highest** | Place TP limit the instant entry fills; never rely on reacting to the spike. |
| **Latency estimator** | Sets gate window `W`; go/no-go | **Highest** | High | Correlate market spikes with your delayed video of the same goal. |
| **danger_score (calibrated)** | Trade trigger | **Highest** | High | Calibration > raw accuracy; drives sizing. |
| Camera calibration / homography | Positions for danger + offside | High | Med-high | Roboflow `ViewTransformer` → sportlight / TVCalib / PnLCalib. |
| Player detection | Backbone | High | High | `roboflow/sports` (YOLOv8/9/11, RF-DETR). |
| Team classification | Attacker vs defender | High | Med | SigLIP → UMAP → KMeans; handle GK. |
| P_offside (secondary) | Fade overlay + disallowal flag | Med-High | Med | Only the fade needs precise lines. |
| Ball detection | Feeds danger + kick-moment | Med (low-conf) | High | Small/fast/blurred. |
| Pose/limb keypoints | Offside body-part (fade only) | Med | Med | Players near the line only. |
| Video ingest | Frame stream + timestamps | Low | **High** | Source-agnostic `FrameSource`; low latency first. |

**Pay extra attention, in order:** (1) the gate, (2) resting-TP execution + latency estimator, (3) `danger_score` calibration, (4) homography.

---

## 6. Secondary: offside-fade overlay

When `P_offside` is high and a goal is scored (market spike), the disallowal-revert is tradeable on its own: buy the **defending** side on the dip, exit on revert, cut if it stands. Trade table for `POR to win` at $0.60, CRO attacking:

| Event | `POR to win` | Fade = buy POR on dip |
|---|---|---|
| CRO scores | ~$0.35 | buy POR $0.35 |
| Disallowed (offside) | ~$0.60 | **+$0.25** |
| Stands (onside) | ~$0.35 | cut (loss) |

Size by `P_offside − P_disallowal_implied_by_price`. Note this can conflict with the primary (which is long CRO via resting TP) — resolve by: if you already captured the primary spike via the resting TP, the fade is a fresh, separate decision on the residual. Keep them as distinct positions with separate risk budgets; don't let one silently hedge the other.

---

## 7. Kalshi integration

- **Data:** WS `wss://api.kalshi.com/trade-api/ws/v2` — `orderbook`, `ticker`, `trade`. Goal trigger for the fade + market clock + gate inputs.
- **REST:** `https://api.kalshi.com/trade-api/v2`; public data no auth.
- **Auth:** API key + **RSA-PSS (SHA-256)**; sign `timestamp + METHOD + path` (no query), timestamp in **ms**; WS signs `/trade-api/ws/v2`.
- **Orders:** market-buy entry + **resting limit-sell** TP; cancel-on-fizzle. REST or FIX 4.4 later. **Fee ≈ $0.02/contract** in every EV check.
- **Limits:** token-bucket, tiered; Basic ≈ 10 writes/s; bursty (idle→fire) fits you; backoff+jitter on `429`.
- **Test on `demo-api.kalshi.co`;** `Decimal` for prices.

---

## 8. Roadmap

**Phase 0 — Skeleton.** Source-agnostic `FrameSource` + timestamped session recorder; `roboflow/sports` detection on clips; WS listener logging every tick.

**Phase 1 — danger_score + gate (offline).** Build calibrated `danger_score`, homography, and the gate. Overlay danger + (optional) offside on video.
*Exit:* `danger_score` well-calibrated on historical possession→goal outcomes; gate replays cleanly on recorded market+video.

**Phase 2 — Live perception + latency + gate (no money).** Run live; measure `video_lag` from real goals; run the gate live and log how often it would have allowed a stale entry vs skipped.
*Exit:* stale-entry opportunities exist at a workable rate given your measured latency. **Real go/no-go.**

**Phase 3 — Paper trading.** Full DETECT→GATE→ENTER→resting-TP→fizzle loop against a realistic fill model (real orderbook, fees, spread, your latency, and **thin-market exit-liquidity modeling** — can the resting TP actually fill at size?). Log every term of the EV equation.
*Exit:* positive expectancy across many signals including boring fizzles; resting TP fills at acceptable size/slippage.

**Phase 4 — Live, tiny size.** Demo → production, minimum size, hard daily loss cap. Scale only if live ≈ paper.

---

## 9. Risks to measure (targets, not verdicts)

1. **Gate tuning** — too loose = buy tops; too tight = no trades. Tune on data.
2. **Thin-market exit liquidity** — the same staleness that gives cheap entry can mean the resting TP at `X + 6` won't fill at size, or the spread eats the 6 pp. **The number to watch in Phase 3** (this is the `P_fill` term in the EV equation).
3. **danger_score calibration** — miscalibration → wrong sizing → confident losses.
4. **Base rate of goals per dangerous possession** — most fizzle; wins must outweigh many small losses. Measure it.
5. **Latency of the entry leg** — resting exit is immune, entry is not; the gate is the guard. Lower `video_lag` = wider window.
6. **Self-impact in thin books** — your own order may be the "spike"; model market impact.
7. **Base-rate overfitting** — evaluate across many matches, not memorable disallowed goals.
8. **Compliance** — Kalshi is CFTC-regulated and permits automated trading; stay within terms.

---

## 10. Tech stack

Python 3.11+, CUDA GPU · `roboflow/sports` (YOLOv8/9/11, RF-DETR), `supervision`/ByteTrack · calibration: Roboflow `ViewTransformer` → `NikolasEnt/soccernet-calibration-sportlight` / TVCalib / PnLCalib (benchmark `ericsujw/KpSFR`) · pose (fade only): RTMPose/ViTPose or YOLO-pose · video: PyAV/ffmpeg, capture-card SDK (live), `yt-dlp` (offline) · trading: Kalshi REST+WS (RSA-PSS), `websockets`, `httpx`, `Decimal` · async loop, latency instrumentation, session recorder · reference: `Adit-jain/Soccer_Analysis`.

---

### Appendix — references consulted
- Roboflow `sports`: github.com/roboflow/sports · calibration: blog.roboflow.com/camera-calibration-sports-computer-vision/
- SoccerNet calibration winner: github.com/NikolasEnt/soccernet-calibration-sportlight · TVCalib (arXiv 2207.11709) · PnLCalib
- "Real Time Offside Detection using a Single Camera" (arXiv 2502.16030)
- Kalshi API docs: docs.kalshi.com (rate limits, WebSocket, RSA-PSS)
- Live-betting latency / courtsiding background (venue-scout vs broadcast timing)
