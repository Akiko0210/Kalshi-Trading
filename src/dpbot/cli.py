"""dpbot CLI — the roadmap phases as subcommands (plan §8).

  record   Phase 0/2: log every WS tick for a set of tickers to JSONL
  detect   Phase 2:   video → DangerSignals JSONL (no Kalshi keys needed)
  shadow   Phase 2:   live data + signals → gate verdicts only, NO orders
  replay   Phase 1/3: run a recorded session through gate+engine+paper fills
  latency  Phase 2:   estimate video_lag from video goal times + recorded quotes
  paper    Phase 3:   live market data, paper fills, signals from a JSONL tap
  live     Phase 4:   real orders (demo by default; prod needs --prod + ack)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from dpbot.config import AppConfig, load_config


def _require_auth(cfg: AppConfig):
    from dpbot.market.auth import load_private_key

    if not cfg.market.key_id or not cfg.market.private_key_path:
        sys.exit("need market.key_id and market.private_key_path "
                 "(or KALSHI_KEY_ID / KALSHI_PRIVATE_KEY_PATH env vars)")
    return cfg.market.key_id, load_private_key(cfg.market.private_key_path)


async def _stream_market(cfg: AppConfig, tickers: list[str], on_event) -> None:
    from dpbot.market.ws import KalshiWS

    key_id, key = _require_auth(cfg)
    ws = KalshiWS(cfg.market.ws_url, key_id, key, tickers)
    async for msg in ws.events():
        await on_event(msg)


def cmd_record(args: argparse.Namespace) -> None:
    from dpbot.recording import SessionRecorder

    cfg = load_config(args.config)
    tickers = args.tickers.split(",")
    recorder = SessionRecorder(args.out)

    async def on_event(msg: dict) -> None:
        body = msg.get("msg", {})
        mtype = msg.get("type")
        ticker = body.get("market_ticker")
        if not ticker:
            return
        if mtype == "orderbook_snapshot":
            recorder.write({"type": "book_snapshot", "ticker": ticker,
                            "yes": body.get("yes") or [], "no": body.get("no") or []})
        elif mtype == "orderbook_delta":
            recorder.write({"type": "book_delta", "ticker": ticker,
                            "side": body["side"], "price": body["price"],
                            "delta": body["delta"]})
        elif mtype == "ticker":
            recorder.write({"type": "quote", "ticker": ticker,
                            "bid": body.get("yes_bid"), "ask": body.get("yes_ask")})
        elif mtype == "trade":
            recorder.write({"type": "trade", "ticker": ticker,
                            "price": body["yes_price"], "count": body["count"],
                            "taker_side": body.get("taker_side", "yes")},
                           ts=float(body.get("ts", time.time())))

    print(f"recording {tickers} -> {args.out} (ctrl-c to stop)")
    try:
        asyncio.run(_stream_market(cfg, tickers, on_event))
    except KeyboardInterrupt:
        pass
    finally:
        recorder.close()


def _parse_mapping(spec: str) -> dict[str, str]:
    """"CRO=KXWC26-CRO,POR=KXWC26-POR" -> {"CRO": "KXWC26-CRO", ...}"""
    out: dict[str, str] = {}
    for part in spec.split(","):
        key, _, value = part.partition("=")
        if not value:
            sys.exit(f"bad mapping entry {part!r}; expected KEY=VALUE")
        out[key.strip()] = value.strip()
    return out


def _open_video_source(spec: str, realtime: bool = False):
    """"screen" / "screen:1" → macOS screen capture; "0" → camera/capture
    device index; anything else → file path or stream URL."""
    from dpbot.video.frame_source import FFmpegScreenSource, OpenCVSource

    if spec == "screen" or spec.startswith("screen:"):
        idx = int(spec.split(":", 1)[1]) if ":" in spec else 0
        return FFmpegScreenSource(screen_index=idx)
    return OpenCVSource(int(spec) if spec.isdigit() else spec, realtime=realtime)


def cmd_keypoints(args: argparse.Namespace) -> None:
    """Interactive homography setup: click named pitch landmarks on a frame.

    Click the points in the order announced in the window banner; keys:
      u undo last click · r grab a fresh frame · s save JSON · q abort
    """
    try:
        import cv2
    except ImportError:
        sys.exit("keypoints needs the vision extra: uv pip install -e '.[vision]'")

    from dpbot.perception.homography import PITCH_KEYPOINTS

    names = [n.strip() for n in args.names.split(",")]
    unknown = [n for n in names if n not in PITCH_KEYPOINTS]
    if unknown:
        sys.exit(f"unknown pitch keypoints: {unknown}\nknown: {sorted(PITCH_KEYPOINTS)}")
    if len(names) < 4:
        sys.exit("need at least 4 keypoint names for a homography")

    source = _open_video_source(args.video)
    frames = source.frames()

    def grab() -> "object":
        for frame in frames:
            if frame.image is None:
                continue
            if args.seek and frame.video_ts < args.seek:
                continue
            return frame.image.copy()
        sys.exit("video source produced no frames")

    image = grab()
    points: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, *_unused: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(names):
            points.append((x, y))
            print(f"  {names[len(points) - 1]} = [{x}, {y}]")

    win = "dpbot keypoints — u undo · r new frame · s save · q abort"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    print(f"click, in order: {', '.join(names)}")

    while True:
        canvas = image.copy()
        for (x, y), name in zip(points, names):
            cv2.circle(canvas, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(canvas, name, (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        banner = ("all points placed — press s to save" if len(points) >= len(names)
                  else f"click: {names[len(points)]}  ({len(points)}/{len(names)})")
        cv2.putText(canvas, banner, (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and points:
            points.pop()
        elif key == ord("r"):
            image = grab()
        elif key == ord("s"):
            if len(points) < len(names):
                print(f"only {len(points)}/{len(names)} points placed")
                continue
            Path(args.out).write_text(json.dumps(
                {"image": {n: [int(x), int(y)] for n, (x, y) in zip(names, points)}},
                indent=2) + "\n")
            print(f"wrote {args.out}")
            break
        elif key == ord("q"):
            print("aborted, nothing written")
            break
    cv2.destroyAllWindows()
    source.close()


def cmd_detect(args: argparse.Namespace) -> None:
    """Phase 2 perception: video file/device → DangerSignal JSONL tap.

    Needs the vision extra but no Kalshi keys — the output tap is what
    ``shadow`` / ``paper`` / ``live`` tail on the trading side.
    """
    try:
        import cv2  # noqa: F401
        import ultralytics  # noqa: F401
    except ImportError:
        sys.exit("detect needs the vision extra: uv pip install -e '.[vision]'")

    from dpbot.perception.danger import DangerModel
    from dpbot.perception.detection import CLASS_BALL, CLASS_PLAYER, UltralyticsDetector
    from dpbot.perception.homography import ViewTransformer
    from dpbot.perception.pipeline import PerceptionPipeline, SignalEmitter
    from dpbot.perception.shotfilter import ShotFilter
    from dpbot.perception.statebuilder import (
        CropTeamAssigner, FrameStateBuilder, load_keypoints_file,
    )
    from dpbot.perception.teams import ColorKMeansTeamClassifier
    from dpbot.recording import SessionRecorder

    cfg = load_config(args.config)
    tickers = dict(cfg.market.ticker_by_team)
    if args.tickers:
        tickers.update(_parse_mapping(args.tickers))
    if not tickers:
        sys.exit("no team→ticker mapping: set market.ticker_by_team in the "
                 "config or pass --tickers CRO=KXWC26-CRO,...")
    attack = {t: int(d) for t, d in _parse_mapping(args.attack).items()}
    team_by_cluster = {0: args.team0, 1: args.team1}
    if args.swap_teams:
        team_by_cluster = {0: args.team1, 1: args.team0}

    class_map = None
    if args.coco:
        # Stock COCO-pretrained weights (e.g. yolov8n.pt): class 0 "person"
        # covers all players/GKs/refs (no split), class 32 "sports ball" is
        # the ball. No football-specific model needed for a smoke test.
        class_map = {0: CLASS_PLAYER, 32: CLASS_BALL}
    if args.class_map:
        class_map = {int(k): v for k, v in json.loads(args.class_map).items()}

    src, dst = load_keypoints_file(args.keypoints)
    source = _open_video_source(args.video, realtime=args.realtime)
    shot_filter = None if args.no_shot_filter else ShotFilter()
    builder = FrameStateBuilder(
        detector=UltralyticsDetector(args.model, class_map=class_map, conf=args.conf,
                                     ball_conf=args.ball_conf, imgsz=args.imgsz),
        team_assigner=CropTeamAssigner(ColorKMeansTeamClassifier(),
                                       warmup_frames=args.warmup),
        transformer=ViewTransformer(src, dst),
        team_by_cluster=team_by_cluster,
        attack_direction_by_team=attack,
        shot_filter=shot_filter,
    )
    pipeline = PerceptionPipeline(DangerModel(), None,
                                  SignalEmitter(ticker_by_team=tickers))
    recorder = SessionRecorder(args.out)
    flipped = False

    min_step = (1.0 / args.sample_fps) if args.sample_fps else 0.0
    next_ts = 0.0
    print(f"detect: {args.video} -> {args.out} (ctrl-c to stop)")
    try:
        for frame in source.frames():
            if frame.video_ts < next_ts:
                continue
            next_ts = frame.video_ts + min_step
            if args.flip_after is not None and not flipped \
                    and frame.video_ts >= args.flip_after:
                builder.flip_directions()
                flipped = True
            state = builder.process(frame)
            if state is None:
                continue
            sig = pipeline.process_state(state, now=frame.wall_ts)
            if sig is None:
                continue
            recorder.write({
                "type": "signal", "signal_id": sig.signal_id,
                "video_ts": sig.video_ts, "danger_score": sig.danger_score,
                "attacking_team": sig.attacking_team, "ticker": sig.ticker,
                "p_offside": sig.p_offside,
                "offside_confidence": sig.offside_confidence,
            }, ts=sig.ts)
            print(f"[{sig.video_ts:8.1f}s] {sig.attacking_team} "
                  f"danger={sig.danger_score:.2f} {sig.signal_id}")
    except KeyboardInterrupt:
        pass
    finally:
        recorder.close()
        source.close()
        if shot_filter is not None and shot_filter.drops:
            print(f"shot filter dropped: {shot_filter.drops}")


def cmd_shadow(args: argparse.Namespace) -> None:
    """Phase 2 go/no-go: gate verdicts on live signals, no orders."""
    from dpbot.evlog import EvLogger
    from dpbot.market.book import Orderbook
    from dpbot.market.history import MarketHistory
    from dpbot.market.ws import route_message
    from dpbot.models import DangerSignal
    from dpbot.recording import SessionRecorder
    from dpbot.shadow import ShadowGate

    cfg = load_config(args.config)
    tickers = args.tickers.split(",")
    evlog = EvLogger(args.evlog)
    books = {t: Orderbook(t) for t in tickers}
    histories = {t: MarketHistory() for t in tickers}
    shadow = ShadowGate(cfg.gate, histories, evlog, cfg.strategy.entry_threshold)
    recorder = SessionRecorder(args.record) if args.record else None

    async def on_event(msg: dict) -> None:
        route_message(msg, books, histories, time.time())
        if recorder is not None:
            body = msg.get("msg", {})
            ticker = body.get("market_ticker")
            if msg.get("type") == "ticker" and ticker:
                recorder.write({"type": "quote", "ticker": ticker,
                                "bid": body.get("yes_bid"), "ask": body.get("yes_ask")})
            elif msg.get("type") == "trade" and ticker:
                recorder.write({"type": "trade", "ticker": ticker,
                                "price": body["yes_price"], "count": body["count"],
                                "taker_side": body.get("taker_side", "yes")},
                               ts=float(body.get("ts", time.time())))

    async def tail_signals() -> None:
        path = Path(args.signals)
        pos = 0
        while True:
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    fh.seek(pos)
                    for line in fh:
                        pos = fh.tell()
                        if not line.strip():
                            continue
                        ev = json.loads(line)
                        if "signal_id" not in ev:
                            continue
                        now = time.time()
                        sig = DangerSignal(
                            signal_id=ev["signal_id"], ts=ev.get("ts", now),
                            video_ts=ev.get("video_ts", 0.0),
                            danger_score=float(ev["danger_score"]),
                            attacking_team=ev.get("attacking_team", ""),
                            ticker=ev.get("ticker", ""),
                            p_offside=ev.get("p_offside"),
                            offside_confidence=ev.get("offside_confidence", 0.0),
                        )
                        verdict = shadow.on_signal(sig, now)
                        if verdict is not None:
                            tag = "ALLOW" if verdict.allowed else \
                                f"skip({','.join(verdict.reasons)})"
                            print(f"[shadow] {sig.ticker} {sig.signal_id} "
                                  f"danger={sig.danger_score:.2f} -> {tag}")
            await asyncio.sleep(0.05)

    async def main() -> None:
        await asyncio.gather(_stream_market(cfg, tickers, on_event), tail_signals())

    print(f"shadow (NO orders) on {tickers}; signals <- {args.signals}; "
          f"ev-log -> {args.evlog} (ctrl-c to stop)")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        evlog.close()
        if recorder is not None:
            recorder.close()
        print(json.dumps(shadow.summary(), indent=2))


def cmd_replay(args: argparse.Namespace) -> None:
    from dpbot.replay import ReplayConfig, replay_session

    cfg = load_config(args.config)
    rcfg = ReplayConfig(strategy=cfg.strategy, gate=cfg.gate, fees=cfg.fees)
    report = replay_session(args.events, rcfg, evlog_path=args.evlog)
    print(json.dumps(report, indent=2))


def cmd_latency(args: argparse.Namespace) -> None:
    from dpbot.latency import detect_spikes, estimate_video_lag
    from dpbot.models import Quote
    from dpbot.recording import read_events

    events = read_events(args.events)
    quotes = [Quote(ts=e["ts"], bid=e.get("bid"), ask=e.get("ask"))
              for e in events if e.get("type") == "quote"]
    video_goals = [float(x) for x in Path(args.video_goals).read_text().split()]
    spikes = detect_spikes(quotes, jump_cents=args.jump)
    est = estimate_video_lag(video_goals, spikes)
    if est is None:
        sys.exit("no pairable goal/spike events found")
    print(json.dumps({
        "n_pairs": est.n_pairs, "median_s": est.median_s,
        "p10_s": est.p10_s, "p90_s": est.p90_s,
        "suggestion": f"set gate.video_lag_s ≈ {est.median_s:.1f} "
                      f"and margin to cover up to p90 ({est.p90_s:.1f}s)",
    }, indent=2))


def _run_engine_loop(cfg: AppConfig, tickers: list[str], live: bool, evlog_path: str,
                     signals_path: str | None) -> None:
    from dpbot.engine import Engine
    from dpbot.evlog import EvLogger, summarize
    from dpbot.execution.paper import PaperBroker
    from dpbot.market.book import Orderbook
    from dpbot.market.history import MarketHistory
    from dpbot.market.ws import route_message
    from dpbot.models import DangerSignal
    from dpbot.risk import RiskManager

    evlog = EvLogger(evlog_path)
    books = {t: Orderbook(t) for t in tickers}
    histories = {t: MarketHistory() for t in tickers}
    brokers: dict[str, object] = {}
    engines: dict[str, Engine] = {}

    if live:
        from dpbot.execution.kalshi_broker import KalshiBroker
        from dpbot.market.rest import KalshiREST

        key_id, key = _require_auth(cfg)
        rest = KalshiREST(cfg.market.base_url, key_id, key)
        for t in tickers:
            brokers[t] = KalshiBroker(rest)
    else:
        for t in tickers:
            brokers[t] = PaperBroker(books[t])

    for t in tickers:
        engines[t] = Engine(t, cfg.strategy, cfg.gate, histories[t], books[t],
                            brokers[t], RiskManager(cfg.risk), evlog, cfg.fees)

    async def tail_signals() -> None:
        """Follow a JSONL signal tap (written by the perception process)."""
        if signals_path is None:
            return
        path = Path(signals_path)
        pos = 0
        while True:
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    fh.seek(pos)
                    for line in fh:
                        pos = fh.tell()
                        if not line.strip():
                            continue
                        ev = json.loads(line)
                        engine = engines.get(ev.get("ticker", ""))
                        if engine is None:
                            continue
                        now = time.time()
                        sig = DangerSignal(
                            signal_id=ev["signal_id"], ts=ev.get("ts", now),
                            video_ts=ev.get("video_ts", 0.0),
                            danger_score=float(ev["danger_score"]),
                            attacking_team=ev.get("attacking_team", ""),
                            ticker=ev["ticker"], p_offside=ev.get("p_offside"),
                            offside_confidence=ev.get("offside_confidence", 0.0),
                        )
                        await engine.on_signal(sig, now)
            await asyncio.sleep(0.05)

    async def market_loop() -> None:
        async def on_event(msg: dict) -> None:
            now = time.time()
            if live and msg.get("type") == "fill":
                for b in brokers.values():
                    b.on_ws_fill(msg)  # type: ignore[attr-defined]
                return
            ticker = route_message(
                msg, books, histories, now,
                on_trade=(None if live else
                          lambda t, tr: brokers[t].on_trade(tr)),  # type: ignore[attr-defined]
            )
            if not live and ticker in brokers:
                brokers[ticker].on_book_update(now)  # type: ignore[attr-defined]
            if ticker in engines:
                await engines[ticker].on_time(now)

        await _stream_market(cfg, tickers, on_event)

    async def timer_loop() -> None:
        while True:
            now = time.time()
            for engine in engines.values():
                await engine.on_time(now)
            await asyncio.sleep(0.25)

    async def main() -> None:
        await asyncio.gather(market_loop(), timer_loop(), tail_signals())

    mode = "LIVE" if live else "paper"
    print(f"{mode} loop on {tickers}; ev-log -> {evlog_path} (ctrl-c to stop)")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        evlog.close()
        print(json.dumps(summarize(evlog.records), indent=2))


def cmd_paper(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    _run_engine_loop(cfg, args.tickers.split(","), live=False,
                     evlog_path=args.evlog, signals_path=args.signals)


def cmd_live(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.prod:
        if not args.i_accept_losses:
            sys.exit("production live trading requires --i-accept-losses "
                     "(plan Phase 4: demo first, tiny size, hard daily loss cap)")
    else:
        print("live mode against DEMO exchange (use --prod for production)")
    _run_engine_loop(cfg, args.tickers.split(","), live=True,
                     evlog_path=args.evlog, signals_path=args.signals)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="dpbot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to a TOML config")
    sub = p.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="record WS market data to JSONL")
    rec.add_argument("--tickers", required=True, help="comma-separated market tickers")
    rec.add_argument("--out", required=True)
    rec.set_defaults(func=cmd_record)

    kp = sub.add_parser("keypoints",
                        help="click pitch landmarks on a frame -> keypoints JSON")
    kp.add_argument("--video", required=True,
                    help='"screen" (watch a window on this Mac), device index, or file')
    kp.add_argument("--out", default="kp.json")
    kp.add_argument("--names", default="corner_bl,corner_br,corner_tr,corner_tl",
                    help="comma-separated PITCH_KEYPOINTS names, in click order — "
                         "pick 4+ landmarks actually visible from your camera angle")
    kp.add_argument("--seek", type=float, default=None,
                    help="for files: skip to this video_ts (s) before grabbing a frame")
    kp.set_defaults(func=cmd_keypoints)

    det = sub.add_parser("detect", help="video -> DangerSignal JSONL (no Kalshi keys)")
    det.add_argument("--video", required=True,
                     help='"screen" / "screen:N" (macOS screen capture), capture '
                          "device index, video file, or stream URL")
    det.add_argument("--keypoints", required=True,
                     help="JSON of image<->pitch correspondences (>=4 points)")
    det.add_argument("--model", required=True,
                     help="YOLO weights path (a stock model like yolov8n.pt works with --coco)")
    det.add_argument("--coco", action="store_true",
                     help="model uses stock COCO classes (person=player, sports ball=ball); "
                          "use this to smoke-test with an off-the-shelf model")
    det.add_argument("--class-map", default=None,
                     help='JSON {"0": "player", "32": "ball"} overriding class ids '
                          "for a custom-trained model")
    det.add_argument("--conf", type=float, default=0.3, help="detector confidence threshold")
    det.add_argument("--ball-conf", type=float, default=0.15,
                     help="lower confidence floor for the ball class only "
                          "(measured: lifts ball recall ~28%%->65%% with imgsz 1280)")
    det.add_argument("--imgsz", type=int, default=1280,
                     help="YOLO inference size; 1280 doubles tiny-ball recall vs 640 "
                          "at ~10 fps on Apple Silicon CPU")
    det.add_argument("--sample-fps", type=float, default=10.0,
                     help="process at most this many frames/s (0 = every frame)")
    det.add_argument("--team0", required=True, help="team code for kit cluster 0")
    det.add_argument("--team1", required=True, help="team code for kit cluster 1")
    det.add_argument("--attack", required=True,
                     help="attack directions, e.g. CRO=1,POR=-1 (+1 toward x=105m)")
    det.add_argument("--tickers", default=None,
                     help="team=ticker mapping; overrides config market.ticker_by_team")
    det.add_argument("--out", default="signals.jsonl", help="signal tap JSONL")
    det.add_argument("--swap-teams", action="store_true",
                     help="swap cluster->team if the k-means picked them reversed")
    det.add_argument("--warmup", type=int, default=30,
                     help="frames of kit-color warmup before signals start")
    det.add_argument("--flip-after", type=float, default=None,
                     help="video_ts (s) of half-time: flip attack directions")
    det.add_argument("--realtime", action="store_true",
                     help="pace file playback at native FPS")
    det.add_argument("--no-shot-filter", action="store_true",
                     help="process every frame, even replays/close-ups/cuts "
                          "(default: only frames that look like the wide pitch shot)")
    det.set_defaults(func=cmd_detect)

    sha = sub.add_parser("shadow", help="Phase 2: gate verdicts on live signals, NO orders")
    sha.add_argument("--tickers", required=True, help="comma-separated market tickers")
    sha.add_argument("--signals", required=True, help="JSONL signal tap to follow")
    sha.add_argument("--evlog", default="evlog.shadow.jsonl")
    sha.add_argument("--record", default=None,
                     help="also record quotes/trades here (for dpbot latency)")
    sha.set_defaults(func=cmd_shadow)

    rep = sub.add_parser("replay", help="replay a recorded session offline")
    rep.add_argument("--events", required=True)
    rep.add_argument("--evlog", default=None, help="write per-signal EV records here")
    rep.set_defaults(func=cmd_replay)

    lat = sub.add_parser("latency", help="estimate video_lag from goals + quotes")
    lat.add_argument("--events", required=True, help="recorded session JSONL")
    lat.add_argument("--video-goals", required=True,
                     help="file of video wall-clock goal timestamps, whitespace-separated")
    lat.add_argument("--jump", type=float, default=5.0, help="spike size in cents")
    lat.set_defaults(func=cmd_latency)

    pap = sub.add_parser("paper", help="live data, paper fills")
    pap.add_argument("--tickers", required=True)
    pap.add_argument("--signals", default=None, help="JSONL signal tap to follow")
    pap.add_argument("--evlog", default="evlog.paper.jsonl")
    pap.set_defaults(func=cmd_paper)

    liv = sub.add_parser("live", help="live trading (demo unless --prod)")
    liv.add_argument("--tickers", required=True)
    liv.add_argument("--signals", default=None)
    liv.add_argument("--evlog", default="evlog.live.jsonl")
    liv.add_argument("--prod", action="store_true")
    liv.add_argument("--i-accept-losses", action="store_true")
    liv.set_defaults(func=cmd_live)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
