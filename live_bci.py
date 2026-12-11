"""Live counting decoder:  EmotivPRO LSL  ->  model  ->  p(count) on the LSL stream BCI_CountP
(--publish-p, read by bci_home/bci_home.py).  Without --publish-p it drives an LED/lamp through
Node-RED on localhost:1881 (an earlier stage of the project; it prints if Node-RED is not running).

  free run (LED follows your counting):
    python live_bci.py

  scored validation (cued trials, prints accuracy at the end):
    ...  --validate 20

  In validation (follow mode) the lamp may not switch ON during the first `lock_s` seconds of
  each trial (LED profile, or --lock).  lamp_fix_sim.py on the 23 Sep live test: a 3 s lock cut
  REST trials that lit from 9 to 6 of 15, without slowing real switches or changing the score.

  continuous test (alternating NEUTRAL / COUNT blocks of random length, lamp follows the brain
  the whole time - no lock, no reset at a switch - scored at the end):
    ...  --continuous 5 --block-s 15,25

The model is the one validated offline: 6-14 Hz, 3 s window, Riemannian
tangent space + LDA, trained within subject.
"""
import argparse, os, random, socket, sys, time, csv, datetime
import numpy as np
import joblib
sys.path.insert(0, HERE_BOOT := os.path.dirname(os.path.abspath(__file__)))
from bci_common import TraceNorm   # noqa: F401  (needed to unpickle the model)
from scipy.signal import butter, filtfilt
from pylsl import StreamInlet, resolve_streams, StreamInfo, StreamOutlet

HERE = os.path.dirname(os.path.abspath(__file__))
WIN_S = 2.5          # analysis window, matches training
STEP_S = 0.5         # a new decision this often
MARGIN_S = 0.25      # skip the filter edge at the end of the buffer
BUF_S = 6.0


class Led:
    """ON/OFF to Node-RED over TCP; falls back to printing if it is not running."""
    def __init__(self, host="127.0.0.1", port=1881):
        self.addr = (host, port); self.state = None; self.ok = True; self.retry_at = 0.0
    def set(self, on):
        if on == self.state:
            return
        self.state = on
        if time.time() < self.retry_at:        # link was down: don't stall the decoder retrying every switch
            return
        msg = "ON" if on else "OFF"
        try:
            s = socket.create_connection(self.addr, timeout=0.3)
            s.sendall((msg + "\n").encode()); s.close()
            if not self.ok:
                print("  [LED link back]")
            self.ok = True
        except OSError as e:
            if self.ok:
                print(f"  [LED link down: {e} - decisions still printed, retrying every 5 s]")
            self.ok = False; self.retry_at = time.time() + 5.0


class Decider:
    """Turns a stream of probabilities into a steady ON/OFF state.

    Constraints, all of which must be satisfied before the LED moves:
      * p must cross a HIGH threshold to switch on, and a LOW one to switch off
        (a dead zone in between, so borderline windows change nothing)
      * that must hold for several consecutive windows
      * once switched, the state is locked for a minimum time
      * and a refractory gap is enforced between any two switches
    """
    def __init__(self, p_on=0.65, p_off=0.35, hold_on=4, hold_off=4,
                 min_on=3.0, min_off=2.0, refractory=1.5):
        self.p_on, self.p_off = p_on, p_off
        self.hold_on, self.hold_off = hold_on, hold_off
        self.min_on, self.min_off, self.refractory = min_on, min_off, refractory
        self.state = False
        self.run_hi = self.run_lo = 0
        self.t_switch = 0.0

    def update(self, p, now=None):
        now = time.time() if now is None else now
        self.run_hi = self.run_hi + 1 if p >= self.p_on else 0
        self.run_lo = self.run_lo + 1 if p <= self.p_off else 0
        held = now - self.t_switch
        if held < self.refractory:
            return self.state
        if not self.state and self.run_hi >= self.hold_on and held >= self.min_off:
            self.state = True; self.t_switch = now; self.run_hi = self.run_lo = 0
        elif self.state and self.run_lo >= self.hold_off and held >= self.min_on:
            self.state = False; self.t_switch = now; self.run_hi = self.run_lo = 0
        return self.state

    def reset(self):
        self.state = False; self.run_hi = self.run_lo = 0; self.t_switch = 0.0


class Toggle:
    """Brain switch: sustained confident counting flips the light; rest never changes it.

      fire     smoothed p >= conf for `dwell` consecutive windows, while armed
      lockout  after firing, ignore everything for `lockout` seconds
      re-arm   then smoothed p must fall to <= rearm_thr for `rearm_n` windows before it can fire again
    Same logic as events() in toggle_sim_s01.py, where these settings were chosen.
    """
    def __init__(self, conf=0.9, dwell=2, lockout=5.0, rearm_thr=0.3, rearm_n=4):
        self.conf, self.dwell, self.lockout = conf, dwell, lockout
        self.rearm_thr, self.rearm_n = rearm_thr, rearm_n
        self.light = False
        self.rearm()

    def rearm(self):
        self.armed, self.hi, self.lo, self.locked_until = True, 0, 0, -1e18

    def update(self, p, now=None):
        """returns True when the switch fires (the light has just flipped)"""
        now = time.time() if now is None else now
        if now < self.locked_until:
            self.hi = self.lo = 0; return False
        if not self.armed:
            self.lo = self.lo + 1 if p <= self.rearm_thr else 0
            if self.lo >= self.rearm_n:
                self.armed, self.lo = True, 0
            return False
        self.hi = self.hi + 1 if p >= self.conf else 0
        if self.hi >= self.dwell:
            self.light = not self.light
            self.armed, self.hi, self.locked_until = False, 0, now + self.lockout
            return True
        return False

    def status(self):
        return "locked" if time.time() < self.locked_until else ("armed" if self.armed else "waiting for rest")


class Sustain:
    """Brain switch: k of the last n windows at or above conf flips the light, on or off.

    Counting the high windows in a sliding span, instead of demanding them back to back, is what
    separates intent from noise here: on 2026-10-26 the rest baseline never got past 6 of 24 in
    4.2 min, while deliberate counting reached 10.  A consecutive rule cannot use that gap - a
    single dipped window restarts it, which lost 2 of 3 real attempts.
    Same interface as Toggle so the run loop does not change.
    """
    def __init__(self, conf=0.90, k=8, n=24, lockout=12.0, conf_off=None, k_off=None):
        self.conf, self.k, self.n, self.lockout = conf, k, n, lockout
        self.conf_off, self.k_off = conf_off, k_off      # None: counting flips it both ways
        self.light = False
        self.hits = []                       # 1/0 for the last n windows
        self.locked_until = -1e18
        self.dwell = k                       # for the status line

    def rearm(self):
        self.hits = []

    def _target(self):
        """(threshold, count, 'above'/'below') for the flip we are currently waiting for"""
        if self.light and self.conf_off is not None:
            return self.conf_off, self.k_off, "below"
        return self.conf, self.k, "above"

    def update(self, p, now=None):
        """returns True each time the light flips"""
        now = time.time() if now is None else now
        if now < self.locked_until:          # a strong signal reaches k in ~4 s, so hold the
            self.hits = []                   # state for `lockout` s or it flips over and over
            return False
        thr, need, sense = self._target()
        hit = p <= thr if sense == "below" else p >= thr
        self.hits.append(1 if hit else 0)
        self.hits = self.hits[-self.n:]
        if sum(self.hits) >= need:
            self.light = not self.light
            self.hits = []                   # the next flip needs a fresh k of n
            self.locked_until = now + self.lockout
            return True
        return False

    def score(self):
        return sum(self.hits)

    def status(self):
        left = self.locked_until - time.time()
        if left > 0:
            return f"held {left:4.1f}s"
        thr, need, sense = self._target()
        arrow = "<=" if sense == "below" else ">="
        return (f"{self.score()}/{need} windows {arrow} {thr:.2f}  "
                f"to switch {'OFF' if self.light else 'ON'}")


def open_stream():
    print("looking for the EmotivPRO LSL stream ...")
    streams = [s for s in resolve_streams(wait_time=5.0) if s.type() == "EEG"]
    if not streams:
        sys.exit("No EEG LSL stream. In EmotivPRO: enable the LSL outlet, EEG only, cf_float32.")
    inlet = StreamInlet(streams[0], max_buflen=30)
    info = inlet.info()
    labels, ch = [], info.desc().child("channels").child("channel")
    for _ in range(info.channel_count()):
        labels.append(ch.child_value("label")); ch = ch.next_sibling()
    print(f"  {info.name()}  {info.channel_count()} ch @ {info.nominal_srate():.0f} Hz")
    return inlet, labels, float(info.nominal_srate())


def continuous_score(rows, score_from):
    """Lamp vs instruction in a continuous test.  rows: (t, block, cue, t_in_block, p, bar, lamp)."""
    if not rows:
        print("  nothing recorded"); return
    from scipy.stats import binomtest
    blk = np.array([r[1] for r in rows]); tib = np.array([r[3] for r in rows])
    p = np.array([r[4] for r in rows]); lamp = np.array([r[6] for r in rows])
    want = np.array([r[2] == "COUNT" for r in rows])
    print("=" * 60)
    print(f"  lamp matched the instruction {np.mean(lamp == want) * 100:.1f}% of the time "
          f"({np.mean((lamp == want)[tib >= 6]) * 100:.1f}% from 6 s after each switch)")
    delay = {"COUNT": [], "NEUTRAL": []}; missed = {"COUNT": 0, "NEUTRAL": 0}; already = {"COUNT": 0, "NEUTRAL": 0}
    wrong_way, hits, n_b = 0, 0, 0
    for k in sorted(set(blk.tolist())):
        sel = np.where(blk == k)[0]; cue = rows[sel[0]][2]; target = cue == "COUNT"
        L, tt = lamp[sel], tib[sel]
        first = np.where(L == target)[0]
        if k > 0:                                    # a real switch (the first block has none)
            if L[0] == target:                       # lamp was already right when the instruction came
                already[cue] += 1
            elif len(first):
                delay[cue].append(tt[first[0]])
            else:
                missed[cue] += 1
        if len(first):                               # the lamp leaving the right state again inside the block
            after = L[first[0]:]
            wrong_way += int(np.sum(after[:-1] & ~after[1:])) if target else int(np.sum(~after[:-1] & after[1:]))
        sc = sel[tib[sel] >= score_from]
        if len(sc):
            n_b += 1; hits += int((p[sc].mean() >= 0.5) == target)
    for cue, word in (("COUNT", "ON"), ("NEUTRAL", "OFF")):
        d = delay[cue]
        n_sw = len(d) + missed[cue] + already[cue]
        print(f"  switch to {cue:7s} ({n_sw} blocks): lamp {word:3s} after " +
              (f"median {np.median(d):.1f} s (range {min(d):.1f}-{max(d):.1f} s)" if d else "-") +
              f"; already {word} at the switch {already[cue]}; never {missed[cue]}")
    print(f"  lamp left the right state again inside a block: {wrong_way} times")
    if n_b:
        pv = binomtest(hits, n_b, 0.5, alternative="greater").pvalue
        print(f"  blocks decoded right (mean p from {score_from:g} s after the switch): {hits}/{n_b} = "
              f"{hits / n_b * 100:.1f}%   p={pv:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S01", help="whose model to run")
    ap.add_argument("--model", default=None)
    ap.add_argument("--validate", type=int, default=0, metavar="N", help="run N scored trials")
    ap.add_argument("--task-s", type=float, default=10.0, help="seconds per validation trial")
    ap.add_argument("--score-from", type=float, default=None,
                    help="ignore the first seconds after the cue, as in training")
    ap.add_argument("--p-on", type=float, default=0.40, help="probability needed to switch ON")
    ap.add_argument("--p-off", type=float, default=0.25, help="probability needed to switch OFF")
    ap.add_argument("--hold", type=int, default=2, help="consecutive windows needed to switch ON")
    ap.add_argument("--hold-off", type=int, default=4, help="consecutive windows needed to switch OFF")
    ap.add_argument("--min-on", type=float, default=3.0, help="seconds the LED must stay ON")
    ap.add_argument("--min-off", type=float, default=2.0, help="seconds the LED must stay OFF")
    ap.add_argument("--auto-threshold", type=float, default=0.0, metavar="SEC",
                    help="watch SEC seconds of rest first, then set the thresholds from "
                         "that baseline (ON = 80th percentile, OFF = 50th)")
    ap.add_argument("--auto-pct", type=float, default=80.0,
                    help="percentile of the rest baseline used as the ON threshold")
    ap.add_argument("--refractory", type=float, default=1.0, help="seconds between any two switches")
    ap.add_argument("--minutes", type=float, default=10.0, help="free-run duration")
    ap.add_argument("--smooth", type=int, default=1, help="average p(count) over this many windows before switching")
    ap.add_argument("--profile", default=None,
                    help="LED settings file; default led_profile_<subject>.json if it exists (from led_tune_s01.py)")
    ap.add_argument("--no-profile", action="store_true", help="ignore the LED settings file")
    ap.add_argument("--lock", type=float, default=None,
                    help="validation, follow mode: the lamp may not switch ON during the first LOCK s of each "
                         "trial (default: lock_s from the LED profile, else 0)")
    ap.add_argument("--continuous", type=float, default=0.0, metavar="MIN",
                    help="continuous test: alternating NEUTRAL / COUNT blocks for about MIN minutes; the lamp "
                         "follows the brain the whole time (no lock, no reset at a switch); scored at the end")
    ap.add_argument("--block-s", default="15,25", help="continuous test: random block length range in s, 'lo,hi'")
    ap.add_argument("--log", default=None, help="free run: write every decision to this CSV")
    ap.add_argument("--publish-p", action="store_true",
                    help="free run: publish every (smoothed) p(count) on the LSL stream BCI_CountP for the "
                         "scanning app (scanning_app/bci_home); the lamp is NOT driven")
    ap.add_argument("--mode", choices=("follow", "toggle"), default="follow",
                    help="follow: light ON while counting, OFF at rest.  toggle: sustained counting flips the light")
    ap.add_argument("--toggle-profile", default=None,
                    help="toggle settings; default toggle_profile_<subject>.json if it exists")
    args = ap.parse_args()

    prof_path = args.profile or os.path.join(HERE, f"led_profile_{args.subject}.json")
    if not args.no_profile and os.path.exists(prof_path):
        import json
        prof = json.load(open(prof_path))
        args.smooth, args.p_on, args.p_off = int(prof["smooth"]), prof["p_on"], prof["p_off"]
        args.hold = args.hold_off = int(prof["hold"])
        args.min_on, args.min_off, args.refractory = prof["min_on"], prof["min_off"], 0.0
        if args.lock is None:
            args.lock = float(prof.get("lock_s", 0.0))
        print(f"LED profile {os.path.basename(prof_path)}: smooth {args.smooth} windows, ON >= {args.p_on}, "
              f"OFF <= {args.p_off}, {args.hold} windows to switch, min ON {args.min_on:g} s / OFF {args.min_off:g} s"
              + (f", lamp locked for the first {args.lock:g} s of each validation trial" if args.lock else ""))
    if args.lock is None:
        args.lock = 0.0

    args.model = args.model or os.path.join(HERE, f"live_model_{args.subject}.joblib")
    m = joblib.load(args.model)
    model, chans = m["model"], m["channels"]
    exp = m.get("expected_acc", float("nan"))
    exp_txt = f"expected ~{exp*100:.0f}%" if exp == exp else "single-run calibration"
    print(f"model: subject {m.get('subject', '?')}, trained {m['trained']} on {m['n_trials']} trials, "
          f"{exp_txt}  ({'scale-free' if m['normalize'] else 'raw'}"
          f"{', ' + m['preset'] if m.get('preset') else ''})")

    inlet, labels, fs = open_stream()
    idx = []
    for c in chans:
        hits = [i for i, l in enumerate(labels) if l.upper().replace("EEG.", "") == c.upper()]
        if not hits:
            sys.exit(f"channel {c} not in the LSL stream: {labels}")
        idx.append(hits[0])
    lo, hi = m.get("band", (4.0, 30.0))          # always filter live data exactly as the model was trained
    win_s = float(m.get("window_s", WIN_S))
    if args.score_from is None:
        args.score_from = float(m.get("tmin", 3.75))
    print(f"  band {lo:g}-{hi:g} Hz, window {win_s:g} s, scored from {args.score_from:g} s after the cue")
    b, a = butter(5, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    nbuf, nwin, nmar = int(BUF_S * fs), int(win_s * fs), int(MARGIN_S * fs)
    buf = np.zeros((len(chans), nbuf))
    filled = 0
    led = Led()
    p_out = None
    if args.publish_p:
        class _NoLed:                      # the scanning app decides; never touch the real lamp
            state = None
            def set(self, on):
                pass
        led = _NoLed()
        p_out = StreamOutlet(StreamInfo("BCI_CountP", "BCI_P", 1, 0, "float32", f"bci_countp_{args.subject}"))
        print("publishing p(count) on LSL stream BCI_CountP (lamp disabled)")
    dec = Decider(p_on=args.p_on, p_off=args.p_off, hold_on=args.hold, hold_off=args.hold_off,
                  min_on=args.min_on, min_off=args.min_off, refractory=args.refractory)
    tog = None
    if args.mode == "toggle":
        import json
        tp = args.toggle_profile or os.path.join(HERE, f"toggle_profile_{args.subject}.json")
        tprof = json.load(open(tp)) if os.path.exists(tp) else dict(smooth=3, conf=0.9, dwell=2, lockout=5.0,
                                                                    rearm_thr=0.3, rearm_n=4)
        args.smooth = int(tprof["smooth"])
        if "k" in tprof:                     # one-shot k-of-n switch instead of the toggle
            tog = Sustain(conf=tprof["conf"], k=int(tprof["k"]), n=int(tprof["n"]),
                          lockout=float(tprof.get("lockout", 12.0)),
                          conf_off=tprof.get("conf_off"), k_off=tprof.get("k_off"))
        else:
            tog = Toggle(conf=tprof["conf"], dwell=int(tprof["dwell"]), lockout=tprof["lockout"],
                         rearm_thr=tprof["rearm_thr"], rearm_n=int(tprof["rearm_n"]))
        # In --validate, the first decisions of a trial still look at the 'get ready' gap and the
        # end of the previous trial.  Keep the switch disarmed until the window lies wholly inside
        # the current trial: toggle_sim showed 17 of the REST misfires fell in that stretch
        # (70.0 % -> 75.0 % with blanking).
        tog_blank = float(tprof.get("blank_s", win_s + MARGIN_S))
        if isinstance(tog, Sustain):
            print(f"SUSTAIN switch: smooth {args.smooth} windows, the light flips when {tog.k} of the last "
                  f"{tog.n} windows reach p >= {tog.conf} (~{tog.n * 0.52:.0f} s span).  "
                  f"Counting turns it on; counting that long again turns it off.  Rest never changes it.")
        else:
            print(f"TOGGLE mode: smooth {args.smooth} windows, fire when p >= {tog.conf} for {tog.dwell} windows, "
                  f"lock {tog.lockout:g} s, re-arm when p <= {tog.rearm_thr} for {tog.rearm_n} windows, "
                  f"blank first {tog_blank:.2f} s of each trial")
    from collections import deque
    recent = deque(maxlen=max(1, args.smooth))

    def smoothed(p):
        """moving average of the last few decisions - removes window-to-window flicker"""
        recent.append(p)
        return float(np.mean(recent))

    def pull():
        nonlocal buf, filled
        chunk, _ = inlet.pull_chunk(timeout=0.0, max_samples=512)
        if chunk:
            d = np.asarray(chunk).T[idx]
            n = d.shape[1]
            buf = np.roll(buf, -n, axis=1); buf[:, -n:] = d
            filled = min(filled + n, nbuf)

    def decide():
        seg = filtfilt(b, a, buf, axis=1)[:, -(nwin + nmar):-nmar if nmar else None]
        p = model.predict_proba(seg[None, :, :])[0, 1]
        return float(p)

    print("\nwaiting for the buffer to fill ...")
    while filled < nbuf:
        pull(); time.sleep(0.05)
    led.set(False)                                  # always start with the light off

    if args.auto_threshold > 0:
        print(f"\ncalibrating thresholds: sit and REST for {args.auto_threshold:.0f} s ...")
        base, t0, nxt = [], time.time(), 0.0
        while time.time() - t0 < args.auto_threshold:
            pull()
            if time.time() >= nxt:
                nxt = time.time() + STEP_S
                base.append(decide())
            time.sleep(0.02)
        base = np.array(base)
        raw_on = float(np.percentile(base, args.auto_pct))
        # a rest baseline of all-zeros would set the threshold to 0 and jam the LED on,
        # so keep it inside a usable band and always above the quietest rest windows
        dec.p_on = float(np.clip(max(raw_on, float(base.max()) * 0.9, 0.45), 0.35, 0.95))
        dec.p_off = float(np.clip(dec.p_on - 0.20, 0.05, dec.p_on - 0.05))
        print(f"  rest baseline p(count): median {np.median(base):.2f}, "
              f"{args.auto_pct:.0f}th pct {np.percentile(base, args.auto_pct):.2f}, max {base.max():.2f}")
        print(f"  -> LED switches ON above {dec.p_on:.2f}, OFF below {dec.p_off:.2f}\n")

    if args.validate:
        n = args.validate
        order = ["COUNT"] * (n // 2) + ["REST"] * (n - n // 2)
        random.shuffle(order)
        log = []
        out = os.path.join(HERE, f"validation-{datetime.datetime.now():%Y%m%d-%H%M%S}"
                                 f"-{args.subject}-{args.mode}.csv")
        print(f"\n=== VALIDATION: {n} trials, {args.task_s:.0f} s each ===   results -> {os.path.basename(out)}")
        print("Speak the cue to the subject when it appears. Ctrl+C to abort.\n")
        for k, cue in enumerate(order, 1):
            print(f"--- trial {k}/{n}:  get ready ...", flush=True)
            t0 = time.time()
            while time.time() - t0 < 3.0:
                pull(); time.sleep(0.05)
            print(f"    SAY: '{cue}'", flush=True)
            ps, allp, t0, n_done, fired_at = [], [], time.time(), 0, None
            while time.time() - t0 < args.task_s:
                pull()
                el = time.time() - t0
                if n_done < el / STEP_S:
                    n_done += 1
                    p = decide(); allp.append(round(p, 3))
                    if tog is None:
                        sp = smoothed(p)                    # keep the smoothing buffer filling during the lock
                        if el >= args.lock:                 # fix 1: no lamp in the cue / carry-over stretch
                            led.set(dec.update(sp))         # the light uses the smoothed value; scoring uses raw p
                        scored = "*" if el >= args.score_from + win_s else " "
                        print(f"      {el:4.1f}s p={p:4.2f} |{'#' * int(sp * 30):<30}| "
                              f"lamp {'ON ' if dec.state else 'off'} {scored}"
                              + ("  lock" if el < args.lock else ""), flush=True)
                    else:
                        sp = smoothed(p)                    # keep the smoothing buffer filling during blanking
                        if el >= tog_blank and tog.update(sp):
                            led.set(tog.light)
                            if fired_at is None:
                                fired_at = el
                            print(f"    >> SWITCH fired at {el:.1f} s -> light {'ON' if tog.light else 'OFF'}", flush=True)
                        st = "blank" if el < tog_blank else ("fired" if fired_at is not None else tog.status())
                        print(f"      {el:4.1f}s p={p:4.2f} |{'#' * int(sp * 30):<30}| fire at {tog.conf:.2f}  "
                              f"light {'ON ' if tog.light else 'off'}  {st}", flush=True)
                    # score only windows that lie entirely after SCORE_FROM_S,
                    # the same part of the trial the model was trained on
                    if el >= args.score_from + win_s:
                        ps.append(p)
                time.sleep(0.02)
            if not ps:
                ps = allp[-1:]
            mean_p = float(np.mean(ps))
            if tog is None:
                said = "COUNT" if mean_p >= 0.5 else "REST"
            else:                                   # toggle: a COUNT trial is correct if the switch fired, REST if it did not
                said = "COUNT" if fired_at is not None else "REST"
            ok = said == cue
            log.append(dict(trial=k, cue=cue, decoded=said, correct=int(ok),
                            mean_p=round(mean_p, 3), windows=len(ps),
                            fired_s=("" if fired_at is None else round(fired_at, 1)),
                            all_p=" ".join(str(v) for v in allp)))
            what = f"p(count)={mean_p:.2f}" if tog is None else ("switch fired" if fired_at is not None else "no switch")
            print(f"    cue {cue:5s} -> decoded {said:5s}  {what}  {'CORRECT' if ok else 'wrong'}"
                  f"      [{sum(r['correct'] for r in log)}/{len(log)} so far]\n")
            with open(out, "w", newline="") as f:          # rewritten after every trial: a stop loses nothing
                w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
            if tog is None:
                led.set(False); dec.reset()
            else:
                tog.rearm()                         # light keeps its state; the switch is ready for the next trial
            recent.clear()
        hits = sum(r["correct"] for r in log)
        from scipy.stats import binomtest
        p = binomtest(hits, n, 0.5, alternative="greater").pvalue
        print("=" * 60)
        print(f"  {hits}/{n} correct = {hits/n*100:.1f}%   p={p:.4f}   "
              f"{'ABOVE CHANCE' if p < 0.05 else 'not above chance'}")
        print(f"  log: {out}")
        return 0

    if args.continuous:
        if tog is not None:
            sys.exit("--continuous uses the follow lamp, not --mode toggle")
        lo_b, hi_b = (float(v) for v in args.block_s.split(","))
        blocks, t = [], 0.0                          # (start s, cue): NEUTRAL first, then alternate
        while t < args.continuous * 60:
            blocks.append((t, "NEUTRAL" if len(blocks) % 2 == 0 else "COUNT"))
            t += random.uniform(lo_b, hi_b)
        t_end = t
        out = os.path.join(HERE, f"continuous-{datetime.datetime.now():%Y%m%d-%H%M%S}-{args.subject}.csv")
        print(f"\n=== CONTINUOUS: {len(blocks)} blocks of {lo_b:g}-{hi_b:g} s, {t_end / 60:.1f} min ===   "
              f"log -> {os.path.basename(out)}")
        print("The lamp follows the brain the whole time: no lock, no reset at a switch.")
        print("Speak each instruction when SAY appears. Ctrl+C stops it (the log keeps everything so far).\n")
        fh = open(out, "w", newline=""); w = csv.writer(fh)
        w.writerow(["wall_time", "t", "block", "cue", "t_in_block", "p", "bar", "lamp"])
        rows, k, warned, n_done, t0 = [], -1, False, 0, time.time()
        try:
            while True:
                pull()
                el = time.time() - t0
                if el >= t_end:
                    break
                while k + 1 < len(blocks) and el >= blocks[k + 1][0]:
                    k += 1; warned = False
                    print(f"\n    >>> SAY: '{blocks[k][1]}'   (block {k + 1}/{len(blocks)})", flush=True)
                if not warned and k + 1 < len(blocks) and blocks[k + 1][0] - el <= 3.0:
                    warned = True
                    print(f"    get ready: {blocks[k + 1][1]} in 3 s", flush=True)
                if n_done < el / STEP_S:
                    n_done += 1
                    p = decide(); sp = smoothed(p)
                    led.set(dec.update(sp))
                    cue, tib = blocks[k][1], el - blocks[k][0]
                    rows.append((el, k, cue, tib, p, sp, dec.state))
                    w.writerow([f"{time.time():.3f}", f"{el:.2f}", k + 1, cue, f"{tib:.2f}", f"{p:.4f}",
                                f"{sp:.4f}", int(dec.state)]); fh.flush()
                    print(f"      {cue:7s} {tib:4.1f}s p={p:4.2f} |{'#' * int(sp * 30):<30}| "
                          f"lamp {'ON ' if dec.state else 'off'}", flush=True)
                time.sleep(0.02)
        except KeyboardInterrupt:
            print("\n  stopped - scoring what was recorded")
        fh.close(); led.set(False)
        continuous_score(rows, args.score_from + win_s)
        print(f"  log: {out}")
        return 0

    print(f"\n=== FREE RUN {args.minutes:.0f} min ===  count -> LED ON, rest -> LED OFF")
    print(f"    switches after {args.hold} agreeing windows (~{args.hold*STEP_S:.1f} s). Ctrl+C to stop.\n")
    t_end, nxt = time.time() + args.minutes * 60, 0.0
    dlog = open(args.log, "w") if args.log else None
    if dlog:
        dlog.write("wall_time,p,smoothed,light,fired\n")
    while time.time() < t_end:
        pull()
        if time.time() >= nxt:
            nxt = time.time() + STEP_S
            p = decide()
            ps = smoothed(p)
            if p_out is not None:
                p_out.push_sample([ps])
            bar = "#" * int(ps * 30)
            if tog is None:
                state = dec.update(ps)
                led.set(state)
                if dlog:
                    dlog.write(f"{time.time():.3f},{p:.4f},{ps:.4f},{int(state)},0\n"); dlog.flush()
                print(f"  p(count)={p:4.2f} smoothed={ps:4.2f} |{bar:<30}| LED {'ON ' if state else 'off'}", flush=True)
            else:
                fired = tog.update(ps)
                if fired:
                    led.set(tog.light)
                    print(f"  >>>>>> SWITCH FIRED -> light {'ON' if tog.light else 'OFF'} <<<<<<", flush=True)
                if dlog:
                    dlog.write(f"{time.time():.3f},{p:.4f},{ps:.4f},{int(tog.light)},{int(fired)}\n"); dlog.flush()
                left = tog.locked_until - time.time()
                mark = "^" if ps >= tog.conf else " "          # where the fire threshold sits
                st = f"locked {left:4.1f}s" if left > 0 else tog.status()
                print(f"  p(count)={p:4.2f} smoothed={ps:4.2f} |{bar:<30}|{mark} fire>={tog.conf:.2f}  "
                      f"light {'ON ' if tog.light else 'off'}  [{st}]", flush=True)
        time.sleep(0.02)
    led.set(False)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        Led().set(False); print("\nstopped")
