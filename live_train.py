"""Train the live counting decoder and save it to disk.

Default recipe: 6-14 Hz, last 3 s of counting, Riemannian tangent space + LDA.
Within subject only.  --preset s01b-max swaps in S01B's lamp settings (4-30 Hz,
5.75-9.25 s, logistic regression).

  python live_train.py                                           # all runs
  ...  --today                                                                # today's runs only
  ...  --subject S01B --preset s01b-max --calibrate                         # S01B session calibration
"""
import argparse, glob, os, sys, warnings, datetime
warnings.filterwarnings("ignore")
import numpy as np, mne, joblib
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bci_common import TraceNorm

mne.set_log_level("ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
SUBJECT_DIR = lambda sid: os.path.join(HERE, f"data_{sid}")
EPOCX = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
TMIN, TMAX = 3.25, 6.25   # last 3 s of the 5 s counting period (set 2026-09-15)
# upper theta + alpha: the counting signal, clear of the beta range where muscle hides.
# Locked 2026-09-14 before S03-S06 were recorded, so those subjects are an untouched test of it.
BAND = (6.0, 14.0)
REJECT_UV = 200.0      # peak-to-peak limit, judged on the 1-40 Hz signal so every band keeps the same trials
CLF = "lda"            # final classifier on the tangent space: "lda" or "lr"


def run_files(subject):
    """A subject's recordings, oldest first: OpenViBE GDF files and, since 2026-10-11 (no Emotiv LSL licence),
    the FIF files emotiv_convert.py builds from EmotivPRO exports.  The name holds the start time, so it sorts."""
    d = SUBJECT_DIR(subject)
    return sorted(glob.glob(os.path.join(d, "COUNT-*.gdf")) + glob.glob(os.path.join(d, "COUNT-*_eeg.fif")),
                  key=os.path.basename)


def read_raw(f):
    return mne.io.read_raw_fif(f, preload=True) if f.endswith(".fif") else mne.io.read_raw_gdf(f, preload=True)

# Named settings, so a session command cannot be mistyped.
#   s01b-max : chosen 2026-09-21 by an UNNESTED search on S01B runs 1-3 (the user asked for the
#              most accurate lamp, not a clean estimate).  Best on every held-out run (79/84/84 %)
#              and 88-89 % in two simulated same-day calibrations vs 80-81 % for the defaults.
#              4-30 Hz includes beta: ~5 of its points come from 14-30 Hz, which may be partly
#              facial muscle.  Only for S01B.
PRESETS = {
    "s01b-max": dict(band=(4.0, 30.0), tmin=5.75, tmax=9.25, clf="lr"),
}


def pipe(normalize, clf=None):
    from sklearn.linear_model import LogisticRegression
    steps = [Covariances("oas")]
    if normalize:
        steps.append(TraceNorm())
    final = LogisticRegression(C=1.0, max_iter=2000) if (clf or CLF) == "lr" \
        else LDA(solver="lsqr", shrinkage="auto")
    steps += [TangentSpace("riemann"), final]
    return make_pipeline(*steps)


def load_runs(subject="S01", today_only=False, report_loss=False):
    runs = []
    for f in run_files(subject):
        stamp = os.path.basename(f).split("[")[1][:10].replace(".", "-")
        if today_only and stamp != datetime.date.today().isoformat():
            continue
        try:
            raw = read_raw(f)
            ev, ids = mne.events_from_annotations(raw)
        except Exception:
            print(f"  skipping unreadable file: {os.path.basename(f)}")
            continue
        if "769" not in ids or "770" not in ids or (ev[:, 2] == ids["769"]).sum() < 10:
            continue
        raw = raw.pick(EPOCX).notch_filter(60.0, verbose=False)
        event_id = {"count": ids["769"], "rest": ids["770"]}
        broad = mne.Epochs(raw.copy().filter(1.0, 40.0, verbose=False), ev, event_id=event_id,
                           tmin=TMIN, tmax=TMAX, baseline=None, preload=True, verbose=False)
        raw.filter(*BAND, method="iir", iir_params=dict(order=5, ftype="butter"), verbose=False)
        e = mne.Epochs(raw, ev, event_id=event_id,
                       tmin=TMIN, tmax=TMAX, baseline=None, preload=True, verbose=False)
        X = e.get_data(copy=False)
        y = np.array([1 if c == ids["769"] else 0 for c in e.events[:, -1]])
        keep = np.ptp(broad.get_data(copy=False), axis=2).max(axis=1) * 1e6 <= REJECT_UV
        if report_loss:
            print(f"  {os.path.basename(f)}: {int(keep.sum())}/{len(keep)} trials kept "
                  f"({(1 - keep.mean())*100:.0f}% lost)")
            if keep.sum() and (1 - keep.mean()) > 0.25:
                bad = np.ptp(broad.get_data(copy=False), axis=2) * 1e6 > REJECT_UV
                worst = np.argsort(-bad.sum(axis=0))[:3]
                print("     worst electrodes: " +
                      ", ".join(f"{EPOCX[i]} ({int(bad[:, i].sum())} trials)"
                                for i in worst if bad[:, i].sum()))
        runs.append((np.ascontiguousarray(X[keep]), y[keep], os.path.basename(f)))
    return runs


def within_run(runs, normalize):
    """Used when a session has only one run: 5-fold inside it.  Optimistic, but it is the
    only check available before the lamp goes live."""
    from sklearn.model_selection import StratifiedKFold
    hits = tot = 0
    for X, y, _ in runs:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            hits += int((pipe(normalize).fit(X[tr], y[tr]).predict(X[te]) == y[te]).sum())
        tot += len(y)
    return hits, tot


def led_thresholds(runs, normalize):
    """Set the lamp's ON/OFF thresholds from this session's own probabilities.

    Cross-validated so the numbers are not the model's opinion of its own training data.
    p_on sits above most REST trials, p_off below most COUNTING trials - the gap between
    them is the hysteresis that stops the lamp flickering.
    """
    from sklearn.model_selection import StratifiedKFold
    X = np.concatenate([r[0] for r in runs]); y = np.concatenate([r[1] for r in runs])
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        p[te] = pipe(normalize).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]

    # shrinkage LDA pushes probabilities to 0 and 1, so percentiles of p collapse onto the
    # extremes and leave no usable gap.  Centre the pair on the midpoint between the classes
    # instead, and always keep a real gap - that gap IS the hysteresis.
    if CLF == "lr":
        # Logistic regression gives soft probabilities, so the LDA rule below put p_on above
        # the counting median and the lamp missed counting.  Fixed 0.55/0.45 won the lamp
        # simulation (lamp_sim.py, 2026-09-21): 81.4 % over three simulated S01B sessions,
        # worst 77.5 %, vs 71.9 % for the LDA rule.
        return 0.55, 0.45, p, y
    mid = float(np.clip((np.median(p[y == 0]) + np.median(p[y == 1])) / 2, 0.35, 0.65))
    p_on = float(np.clip(mid + 0.15, 0.50, 0.90))
    p_off = float(np.clip(mid - 0.15, 0.10, p_on - 0.20))
    return p_on, p_off, p, y


def rotation(runs, normalize):
    hits = tot = 0
    for k in range(len(runs)):
        Xtr = np.concatenate([runs[i][0] for i in range(len(runs)) if i != k])
        ytr = np.concatenate([runs[i][1] for i in range(len(runs)) if i != k])
        Xte, yte = runs[k][0], runs[k][1]
        hits += int((pipe(normalize).fit(Xtr, ytr).predict(Xte) == yte).sum()); tot += len(yte)
    return hits, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S01", help="which subject folder to train on (data_<ID>)")
    ap.add_argument("--tmin", type=float, default=None,
                    help="window start, seconds after the cue (5 s task: 3.25;  8 s task: 6.25)")
    ap.add_argument("--tmax", type=float, default=None, help="window end (default tmin + 3 s)")
    ap.add_argument("--today", action="store_true", help="train on today's runs only")
    ap.add_argument("--calibrate", action="store_true",
                    help="session calibration: train on today's runs ONLY, refuse if the run "
                         "lost too many trials, and write LED thresholds from this run's own "
                         "probabilities")
    ap.add_argument("--max-loss", type=float, default=0.30,
                    help="with --calibrate, refuse a run that lost more than this fraction "
                         "of its trials (default 0.30)")
    ap.add_argument("--normalize", dest="normalize", action="store_true", default=None,
                    help="force the amplitude-blind model (safer when rest trials are noisier)")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false",
                    help="force the raw-amplitude model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None,
                    help="named band/window/classifier settings, e.g. s01b-max")
    ap.add_argument("--band", default=None, help="override the band, e.g. 4,30")
    ap.add_argument("--force", action="store_true",
                    help="with --calibrate, train even if the run is too thin (not recommended)")
    ap.add_argument("--clf", choices=("lda", "lr"), default=None, help="tangent-space classifier")
    args = ap.parse_args()

    global TMIN, TMAX, BAND, CLF
    if args.preset:
        pr = PRESETS[args.preset]
        BAND, CLF = pr["band"], pr["clf"]
        if args.tmin is None:
            args.tmin, args.tmax = pr["tmin"], pr["tmax"]
        if args.normalize is None:
            args.normalize = True          # the search scored it trace-normalised
        print(f"preset {args.preset}: band {BAND[0]:g}-{BAND[1]:g} Hz, "
              f"window {args.tmin}-{args.tmax} s, classifier {CLF}")
    if args.band:
        BAND = tuple(float(v) for v in args.band.split(","))
    if args.clf:
        CLF = args.clf
    if args.tmin is not None:
        TMIN = args.tmin
        TMAX = args.tmax if args.tmax is not None else TMIN + 3.0
    print(f"window {TMIN}-{TMAX} s after the cue, band {BAND[0]:g}-{BAND[1]:g} Hz")
    args.out = args.out or os.path.join(HERE, f"live_model_{args.subject}.joblib")
    runs = load_runs(args.subject, args.today or args.calibrate, report_loss=args.calibrate)
    if not runs:
        print(f"No runs in {SUBJECT_DIR(args.subject)}"
              + (" from today" if args.today or args.calibrate else "")); return 1
    print(f"{len(runs)} runs: " + ", ".join(f"{n} ({len(y)} trials)" for _, y, n in runs))

    if args.calibrate:
        n_kept = sum(len(y) for _, y, _ in runs)
        n_cls = min(int((np.concatenate([y for _, y, _ in runs]) == c).sum()) for c in (0, 1))
        print(f"\nCALIBRATION MODE - today's runs only, {n_kept} trials, "
              f"{n_cls} in the smaller class")
        if n_cls < 12:
            if not args.force:
                print(f"  REFUSED: only {n_cls} trials in the smaller class. Record another run "
                      f"(today's runs are pooled automatically), or add --force.")
                return 1
            print(f"  WARNING: only {n_cls} trials in the smaller class - training anyway (--force).")

    single = len(runs) < 2
    print(f"\n{'5-fold check inside the run' if single else 'leave-one-run-out check'}:")
    scores = {}
    for norm in (False, True):
        h, t = within_run(runs, norm) if single else rotation(runs, norm)
        p = binomtest(h, t, 0.5, alternative="greater").pvalue
        scores[norm] = h / t
        print(f"  {'trace-normalised' if norm else 'raw amplitude  '}  {h/t*100:5.1f}%  ({h}/{t}, p={p:.4f})")
    if single:
        print("  (5-fold inside ONE run: ~7 test trials per fold, so this number is noise and")
        print("   says little about tonight.  The lamp simulator measured ~81-83 % for S01B's")
        print("   same-day calibration - lamp_sim.py.)")

    # the live stream arrives in different units, so prefer the normalised model
    # unless it costs more than 2 points
    normalize = scores[True] >= scores[False] - 0.02 if args.normalize is None else args.normalize
    X = np.concatenate([r[0] for r in runs]); y = np.concatenate([r[1] for r in runs])
    model = pipe(normalize).fit(X, y)
    joblib.dump({"model": model, "subject": args.subject, "channels": EPOCX, "band": BAND, "window_s": TMAX - TMIN, "tmin": TMIN,
                 "normalize": normalize, "trained": datetime.datetime.now().isoformat(timespec="seconds"),
                 "runs": [n for _, _, n in runs], "n_trials": len(y),
                 "clf": CLF, "preset": args.preset,
                 "expected_acc": float("nan") if single else scores[normalize]}, args.out)
    print(f"\nsaved {args.out}")
    if single:
        print(f"  {'trace-normalised' if normalize else 'raw-amplitude'} model, trained on {len(y)} trials")
    else:
        print(f"  {'trace-normalised' if normalize else 'raw-amplitude'} model, trained on {len(y)} trials, "
              f"expected live accuracy ~{scores[normalize]*100:.0f}%")

    if args.calibrate:
        import json
        p_on, p_off, p, yy = led_thresholds(runs, normalize)
        prof = {"smooth": 2, "p_on": round(p_on, 2), "p_off": round(p_off, 2),
                "hold": 2, "min_on": 2.0, "min_off": 1.0}
        path = os.path.join(HERE, f"led_profile_{args.subject}.json")
        kept = False
        if os.path.exists(path):                   # the lamp rule already chosen wins (2026-09-25: the user set
            try:                                   # follow-the-bar 60/40); this run's thresholds are only reported
                old = json.load(open(path))
                prof.update(old); kept = True
            except (OSError, ValueError):
                pass
        with open(path, "w") as fh:
            json.dump(prof, fh, indent=2)
        print(f"\nLED settings {'kept in' if kept else 'written to'} {os.path.basename(path)}: ON >= {prof['p_on']:.2f}, "
              f"OFF <= {prof['p_off']:.2f}, {prof['hold']} reading(s) to switch, lock {prof.get('lock_s', 0):g} s")
        print(f"  p(count) this session:  rest trials median {np.median(p[yy==0]):.2f},  "
              f"counting trials median {np.median(p[yy==1]):.2f}   (suggested {p_on:.2f} / {p_off:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
