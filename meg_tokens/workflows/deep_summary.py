"""Group summary of the deep-source check (the JSON files ``deep_check`` writes).

Per participant, stream, band and structure:

- modulation: power in a press window over power before the go cue, in dB,
  per press hand, averaged over the participant's runs;
- laterality, for paired structures: the modulation ipsilateral to the
  pressing hand minus the contralateral one, averaged over the two hands;
- Fast - Slow: the difference in modulation between Fast and Slow runs.

Each quantity is computed on the data and on the cortex-only null. A deep
effect counts only if it differs from zero and from its null across
participants (paired t-test, 95% CI).

    python -m meg_tokens.workflows.deep_summary --in DIR --out summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HANDS = ("left", "right")
# Which hemisphere each paired structure sits in; the cerebellum is ipsilateral
# to the hand it controls, the cortex contralateral.
PAIRS = {
    "Cerebellum-Cortex": ("Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex"),
    "Thalamus": ("Left-Thalamus-Proper", "Right-Thalamus-Proper"),
    "Putamen": ("Left-Putamen", "Right-Putamen"),
    "Pallidum": ("Left-Pallidum", "Right-Pallidum"),
    "Caudate": ("Left-Caudate", "Right-Caudate"),
    "precentral": ("precentral-lh", "precentral-rh"),
}
PRESS_WINDOWS = ("enter_pre", "enter_post")
TONIC_NINE = {"H01", "H02", "H03", "H04", "H16", "H18", "H21", "H24", "H29"}


def _db(numerator: float, denominator: float) -> float:
    return float(10.0 * np.log10(numerator / denominator))


def modulations(record: dict, band: str, kind: str, *, source: str = "windows") -> dict:
    """{window: {hand: {structure: dB}}} for one recording, ``kind`` 'power' or 'null'.

    ``source`` 'windows' reads the band filters, 'broadband_windows' the broadband ones.
    """
    windows = record["bands"][band].get(source, {})
    result = defaultdict(lambda: defaultdict(dict))
    for window in PRESS_WINDOWS:
        for hand in HANDS:
            press, base = windows.get(f"{window}_{hand}"), windows.get(f"go_baseline_{hand}")
            if press is None or base is None:
                continue
            for name in press:
                if name in base:
                    result[window][hand][name] = _db(press[name][kind], base[name][kind])
    return result


def laterality(mod: dict, window: str) -> dict:
    """Ipsilateral minus contralateral modulation, mean over the two hands, per pair."""
    out = {}
    for pair, (left, right) in PAIRS.items():
        values = []
        for hand in HANDS:
            row = mod.get(window, {}).get(hand, {})
            if left in row and right in row:
                ipsi, contra = (row[left], row[right]) if hand == "left" else (row[right], row[left])
                values.append(ipsi - contra)
        if len(values) == 2:
            out[pair] = float(np.mean(values))
    return out


def _test(values: list[float]) -> dict:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    n = data.size
    if n < 3:
        return {"n": int(n)}
    mean = float(data.mean())
    half = float(stats.t.ppf(0.975, n - 1) * data.std(ddof=1) / np.sqrt(n))
    return {"n": int(n), "mean": round(mean, 4), "ci95": [round(mean - half, 4), round(mean + half, 4)],
            "p": float(stats.ttest_1samp(data, 0.0).pvalue)}


def summarize(directory: Path) -> dict:
    records = [json.loads(Path(path).read_text()) for path in sorted(glob.glob(str(directory / "deep_*.json")))]
    bands = sorted({band for record in records for band in record["bands"]})
    streams = sorted({record["stream"] for record in records})
    # participant -> stream -> band -> condition -> list of per-run quantities
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    crosstalk = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    pooled_crosstalk = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    distortion = defaultdict(lambda: defaultdict(list))
    for record in records:
        for band in record["bands"]:
            item = {}
            for kind, source, label in (("power", "windows", "power"), ("null", "windows", "null"),
                                        ("power", "broadband_windows", "broadband"),
                                        ("null", "broadband_windows", "broadband_null"),
                                        ("power", "pooled_windows", "pooled"),
                                        ("null", "pooled_windows", "pooled_null")):
                mod = modulations(record, band, kind, source=source)
                item[label] = {
                    "modulation": {window: {name: float(np.mean([mod[window][hand][name] for hand in HANDS
                                                                   if name in mod[window].get(hand, {})]))
                                            for name in set().union(*(mod[window].get(hand, {}) for hand in HANDS))}
                                   for window in PRESS_WINDOWS},
                    "laterality": {window: laterality(mod, window) for window in PRESS_WINDOWS},
                }
            per[record["subject"]][record["stream"]][band][record["condition"]].append(item)
            for name, shares in record["bands"][band]["crosstalk"].items():
                crosstalk[record["stream"]][band][name].append(shares)
            for name, shares in record["bands"][band].get("pooled_crosstalk", {}).items():
                pooled_crosstalk[record["stream"]][band][name].append(shares)
        for name, shares in record.get("broadband_crosstalk", {}).items():
            crosstalk[record["stream"]]["broadband"][name].append(shares)
        for name, values in record.get("overcorrection", {}).items():
            distortion[record["stream"]][name].append(values)

    def mean_over_runs(items: list[dict], kind: str, quantity: str, window: str, name: str) -> float:
        values = [item[kind][quantity][window].get(name) for item in items if kind in item]
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else float("nan")

    summary = {"n_records": len(records), "streams": streams, "bands": bands, "tests": {},
               "crosstalk": {}, "pooled_crosstalk": {}}
    names_mod = sorted({name for subj in per.values() for s in subj.values() for b in s.values()
                        for c in b.values() for item in c for name in item["power"]["modulation"]["enter_pre"]})
    for stream in streams:
        for band in bands:
            for window in PRESS_WINDOWS:
                for quantity, names in (("modulation", names_mod), ("laterality", list(PAIRS))):
                    for name in names:
                        rows = {"data": [], "null": [], "data_minus_null": [], "fast_minus_slow": [],
                                "fast_minus_slow_null": [], "fast_minus_slow_per_run": [],
                                "fast_minus_slow_per_run_null": [], "data_the23": [], "data_the9": [],
                                "broadband": [], "broadband_minus_null": []}
                        for subject, by_stream in per.items():
                            conditions = by_stream.get(stream, {}).get(band, {})
                            items = [item for condition in conditions.values() for item in condition]
                            if not items:
                                continue
                            real = mean_over_runs(items, "power", quantity, window, name)
                            null = mean_over_runs(items, "null", quantity, window, name)
                            rows["data"].append(real)
                            rows["null"].append(null)
                            rows["data_minus_null"].append(real - null)
                            rows["data_the9" if subject in TONIC_NINE else "data_the23"].append(real)
                            broad = mean_over_runs(items, "broadband", quantity, window, name)
                            broad_null = mean_over_runs(items, "broadband_null", quantity, window, name)
                            rows["broadband"].append(broad)
                            rows["broadband_minus_null"].append(broad - broad_null)
                            if "Fast" in conditions and "Slow" in conditions:
                                # Fast - Slow through the filters shared by both conditions; the per-run
                                # filters' version is kept beside it for comparison.
                                pooled = any("pooled" in item for c in conditions.values() for item in c)
                                pairs = ((("pooled", "fast_minus_slow"), ("pooled_null", "fast_minus_slow_null"))
                                         if pooled else ())
                                pairs += (("power", "fast_minus_slow_per_run"), ("null", "fast_minus_slow_per_run_null"))
                                for kind, key in pairs:
                                    rows[key].append(mean_over_runs(conditions["Fast"], kind, quantity, window, name)
                                                     - mean_over_runs(conditions["Slow"], kind, quantity, window, name))
                        summary["tests"][f"{stream}|{band}|{window}|{quantity}|{name}"] = {
                            key: _test(values) for key, values in rows.items()
                        }
            def _median_shares(bucket):
                out = {}
                for name, shares in bucket.items():
                    row = {}
                    for part in ("own", "cortex", "other_deep", "unassigned_volume", "found", "found_in_cortex"):
                        vals = [s[part] for s in shares if part in s and s[part] is not None and np.isfinite(s[part])]
                        row[part] = round(float(np.median(vals)), 4) if vals else float("nan")
                    out[name] = row
                return out

            summary["crosstalk"][f"{stream}|{band}"] = _median_shares(crosstalk[stream][band])
            if pooled_crosstalk[stream][band]:
                summary["pooled_crosstalk"][f"{stream}|{band}"] = _median_shares(pooled_crosstalk[stream][band])
    for stream in streams:
        if crosstalk[stream].get("broadband"):
            summary["crosstalk"][f"{stream}|broadband"] = {
                name: {part: round(float(np.median([s[part] for s in shares])), 4) for part in ("own", "cortex", "other_deep")}
                for name, shares in crosstalk[stream]["broadband"].items()
            }
        summary.setdefault("overcorrection", {})[stream] = {
            name: {key: round(float(np.median([v[key] for v in values])), 4) for key in values[0]}
            for name, values in distortion[stream].items()
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="directory", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summary = summarize(Path(args.directory))
    Path(args.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote", args.out, summary["n_records"], "records")


if __name__ == "__main__":
    main()
