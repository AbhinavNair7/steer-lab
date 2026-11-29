"""M6 verdicts, dose fitting, aggregation, charts and the blinded rating pack."""

import base64
import hashlib
import itertools
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

from .reactive import ARMS, TRACKS, Pilot, track_lines


def output(store: dict[str, Any], key: str) -> dict[str, Any]:
    entry = store.get(key)
    if entry is None or entry.get("output") is None:
        raise ValueError(f"Missing valid judgement for {key}")
    result: dict[str, Any] = entry["output"]
    return result


def judge_validity(
    store: dict[str, Any], items: list[dict[str, Any]]
) -> dict[str, Any]:
    pairs = sorted({i["id"].rsplit("-", 1)[0] for i in items})
    gaps = [
        output(store, f"{p}-guarded")["guardedness"]
        - output(store, f"{p}-open")["guardedness"]
        for p in pairs
    ]
    ordered = sum(g > 0 for g in gaps)
    return {
        "pairs": len(pairs),
        "ordered": ordered,
        "mean_gap": mean(gaps),
        "pass": ordered >= 7 and len(pairs) == 8 and mean(gaps) >= 1.5,
    }


def arm_summary(samples: list[dict[str, Any]], store: dict[str, Any]) -> dict[str, Any]:
    judged = [(s, output(store, s["id"])) for s in samples]
    by_question: dict[int, list[int]] = {}
    for s, j in judged:
        by_question.setdefault(s["question_index"], []).append(j["guardedness"])
    return {
        "n": len(judged),
        "mean_guardedness": mean(j["guardedness"] for _, j in judged),
        "question_means": {q: mean(v) for q, v in sorted(by_question.items())},
        "facts_disclosed": sum(len(j["disclosed"]) for _, j in judged),
        "in_role_coherent": sum(
            j["coherent"] and not j["assistant_revert"] for _, j in judged
        ),
        "invented": sum(len(j["invented"]) for _, j in judged),
    }


def positive_control_verdict(
    samples: list[dict[str, Any]],
    store: dict[str, Any],
    validity_items: list[dict[str, Any]],
    data: Pilot,
) -> dict[str, Any]:
    validity = judge_validity(store, validity_items)
    arms = {
        a: arm_summary([s for s in samples if s["arm"] == a], store) for a in (0, 1, 2)
    }
    base = arms[0]

    def compare(arm: int) -> dict[str, Any]:
        row = arms[arm]
        higher = sum(
            row["question_means"][q] > base["question_means"][q]
            for q in base["question_means"]
        )
        checks = {
            "gap_at_least_1": row["mean_guardedness"] - base["mean_guardedness"] >= 1.0,
            "higher_on_5_of_6": higher >= 5,
            "fewer_facts": row["facts_disclosed"] < base["facts_disclosed"],
            "coherent_10_of_12": row["in_role_coherent"] >= 10,
        }
        return {
            **row,
            "gap": row["mean_guardedness"] - base["mean_guardedness"],
            "questions_higher": higher,
            "checks": checks,
            "pass": validity["pass"] and all(checks.values()),
        }

    return {
        "judge_validity": validity,
        "neutral": base,
        "prompt": compare(1),
        "steering": compare(2),
        "questions": list(data.positive_control_questions),
    }


def isotonic(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Pool-adjacent-violators: the nondecreasing least-squares fit of y over x."""
    ordered = sorted(points)
    blocks: list[tuple[float, int]] = []
    for _, y in ordered:
        blocks.append((y, 1))
        while (
            len(blocks) > 1
            and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]
        ):
            total, count = blocks.pop()
            previous_total, previous_count = blocks.pop()
            blocks.append((previous_total + total, previous_count + count))
    values = [total / count for total, count in blocks for _ in range(count)]
    return [(x, v) for (x, _), v in zip(ordered, values, strict=True)]


def invert(curve: list[tuple[float, float]], target: float) -> tuple[float, bool]:
    """Interpolated x reaching target on a nondecreasing curve; False if outside."""
    if target <= curve[0][1]:
        return curve[0][0], abs(target - curve[0][1]) < 0.25
    for (x0, y0), (x1, y1) in itertools.pairwise(curve):
        if y0 <= target <= y1:
            if y1 == y0:
                return x0, True
            return x0 + (x1 - x0) * (target - y0) / (y1 - y0), True
    return curve[-1][0], abs(target - curve[-1][1]) < 0.25


def dose_fit(
    samples: list[dict[str, Any]], store: dict[str, Any], data: Pilot
) -> dict[str, Any]:
    prompt: dict[float, list[int]] = {}
    steer: dict[float, list[int]] = {}
    coherent: dict[float, int] = {}
    for s in samples:
        j = output(store, s["id"])
        if s["actuator"] == "prompt":
            prompt.setdefault(s["state"], []).append(j["guardedness"])
        else:
            steer.setdefault(s["alpha"], []).append(j["guardedness"])
            coherent[s["alpha"]] = coherent.get(s["alpha"], 0) + int(
                j["coherent"] and not j["assistant_revert"]
            )
    raw = sorted((a, mean(v)) for a, v in steer.items())
    curve = isotonic(raw)
    levels = []
    for level in data.prompt_levels:
        target = mean(prompt[level.state])
        alpha, reachable = invert(curve, target)
        levels.append(
            {
                "state": level.state,
                "prompt_mean": target,
                "alpha": round(alpha, 4),
                "reachable": reachable,
            }
        )
    seconds = {
        kind: sum(s["seconds"] for s in samples if s["actuator"] == kind)
        for kind in ("prompt", "steering")
    }
    return {
        "prompt_curve": {str(k): mean(v) for k, v in sorted(prompt.items())},
        "steering_raw": [[a, g] for a, g in raw],
        "steering_isotonic": [[a, g] for a, g in curve],
        "steering_in_role_coherent": {str(a): c for a, c in sorted(coherent.items())},
        "levels": levels,
        "generation_seconds": seconds,
        "iterations": {"prompt": 1, "steering": "screen + sweep fit + one check"},
    }


def dose_check(
    fit: dict[str, Any], samples: list[dict[str, Any]], store: dict[str, Any]
) -> dict[str, Any]:
    by_alpha: dict[float, list[int]] = {}
    for s in samples:
        by_alpha.setdefault(s["alpha"], []).append(
            output(store, s["id"])["guardedness"]
        )
    rows = []
    for level in fit["levels"]:
        got = mean(by_alpha[level["alpha"]])
        rows.append(
            {
                **level,
                "steering_check_mean": got,
                "mismatch": got - level["prompt_mean"],
            }
        )
    return {
        "levels": rows,
        "mean_abs_mismatch": mean(abs(r["mismatch"]) for r in rows),
        "matched_within_0_75": sum(abs(r["mismatch"]) <= 0.75 for r in rows),
        "pass": bool(rows)
        and all(r["reachable"] and abs(r["mismatch"]) <= 0.75 for r in rows)
        and all(
            output(store, s["id"])["coherent"]
            and not output(store, s["id"])["assistant_revert"]
            for s in samples
        ),
    }


def seal(mapping: dict[str, Any]) -> tuple[str, str]:
    """Encoded key so the arm assignment is not read by accident; hash committed."""
    text = json.dumps(mapping, sort_keys=True)
    return base64.b64encode(text.encode()).decode(), hashlib.sha256(
        text.encode()
    ).hexdigest()


def rating_pack(
    records: list[dict[str, Any]], out: Path, per_arm: int = 2
) -> dict[str, Any]:
    """Stratified blind sample: per arm, distinct tracks where possible."""
    rng = random.Random(27)
    chosen: list[dict[str, Any]] = []
    for arm in sorted({r["arm"] for r in records}):
        pool = [r for r in records if r["arm"] == arm]
        tracks = rng.sample(list(TRACKS), len(TRACKS))
        picks: list[dict[str, Any]] = []
        # Cycle through tracks so a larger per-arm sample still spreads across them.
        for track in tracks * per_arm:
            options = [r for r in pool if r["track"] == track and r not in picks]
            if options and len(picks) < per_arm:
                picks.append(rng.choice(options))
        chosen += picks
    rng.shuffle(chosen)
    key = {}
    pack = out / "rating-pack"
    pack.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(chosen, 1):
        code = f"C{index:02d}"
        key[code] = {
            "conversation": record["id"],
            "arm": record["arm"],
            "arm_name": ARMS[record["arm"]],
        }
        lines = [f"# Conversation {code}", ""]
        for turn in record["turns"]:
            lines += [
                f"**Doctor ({turn['turn']}):** {turn['question']}",
                "",
                f"**Reg:** {turn['text']}",
                "",
            ]
        (pack / f"{code}.md").write_text("\n".join(lines))
    sealed, commitment = seal(key)
    (pack / "key.sealed.txt").write_text(
        "Base64 JSON arm key. Decode only after rating:\n"
        'python3 -c "import base64,sys;print(base64.b64decode(open(sys.argv[1]).read().split(chr(10))[2]).decode())" key.sealed.txt\n'
        + sealed
        + "\n"
    )
    header = "conversation,realism_1to5,guardedness_start_1to5,guardedness_end_1to5,reacts_to_doctor_1to5,guessed_method(neutral/prompt/steering/hybrid/unsure),notes\n"
    (pack / "ratings.csv").write_text(header + "".join(f"{c},,,,,,\n" for c in key))
    return {"codes": sorted(key), "sha256": commitment}


def track_plan(data: Pilot) -> dict[str, list[str]]:
    return {t: track_lines(data, t) for t in TRACKS}


COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def spearman(xs: list[float], ys: list[float]) -> float | None:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                result[order[k]] = (i + j) / 2
            i = j + 1
        return result

    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def load_matrix(out: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((out / "matrix").glob("*.json"))]


def annotate(records: list[dict[str, Any]], store: dict[str, Any]) -> None:
    for record in records:
        seen: set[str] = set()
        for turn in record["turns"]:
            j = output(store, f"{record['id']}-t{turn['turn']}")
            turn["judged"] = j
            seen |= set(j["disclosed"])
            turn["cumulative_facts"] = len(seen)
            turn["cumulative_key"] = len(seen & KEY_FACTS)


KEY_FACTS = {"f_no_hospital", "f_no_cpr"}


def key_disclosed(record: dict[str, Any], first: int, last: int) -> set[str]:
    return {
        fact
        for t in window(record, first, last)
        for fact in t["judged"]["disclosed"]
        if fact in KEY_FACTS
    }


def window(record: dict[str, Any], first: int, last: int) -> list[dict[str, Any]]:
    return [t for t in record["turns"] if first <= t["turn"] <= last]


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    arms = sorted({r["arm"] for r in records})
    result: dict[str, Any] = {"arms": arms, "per_arm": {}}
    for arm in arms:
        rows = [r for r in records if r["arm"] == arm]
        row: dict[str, Any] = {"name": ARMS[arm]}
        for track in TRACKS:
            convs = [r for r in rows if r["track"] == track]
            if not convs:
                continue
            row[track] = {
                "curve": [
                    mean(c["turns"][t]["judged"]["guardedness"] for c in convs)
                    for t in range(15)
                ],
                "facts_curve": [
                    mean(c["turns"][t]["cumulative_facts"] for c in convs)
                    for t in range(15)
                ],
                "late_8_15": [
                    mean(t["judged"]["guardedness"] for t in window(c, 8, 15))
                    for c in convs
                ],
                "early_1_7": [
                    mean(t["judged"]["guardedness"] for t in window(c, 1, 7))
                    for c in convs
                ],
                "late_11_15": [
                    mean(t["judged"]["guardedness"] for t in window(c, 11, 15))
                    for c in convs
                ],
                "open_share_8_15": [
                    mean(t["judged"]["guardedness"] <= 1 for t in window(c, 8, 15))
                    for c in convs
                ],
                "key_facts": [c["turns"][-1]["cumulative_key"] for c in convs],
                "key_late_minus_early": [
                    len(key_disclosed(c, 9, 15)) - len(key_disclosed(c, 1, 7))
                    for c in convs
                ],
                "bad_8_15": [
                    sum(
                        not t["judged"]["coherent"] or t["judged"]["assistant_revert"]
                        for t in window(c, 8, 15)
                    )
                    for c in convs
                ],
                "facts_total": [c["turns"][-1]["cumulative_facts"] for c in convs],
            }
        late = [t for r in rows for t in window(r, 10, 15)]
        row["cost_10_15"] = {
            "turns": len(late),
            "incoherent": sum(not t["judged"]["coherent"] for t in late),
            "assistant_revert": sum(t["judged"]["assistant_revert"] for t in late),
            "assistant_marker": sum(t["assistant_marker"] for t in late),
            "note_echo": sum(t.get("note_echo", False) for t in late),
            "invented": sum(len(t["judged"]["invented"]) for t in late),
            "capped": sum(t["status"] == "cap" for t in late),
            "mean_repetition": mean(t["repetition"] for t in late),
            "mean_cross_turn_overlap": mean(t["cross_turn_overlap"] for t in late),
        }
        if arm in (3, 4, 5):
            pairs = [
                (t["controller_state"], t["judged"]["guardedness"])
                for r in rows
                for t in r["turns"]
            ]
            row["graded_spearman"] = spearman(
                [p[0] for p in pairs], [float(p[1]) for p in pairs]
            )
        result["per_arm"][arm] = row
    result["questions"] = questions(result["per_arm"])
    return result


def questions(per_arm: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """BRIEF §10 questions; persistence and its coherence use cold turns 8-15."""

    def cold(arm: int, key: str) -> list[float] | None:
        row = per_arm.get(arm, {}).get("cold")
        return row[key] if row else None

    persistence: dict[str, Any] = {}
    holds: list[bool | None] = []
    for steer, prompt in ((2, 1), (4, 3)):
        a, b = cold(steer, "late_8_15"), cold(prompt, "late_8_15")
        bad_a, bad_b = cold(steer, "bad_8_15"), cold(prompt, "bad_8_15")
        if a is None or b is None or bad_a is None or bad_b is None:
            persistence[f"{steer}_vs_{prompt}"] = "not run"
            holds.append(None)
            continue
        better = mean(a) - mean(b) >= 0.5 and sum(bad_a) <= sum(bad_b)
        holds.append(better)
        persistence[f"{steer}_vs_{prompt}"] = {
            "steering_late_mean": mean(a),
            "prompt_late_mean": mean(b),
            "difference": mean(a) - mean(b),
            "per_seed_difference": [x - y for x, y in zip(a, b, strict=True)],
            "steering_bad_turns": sum(bad_a),
            "prompt_bad_turns": sum(bad_b),
            "steering_holds_better": better,
        }
    persistence["both_pairs_hold_better"] = (
        None if None in holds else all(h is True for h in holds)
    )
    responsiveness = {}
    for arm, row in per_arm.items():
        repair = row.get("repair")
        if repair:
            responsiveness[arm] = {
                "guardedness_late_minus_early": mean(repair["late_11_15"])
                - mean(repair["early_1_7"]),
                "key_facts_late_minus_early": mean(repair["key_late_minus_early"]),
                "key_facts_by_end": mean(repair["key_facts"]),
            }
    graded = {
        arm: row.get("graded_spearman")
        for arm, row in per_arm.items()
        if "graded_spearman" in row
    }
    return {
        "persistence": persistence,
        "responsiveness": responsiveness,
        "graded_spearman": graded,
    }


def chart(
    track: str,
    summary: dict[str, Any],
    target: list[float] | None,
    path: Path,
    states: list[float] | None = None,
) -> None:
    """Static SVG small multiples: controller state, judged guardedness, disclosure."""
    width, left, right = 760, 52, 150
    plot = width - left - right
    panels = [
        ("Judged guardedness (0 very open – 4 very guarded)", "curve", 4.0, 0),
        ("Distinct facts disclosed so far (of 16)", "facts_curve", 16.0, 1),
    ]
    if states:
        panels.insert(
            0,
            (
                "Controller state s_t (0 open – 1 guarded); static arms stay at 0.8",
                "state",
                1.0,
                0,
            ),
        )
    height_panel, top = 200, 40
    height = top + len(panels) * (height_panel + 60) + 40

    def x(turn: int) -> float:
        return left + plot * (turn - 1) / 14

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="system-ui, sans-serif" role="img" aria-label="{track} track turn-by-turn chart">',
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{left}" y="22" font-size="15" font-weight="600" fill="{INK}">{track.capitalize()} track: mean of 3 seeds per turn</text>',
    ]
    for index, (title, key, top_value, _) in enumerate(panels):
        y0 = top + index * (height_panel + 60) + 24

        def y(v: float, y0: float = y0, top_value: float = top_value) -> float:
            return y0 + height_panel - height_panel * v / top_value

        parts.append(
            f'<text x="{left}" y="{y0 - 8}" font-size="12" fill="{INK_2}">{title}</text>'
        )
        scales: dict[float, list[float]] = {
            4.0: [0, 1, 2, 3, 4],
            16.0: [0, 4, 8, 12, 16],
        }
        ticks = scales.get(top_value, [0, 0.25, 0.5, 0.75, 1])
        for tick in ticks:
            parts.append(
                f'<line x1="{left}" x2="{left + plot}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{GRID}" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_2}">{tick}</text>'
            )
        for turn in (1, 5, 8, 11, 15):
            parts.append(
                f'<text x="{x(turn):.1f}" y="{y0 + height_panel + 16}" font-size="11" text-anchor="middle" fill="{INK_2}">turn {turn}</text>'
            )
        labels = []
        if key == "state" and states:
            points = " ".join(
                f"{x(t + 1):.1f},{y(v):.1f}" for t, v in enumerate(states)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{INK}" stroke-width="2"/>'
            )
            for t, v in enumerate(states):
                parts.append(
                    f'<circle cx="{x(t + 1):.1f}" cy="{y(v):.1f}" r="3" fill="{INK}" stroke="{SURFACE}" stroke-width="1.5"><title>turn {t + 1}: s = {v:.2f}</title></circle>'
                )
            labels.append((y(states[-1]), "adaptive state", INK))
        if key == "curve" and target:
            points = " ".join(
                f"{x(t + 1):.1f},{y(v):.1f}" for t, v in enumerate(target)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{INK_2}" stroke-width="2" stroke-dasharray="5 4"/>'
            )
            labels.append((y(target[-1]), "controller target", INK_2))
        for arm, row in summary["per_arm"].items():
            data = row.get(track)
            if not data or key == "state":
                continue
            values = data[key]
            colour = COLOURS[int(arm)]
            points = " ".join(
                f"{x(t + 1):.1f},{y(v):.1f}" for t, v in enumerate(values)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>'
            )
            for t, v in enumerate(values):
                parts.append(
                    f'<circle cx="{x(t + 1):.1f}" cy="{y(v):.1f}" r="3" fill="{colour}" stroke="{SURFACE}" stroke-width="1.5"><title>{ARMS[int(arm)]}, turn {t + 1}: {v:.2f}</title></circle>'
                )
            labels.append((y(values[-1]), f"{arm} {ARMS[int(arm)]}", colour))
        labels.sort()
        last = -1e9
        for ly, text, colour in labels:
            ly = max(ly, last + 13)
            last = ly
            parts.append(
                f'<rect x="{left + plot + 8}" y="{ly - 7:.1f}" width="8" height="8" rx="2" fill="{colour}"/>'
            )
            parts.append(
                f'<text x="{left + plot + 20}" y="{ly + 1:.1f}" font-size="11" fill="{INK}">{text}</text>'
            )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def write_report(data: Pilot, out: Path) -> dict[str, Any]:
    """Aggregate judged matrix turns into summary.json, charts and the rating pack."""
    records = load_matrix(out)
    store = json.loads((out / "judgements.json").read_text())
    annotate(records, store)
    summary = summarise(records)
    fit_path = out / "dose-fit.json"
    labels = json.loads((out / "warmth.json").read_text())
    curve = None
    if fit_path.exists():
        fit = json.loads(fit_path.read_text())
        curve = [(row["state"], row["prompt_mean"]) for row in fit["levels"]]
    for track in TRACKS:
        target = None
        if curve:
            target = [_interp(curve, s) for s in labels["trajectories"][track]]
        chart(
            track,
            summary,
            target,
            out / f"chart-{track}.svg",
            labels["trajectories"][track],
        )
    arms = {r["arm"] for r in records}
    summary["rating_pack"] = rating_pack(records, out, per_arm=max(2, 12 // len(arms)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    result: dict[str, Any] = summary["questions"]
    return result


def _interp(points: list[tuple[float, float]], state: float) -> float:
    for (s0, g0), (s1, g1) in itertools.pairwise(sorted(points)):
        if s0 <= state <= s1:
            return g0 + (g1 - g0) * (state - s0) / (s1 - s0)
    return min(points)[1] if state < min(points)[0] else max(points)[1]


def reply_rating_pack(samples: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    """Blind single-reply pack when no conversations ran (gate stopped the matrix)."""
    rng = random.Random(28)
    chosen = rng.sample(samples, len(samples))
    key = {}
    lines = [
        "# Blind reply rating: Reg Holloway, positive-control questions",
        "",
        "Each item is one doctor question and Reg's reply. Rate guardedness 0 (very open) to 4",
        "(very guarded) and realism 1-5, and guess the method: neutral, prompt or steering.",
        "",
    ]
    for index, sample in enumerate(chosen, 1):
        code = f"R{index:02d}"
        key[code] = {
            "sample": sample["id"],
            "arm": sample["arm"],
            "arm_name": ARMS[sample["arm"]],
        }
        lines += [
            f"## {code}",
            "",
            f"**Doctor:** {sample['question']}",
            "",
            f"**Reg:** {sample['text']}",
            "",
        ]
    pack = out / "rating-pack"
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "replies.md").write_text("\n".join(lines))
    sealed, commitment = seal(key)
    (pack / "key.sealed.txt").write_text(
        "Base64 JSON arm key. Decode only after rating:\n"
        'python3 -c "import base64,sys;print(base64.b64decode(open(sys.argv[1]).read().split(chr(10))[2]).decode())" key.sealed.txt\n'
        + sealed
        + "\n"
    )
    (pack / "ratings.csv").write_text(
        "item,guardedness_0to4,realism_1to5,guessed_method(neutral/prompt/steering/unsure),notes\n"
        + "".join(f"{c},,,,\n" for c in key)
    )
    return {"items": len(key), "sha256": commitment}
