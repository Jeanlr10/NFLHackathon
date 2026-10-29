"""LaTeX tables for the course-report supplement, generated from results/ so no number is typed by hand.

Run: uv run python -m src.report_tables   (writes reports/course/tables/*.tex)
"""
import json

from src import io

RES = io.ROOT / "results"
OUT = io.ROOT / "reports" / "course" / "tables"
SETS = [("enet", "B"), ("enet", "B+C"), ("enet", "B+C_noflags"), ("enet", "B+F"), ("enet", "B+E"),
        ("lgbm", "B"), ("lgbm", "B+F")]
SET_NAME = {"B": "$B$", "B+C": "$B{+}C$", "B+C_noflags": "$B{+}C$, no flags", "B+F": "$B{+}F$", "B+E": "$B{+}E$"}
LEARNER = {"enet": "Elastic net", "lgbm": "LightGBM"}
OUTCOME = {"first_step_accel": "First-step acceleration", "player_get_off": "Get-off time",
           "break_speed": "Break speed", "break_accel": "Break acceleration", "tackle_any": "Tackle rate"}
FAMILY = {"start": "Start", "cod": "Change of direction", "efficiency": "Efficiency"}
FEATURE = {"start_accel": "start acceleration", "t_2yd": "time to 2 yd", "t_5yd": "time to 5 yd",
           "peak_decel": "peak deceleration", "cut_entry_speed": "cut entry speed", "cut_speed_kept": "cut speed kept",
           "cut_exit_accel": "cut exit acceleration", "path_eff": "path efficiency", "peak_speed": "peak speed",
           "duration": "duration"}
MEASURE = {"forty": "40", "ten_yd_split": "10-yd split", "three_cone": "3-cone", "short_shuttle": "shuttle",
           "vertical": "vertical", "broad_jump": "broad jump", "bench_reps": "bench", "combine_height": "height",
           "combine_weight": "weight"}


DRILL = {"BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION": "backpedal-45", "FORTY_YARD_DASH": "40-yd dash",
         "LINE_DRILL": "line drill", "PASS_RUSH_DRILL": "pass-rush drill", "SHORT_ZONE_BREAKS": "short-zone breaks",
         "PASS_RUSH_DROP": "pass-rush drop", "GAUNTLET_DRILL": "gauntlet"}


def f(x, d=3, sign=True) -> str:
    if x is None:
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"  # no "-0.000"
    return "$" + s + "$"


def ci(c) -> str:
    return f"$[{c[0]:.3f}, {c[1]:.3f}]$"


def tex(name: str, body: list[str], cols: str, header: str) -> None:
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule", *body, "\\bottomrule",
             "\\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def model_tables(study: str, res: str, outcomes: list[str]) -> None:
    cv = json.loads((RES / res / "models_val.json").read_text())["metrics"]
    te = json.loads((RES / res / "final.json").read_text())["outcomes"]
    body = []
    for o in outcomes:
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{OUTCOME[o]}}}}} \\\\")
        for l, s in SETS:
            c, t = cv[o][l][s], te[o]["models"][l][s]
            gain = s != "B"
            body.append(" & ".join([f"{LEARNER[l]} {SET_NAME[s]}", f(c["r2_mean"]), f(c.get("gain_r2_mean")) if gain else "--",
                                    f"{c['repeats_gain_gt0']}/10" if gain else "--", f(t["r2"]),
                                    f(t.get("gain_r2")) if gain else "--", ci(t["gain_ci"]) if gain else "--"]) + " \\\\")
    tex(f"models_{study}", body, "lrrrrrl",
        "Model & CV $R^2$ & CV $\\Delta R^2$ & Gain $>0$ & Test $R^2$ & Test $\\Delta R^2$ & 95\\% CI")


def family_tables() -> None:
    body = []
    fp = json.loads((RES / "final.json").read_text())["family_permutation"]["families"]
    for k, v in fp.items():
        body.append(f"1 (DL) & First-step acceleration & {FAMILY[k]} & {f(v['cv_r2_observed'], 4)} & "
                    f"{f(v['null_mean'], 4)} & {f(v['p'], 3, False)} & {f(v['p_holm'], 2, False)} \\\\")
    fp = json.loads((RES / "db" / "final.json").read_text())["family_permutation"]
    for o in ("break_speed", "break_accel", "tackle_any"):
        for k, v in fp[o]["families"].items():
            body.append(f"2 (DB) & {OUTCOME[o]} & {FAMILY[k]} & {f(v['cv_r2_observed'], 4)} & "
                        f"{f(v['null_mean'], 4)} & {f(v['p_raw'], 3, False)} & {f(v['p_holm_9'], 2, False)} \\\\")
    tex("families", body, "lllrrrr", "Study & Outcome & Family & Observed CV $R^2$ & Null mean & $p$ & Holm $p$")


def conformal_table() -> None:
    body = []
    for study, res, outs, keys in (
            ("1 (DL)", "", ["first_step_accel"], [("abstention_cvp", "CV+, training-CV threshold"),
                                                  ("abstention_nsp_exploratory", "normalized, training-CV threshold")]),
            ("2 (DB)", "db", ["break_speed", "break_accel", "tackle_any"],
             [("abstention_cvp_test_width_primary", "CV+, test-width threshold (primary)"),
              ("abstention_cvp_train_cv_threshold", "CV+, training-CV threshold"),
              ("abstention_nsp_test_width", "normalized, test-width threshold"),
              ("abstention_nsp_train_cv_threshold", "normalized, training-CV threshold")])):
        te = json.loads((RES / res / "final.json").read_text())["outcomes"]
        for o in outs:
            c = te[o]["conformal"]["enet B+C"]
            for k, name in keys:
                a = c[k]
                body.append(f"{study} & {OUTCOME[o]} & {name} & {a['kept']} & {a['abstained']} & "
                            f"{f(a['mae_kept'], 3, False)} & {f(a['mae_abstained'], 3, False)} \\\\")
            body.append(f"{study} & {OUTCOME[o]} & CV+ coverage 80\\%/90\\% & \\multicolumn{{4}}{{l}}"
                        f"{{{c['cvp_0.8']['coverage']:.2f} / {c['cvp_0.9']['coverage']:.2f}; bust AUC "
                        f"{c['bust']['auc']:.2f}}} \\\\")
    tex("abstention", body, "lllrrrr", "Study & Outcome & Rule & Kept & Abstained & MAE kept & MAE abstained")


def reliability_table() -> None:
    rr = json.loads((RES / "explore" / "reliability_overlap.json").read_text())
    body = []
    for cell, v in rr["cells"].items():
        fs = {k: r for k, r in v["features"].items() if "retest" in r and "overlap" in r}
        if not fs:
            continue
        pos, drill = cell.split("|")
        dn = DRILL[drill]
        for i, (k, r) in enumerate(fs.items()):
            lab = f"{pos}, {dn} ($n={r['retest_n']}$)" if i == 0 else ""
            mark = "$^\\ast$" if r.get("reliable_and_new") else ""
            body.append(f"{lab} & {FEATURE[k]}{mark} & {r['retest']:.3f} & [{r['retest_ci'][0]:.3f}, "
                        f"{r['retest_ci'][1]:.3f}] & {r['overlap']:.3f} & {MEASURE[r['overlap_with']]} \\\\")
        body.append("\\addlinespace[2pt]")
    head = ("\\toprule\nPosition, drill & Feature & Retest $\\rho$ & 95\\% CI & Overlap & With \\\\\n"
            "\\midrule\n")
    cap = ("\\caption{Study~3b: retest reliability (first two attempts) and overlap with stopwatch and size measures. "
           "Retest CIs come from 1{,}000 bootstrap draws of prospects.}\\label{tab:rr}\\\\\n")
    lt = ["\\begin{longtable}{llrlrl}", cap + head + "\\endfirsthead", head + "\\endhead", *body[:-1],
          "\\bottomrule", "\\end{longtable}"]
    (OUT / "reliability.tex").write_text("\n".join(lt) + "\n")


def leads_table() -> None:
    ld = json.loads((RES / "explore" / "leads.json").read_text())["leads"]
    body = []
    for key, r in ld.items():
        pos, drill, feat = key.split("|")
        name = f"{pos} {DRILL[drill]}, {FEATURE[feat]}"
        act = r.get("parts", {}).get("active", {}).get("retest")
        body.append(f"{name} & {r['retest']:.3f} & {r['eta2_day']:.3f} & {r['eta2_year']:.3f} & "
                    f"{r['retest_day_demeaned']:.3f} & {'--' if act is None else f'{act:.3f}'} & "
                    f"{r['c4_cv_r2_all_measures']:.3f} \\\\")
    tex("leads", body, "lrrrrrr",
        "Feature & Retest & $\\eta^2$ day & $\\eta^2$ year & Retest within day & Active-time retest & $R^2$ from measures")


SPLIT_DRILL = {"FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "wave", "FOUR_BAG_AGILITY_DRILL": "four-bag",
               "RUN_THE_HOOP_DRILL": "hoop", "BODY_CONTROL_DRILL": "body control", "RUN_AND_CLUB_DRILL": "run-and-club",
               "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL": "backpedal-90", "W_DRILL": "W", "BOX_DRILL": "box",
               "GAUNTLET_DRILL": "gauntlet", "TERYL_AUSTIN_DRILL_1": "Teryl Austin 1", "TERYL_AUSTIN_DRILL_2": "Teryl Austin 2"}


def split_table() -> None:
    """Study 3d. Features whose corrected CI upper bound is below 0 are marked 'split not valid' and show no Spearman-Brown value (DECISIONS)."""
    sh = json.loads((RES / "explore" / "split_half.json").read_text())["primary"]
    body = []
    for key, r in sh.items():
        pos, drill = key.split("|")
        name = f"{pos} {SPLIT_DRILL[drill]}"
        if all(v["day_demeaned"] is None for v in r["features"].values()):
            body.append(f"{name} & \\multicolumn{{5}}{{l}}{{not testable: {r['n_prospects_2plus_cuts']} prospects with "
                        f"2+ cuts (30 needed)}} \\\\")
            continue
        for i, (k, v) in enumerate(r["features"].items()):
            d = v["day_demeaned"]
            valid = d["sb_ci"][1] >= 0   # post hoc rule: CI upper bound below 0 means the split is not valid
            cls = ("split not valid" if not valid else "consistent, new" if v["consistent_and_new"]
                   else "consistent, redundant" if v["consistent"] else "not consistent")
            body.append(" & ".join([name if i == 0 else "", FEATURE[k.replace("cut_", "cut_")], str(d["n"]), f(d["rho"], 2),
                                    f(d["sb"], 2) if valid else "--",
                                    ci(d["sb_ci"]) if valid else "--", f"{v['overlap']:.2f}", cls]) + " \\\\")
        body.append("\\addlinespace[2pt]")
    head = ("\\toprule\nDrill & Feature & $n$ & $\\rho$ & Corrected & 95\\% CI & Overlap & Reading \\\\\n\\midrule\n")
    cap = ("\\caption{Study~3d: odd-vs-even cut split-half consistency, each half demeaned by combine day. "
           "Corrected = Spearman--Brown. A split is not valid when the upper bound of the corrected CI is below 0 (post hoc rule).}"
           "\\label{tab:split}\\\\\n")
    lt = ["\\begin{longtable}{llrrrlrl}", cap + head + "\\endfirsthead", head + "\\endhead", *body[:-1],
          "\\bottomrule", "\\end{longtable}"]
    (OUT / "split_half.tex").write_text("\n".join(lt) + "\n")


def g(st: dict) -> str:
    """Gain with the number of CV repeats above 0, e.g. $+0.017$ (9/10)."""
    return f"{f(st['mean'])} ({st['repeats_gt0']}/10)"


def feedback_tables() -> None:
    """Study 4 (exploratory). Main report: DL first step and DB break acceleration. Supplement: every outcome."""
    fb = json.loads((RES / "explore" / "feedback.json").read_text())
    pick = [("dl", "first_step_accel"), ("db", "break_accel")]

    def rows(s, o, with_n=False):
        r = fb[s]
        a, d, b = r["A_no_draft"][o], r["D_rookie"][o], r["B_by_class"][o]
        out = {"Draft position, $R^2(B)-R^2(B_{nd})$": g(a["draft_value"]),
               "Tracking gain without draft, $B_{nd}{+}C$ vs.\\ $B_{nd}$": g(a["tracking_gain_on_B_nd"]),
               "Rookie season only, $B{+}C$ vs.\\ $B$": g(d["gain"])}
        for y in ("2023", "2024", "2025"):
            out[f"Draft class {y}, $B{{+}}C$ vs.\\ $B$"] = g(b[y]["gain"]) + (f", $n={b[y]['n']}$" if with_n else "")
        c = r["C_scaled_cod"]
        if c["outcome"] == o:
            out["Raw change-of-direction composite, $B{+}$CoD vs.\\ $B$"] = g(c["gain_raw"])
            out["Scaled change-of-direction composite vs.\\ $B$"] = g(c["gain_scaled"])
            out["Scaled minus raw change-of-direction composite"] = g(c["scaled_minus_raw"])
        return out

    main = [rows(s, o) for s, o in pick]
    body = [f"{k} & {main[0][k]} & {main[1][k]} \\\\" for k in main[0]]
    tex("feedback", body, "lll", "Check & DL first-step acceleration & DB break acceleration")
    body = []
    for s in ("dl", "db"):
        for o in fb[s]["A_no_draft"]:
            r = rows(s, o, with_n=True)
            d = fb[s]["D_rookie"][o]
            sh = d["split_half_rookie"]
            body.append(f"\\multicolumn{{2}}{{l}}{{\\textit{{{'Study 1 (DL)' if s == 'dl' else 'Study 2 (DB)'}, {OUTCOME[o]}}}}} \\\\")
            body += [f"{k} & {v} \\\\" for k, v in r.items()]
            n_r, n_f = sum(d["n_eligible_by_class"].values()), sum(d["n_full_window_by_class"].values())
            rel = "--" if sh["sb"] is None else f"{sh['sb']:.2f} [{sh['ci'][0]:.2f}, {sh['ci'][1]:.2f}]"
            body.append(f"Rookie window: prospects, reliability & {n_r} of {n_f}; {rel} \\\\")
    head = "\\toprule\nCheck & Gain (CV repeats $>0$) \\\\\n\\midrule\n"
    cap = "\\caption{Study~4 checks for every outcome (training CV; exploratory).}\\label{tab:fb}\\\\\n"
    lt = ["\\begin{longtable}{ll}", cap + head + "\\endfirsthead", head + "\\endhead", *body, "\\bottomrule",
          "\\end{longtable}"]
    (OUT / "feedback_all.tex").write_text("\n".join(lt) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model_tables("dl", "", ["first_step_accel", "player_get_off"])
    model_tables("db", "db", ["break_speed", "break_accel", "tackle_any"])
    family_tables()
    conformal_table()
    reliability_table()
    leads_table()
    feedback_tables()
    split_table()
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
