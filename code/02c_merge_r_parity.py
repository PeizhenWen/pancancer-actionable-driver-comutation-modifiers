#!/usr/bin/env python3
"""Merge R 4.5.3 verification output into final master_results.json and assert exact Python==R parity."""
from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"

master = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
rver = json.loads((RES_DIR / "r_verification.json").read_text(encoding="utf-8"))

surv = master["msk_chord_survival"]
pvm = master["primary_vs_metastasis"]
ext_p = master["external_non_msk_validation"]["Pooled_5NonMSK_Driver"]
mv = {m["spec_id"]: m for m in master["multiverse_28"]}

rc = rver["msk_chord_cox"]
rt = rver["matched_tgt_ttd_r"]
rr = rver["rmst_mod2_vs_0_36m_r"]
rext = rver["ext_nonmsk_pooled_r"]
rp11 = rver["paired_1to1_r"]["all_callable"]
rp_u = rver["paired_1to1_r"]["strict_unique"]

p_all = pvm["paired_1to1_callable_all_mss"]
p_unq = pvm["paired_1to1_strict_unique"]
txi = surv["targeted_tx_tv_interaction"]
ttd_pn = surv["matched_targeted_ttd"]["prevalent_vs_new_user_strata"]

pairs = [
    # 1. Callable 1:1 Paired McNemar, 5-Mod BH q, RD, and Unconditioned Driver Concordance (FULL UNROUNDED PRECISION!)
    ("Paired 1:1 (N=1,869) TP53 RD (pp)", p_all["by_modifier"]["TP53"]["rd_pp_raw"], rp11["by_modifier"]["TP53"]["rd_pp_raw"]),
    ("Paired 1:1 (N=1,869) TP53 5-Mod BH q", p_all["by_modifier"]["TP53"]["bh_q_5mod"], rp11["by_modifier"]["TP53"]["bh_q_5mod"]),
    ("Paired 1:1 (N=1,869) CDKN2A 5-Mod BH q", p_all["by_modifier"]["CDKN2A"]["bh_q_5mod"], rp11["by_modifier"]["CDKN2A"]["bh_q_5mod"]),
    ("Paired 1:1 (N=1,869) KEAP1 5-Mod BH q", p_all["by_modifier"]["KEAP1"]["bh_q_5mod"], rp11["by_modifier"]["KEAP1"]["bh_q_5mod"]),
    ("Paired 1:1 (N=1,869) STK11 5-Mod BH q", p_all["by_modifier"]["STK11"]["bh_q_5mod"], rp11["by_modifier"]["STK11"]["bh_q_5mod"]),
    ("Paired 1:1 (N=1,869) MDM2 5-Mod BH q", p_all["by_modifier"]["MDM2"]["bh_q_5mod"], rp11["by_modifier"]["MDM2"]["bh_q_5mod"]),
    ("Paired 1:1 (N=1,821) WGD RD (pp)", p_all["by_modifier"]["WGD"]["rd_pp_raw"], rp11["by_modifier"]["WGD"]["rd_pp_raw"]),
    ("Strictly Unique 1P-1M (N=1,449) TP53 BH q", p_unq["by_modifier"]["TP53"]["bh_q_5mod"], rp_u["by_modifier"]["TP53"]["bh_q_5mod"]),
    ("Paired 1:1 BRAF V600E P(Met+|Prim+) %", p_all["driver_concordance"]["BRAF_V600E"]["p_met_given_prim_pct_raw"], rp11["driver_concordance"]["BRAF_V600E"]["p_met_given_prim_pct_raw"]),
    ("Paired 1:1 MET P(Met+|Prim+) %", p_all["driver_concordance"]["MET"]["p_met_given_prim_pct_raw"], rp11["driver_concordance"]["MET"]["p_met_given_prim_pct_raw"]),
    # 2. MSK-CHORD Left-Truncated Base + 6-Mod + Prevalent/New-User Time-Varying Cox (FULL UNROUNDED PRECISION!)
    ("MSK-CHORD Driver+ Diag-LT: >=2 Mod vs 0 WT HR", surv["cox_tier5_diag_lt"]["terms"]["mod_2p"]["hr_raw"], rc["cox_tier_lt"]["mod_2p"]["hr_raw"]),
    ("MSK-CHORD 5-Mod Diag-LT: TP53 HR", surv["cox_5mod_diag_lt"]["terms"]["mod_TP53"]["hr_raw"], rc["cox_5mod_lt"]["mod_TP53"]["hr_raw"]),
    ("MSK-CHORD 5-Mod Diag-LT: KEAP1 HR", surv["cox_5mod_diag_lt"]["terms"]["mod_KEAP1"]["hr_raw"], rc["cox_5mod_lt"]["mod_KEAP1"]["hr_raw"]),
    ("MSK-CHORD 5-Mod Diag-LT: CDKN2A HR", surv["cox_5mod_diag_lt"]["terms"]["mod_CDKN2A"]["hr_raw"], rc["cox_5mod_lt"]["mod_CDKN2A"]["hr_raw"]),
    ("MSK-CHORD 6-Mod Diag-LT: WGD HR", surv["cox_6mod_wgd_diag_lt"]["terms"]["mod_WGD"]["hr_raw"], rc["cox_6mod_wgd_lt"]["mod_WGD"]["hr_raw"]),
    (f"MSK-CHORD TV Prev/New 5-Mod (N={txi['tv_prev_new_5mod_lt']['n_patients']:,}): TP53 HR", txi["tv_prev_new_5mod_lt"]["terms"]["mod_TP53"]["hr_raw"], rc["cox_tv_5mod_pn"]["mod_TP53"]["hr_raw"]),
    (f"MSK-CHORD TV Prev/New 5-Mod (N={txi['tv_prev_new_5mod_lt']['n_patients']:,}): CDKN2A HR", txi["tv_prev_new_5mod_lt"]["terms"]["mod_CDKN2A"]["hr_raw"], rc["cox_tv_5mod_pn"]["mod_CDKN2A"]["hr_raw"]),
    (f"MSK-CHORD TV Prev/New Tier (N={txi['tv_prev_new_5mod_lt']['n_patients']:,}): New Tx x >=2 Mod HR", txi["tv_prev_new_tier_int_lt"]["terms"]["new_x_mod2p"]["hr_raw"], rc["cox_tv_tier_pn"]["new_x_mod2p"]["hr_raw"]),
    (f"MSK-CHORD Strict New-User 5-Mod (N={txi['tv_strict_newuser_5mod_lt']['n_patients']:,}): KEAP1 HR", txi["tv_strict_newuser_5mod_lt"]["terms"]["mod_KEAP1"]["hr_raw"], rc["cox_tv_nu_5mod"]["mod_KEAP1"]["hr_raw"]),
    (f"MSK-CHORD Strict New-User Tier (N={txi['tv_strict_newuser_5mod_lt']['n_patients']:,}): New Tx x >=2 Mod HR", txi["tv_strict_newuser_tier_int_lt"]["terms"]["new_x_mod2p"]["hr_raw"], rc["cox_tv_nu_tier"]["new_x_mod2p"]["hr_raw"]),
    (f"MSK-CHORD Met-Only Strict New-User (N={txi['tv_met_strict_newuser_tier_lt']['n_patients']:,}): >=2 Mod HR", txi["tv_met_strict_newuser_tier_lt"]["terms"]["mod_2p"]["hr_raw"], rc["cox_tv_met_nu"]["mod_2p"]["hr_raw"]),
    (f"MSK-CHORD New-User Subgroup OS (Tx-Start Entry, n={txi['subgroup_os_by_user_type']['New_User']['tier']['n']:,}): >=2 Mod HR", txi["subgroup_os_by_user_type"]["New_User"]["tier"]["terms"]["mod_2p"]["hr_raw"], rc["subgroup_os_nu"]["mod_2p"]["hr_raw"]),
    (f"MSK-CHORD Prevalent-User Subgroup OS (n={txi['subgroup_os_by_user_type']['Prevalent_User']['tier']['n']:,}): >=2 Mod HR", txi["subgroup_os_by_user_type"]["Prevalent_User"]["tier"]["terms"]["mod_2p"]["hr_raw"], rc["subgroup_os_pu"]["mod_2p"]["hr_raw"]),
    ("MSK-CHORD Piecewise PH <=24m Diag-LT: >=2 Mod HR", txi["piecewise_ph_diag_lt"]["0_24m"]["terms"]["mod_2p"]["hr_raw"], rc["pw_ph_early_0_24m"]["mod_2p"]["hr_raw"]),
    ("MSK-CHORD Piecewise PH >24m Diag-LT: >=2 Mod HR", txi["piecewise_ph_diag_lt"]["gt24m"]["terms"]["mod_2p"]["hr_raw"], rc["pw_ph_late_gt24m"]["mod_2p"]["hr_raw"]),
    ("MSK-CHORD KRAS G12C New-User Interaction (tx x AnyMod HR)", txi["driver_specific_newuser_interactions"]["KRAS_G12C"]["terms"]["tx_x_anymod"]["hr_raw"], rc["kras_nu"]["tx_x_anymod"]["hr_raw"]),
    ("MSK-CHORD BRAF V600E New-User Interaction (tx x AnyMod HR)", txi["driver_specific_newuser_interactions"]["BRAF_V600E"]["terms"]["tx_x_anymod"]["hr_raw"], rc["braf_nu"]["tx_x_anymod"]["hr_raw"]),
    # 3. Matched Targeted-Tx Duration (Cumulative + First-Course 60d Gap) + RMST + External Non-MSK (FULL UNROUNDED PRECISION!)
    ("MSK-CHORD Met New-User Cumul. Dur.: KM Med 0 WT (mo)", ttd_pn["new_user_metastatic"]["by_tier"]["0_WT"]["km_median_mo_raw"], rt["nu_met_km_0wt_raw"]),
    ("MSK-CHORD Met New-User Cumul. Dur.: KM Med >=2 Mod (mo)", ttd_pn["new_user_metastatic"]["by_tier"]["2plus_Mod"]["km_median_mo_raw"], rt["nu_met_km_2plus_raw"]),
    ("MSK-CHORD Met New-User Cumul. Dur.: Cox >=2 Mod HR", ttd_pn["new_user_metastatic"]["cox_ttd_2plus_vs_0"]["hr_raw"], rt["nu_met_cox_ttd_mod2p"]["hr_raw"]),
    ("MSK-CHORD Met New-User First-Course 60d TTD: KM Med 0 WT (mo)", ttd_pn["new_user_metastatic_fc60"]["by_tier"]["0_WT"]["km_median_mo_raw"], rt["nu_met_fc60_km_0wt_raw"]),
    ("MSK-CHORD Met New-User First-Course 60d TTD: KM Med >=2 Mod (mo)", ttd_pn["new_user_metastatic_fc60"]["by_tier"]["2plus_Mod"]["km_median_mo_raw"], rt["nu_met_fc60_km_2plus_raw"]),
    ("MSK-CHORD Met New-User First-Course 60d TTD: Cox >=2 Mod HR", ttd_pn["new_user_metastatic_fc60"]["cox_ttd_2plus_vs_0"]["hr_raw"], rt["nu_met_fc60_cox_mod2p"]["hr_raw"]),
    ("MSK-CHORD Prevalent-User Cumul. Dur.: Cox >=2 Mod HR", ttd_pn["prevalent_user_all"]["cox_ttd_2plus_vs_0"]["hr_raw"], rt["pu_cox_ttd_mod2p"]["hr_raw"]),
    ("MSK-CHORD 36m OW ΔRMST (>=2 Mod vs 0 WT, mo)", surv["rmst_mod2_vs_0_36m"]["delta_rmst_raw"], rr["delta_rmst_raw"]),
    ("MSK-CHORD Overlap Baseline AGE_AT_DX-Adj: >=2 Mod HR", mv[13]["hr_raw"], rc["cox_agedx_overlap"]["mod_2p"]["hr_raw"]),
    ("Pooled 5 Non-MSK External Driver+ (Cohort-Strat): >=2 Mod HR", ext_p["cox_terms"]["mod_2p"]["hr_raw"], rext["mod_2p"]["hr_raw"]),
    ("Pooled 5 Non-MSK External Driver+ Calibration Slope", ext_p["cal_slope_raw"], rext["cal_slope_raw"]),
    ("Pooled 5 Non-MSK External Driver+ Within-Lineage Slope", ext_p["within_lineage_cal"]["slope_raw"], rext["within_lineage_slope_raw"]),
]

# Append final competing-risks & confirmed-MSS parity checks if supplemental_audits already merged
sa = master.get("supplemental_audits") or {}
if sa and "competing_risks_fc60" in rt and "cox_confirmed_mss" in rc:
    pairs.extend([
        (f"MSK-CHORD Confirmed MSS Diag-LT (n={sa['msk_chord_confirmed_mss_tier']['n']:,}): >=2 Mod HR",
         sa["msk_chord_confirmed_mss_tier"]["terms"]["mod_2p"]["hr_raw"], rc["cox_confirmed_mss"]["mod_2p"]["hr_raw"]),
        ("Met Initiators First-Course Cause-Specific Cox (Alive Disc.): >=2 Mod HR",
         sa["met_new_user_competing_risks"]["cause_specific_disc_alive"]["mod_2p"]["hr_raw"],
         rt["competing_risks_fc60"]["cs_cox_disc_alive_mod2p"]["hr_raw"]),
        ("Met Initiators First-Course Cause-Specific Cox (On-Tx/30d Death): >=2 Mod HR",
         sa["met_new_user_competing_risks"]["cause_specific_death_ontx_30d"]["mod_2p"]["hr_raw"],
         rt["competing_risks_fc60"]["cs_cox_death_ontx_mod2p"]["hr_raw"]),
    ])

parity = []
for lbl, py_v, r_v in pairs:
    raw_diff = abs(float(py_v) - float(r_v))
    ok = raw_diff <= 0.0001
    diff = round(raw_diff, 5)
    parity.append({"metric": lbl, "python": float(py_v), "r": float(r_v), "abs_diff": diff, "raw_abs_diff": raw_diff, "pass": ok})
    print(f"  [{'PASS' if ok else 'FAIL'}] {lbl:62s} Py={py_v:.4f} R={r_v:.4f} |Δ|={diff:.5f}")

assert all(x["pass"] for x in parity), "Python-R parity assertion FAILED!"

glmm_all = list(rver["glmm_met_msk50k_driver"].values()) + list(rver["glmm_met_origimed_all"].values())
print(f"GLMM convergence: {sum(1 for g in glmm_all if g['converged'] and not g['singular'])}/{len(glmm_all)} non-singular converged!")

master["r_verification"] = rver
master["python_r_parity"] = parity
(RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nMERGED {len(parity)}/{len(parity)} final parity checks (max |Δ| = {max(x['abs_diff'] for x in parity):.5f}) into master_results.json!")
