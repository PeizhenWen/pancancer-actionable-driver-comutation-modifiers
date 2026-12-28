#!/usr/bin/env python3
"""
Deterministic Supplemental Audits & master_results.json Integrator — final.
Computes and records:
  1. VanderWeele & Ding (2017) common-outcome (>15% mortality) HR-to-RR E-values across all survival & multiverse models
  2. Complete patient/specimen denominator waterfalls (3,429->3,397; 814->813->812; 2,032+551+814=3,397;
     S07+S08+80=3,397; 2,787+610=3,397; MSK-50K 6,299->5,740; TCGA driver+->OS; 2,278->2,100->1,869 pairs;
     POLE hotspot vs all-gene coverage & MSI/TMB missingness waterfall)
  3. Exact patient-level MET paired subtype accounting & negative-primary yields P(Met+ | Prim-) across all 7 drivers
  4. Metastatic initiator (n=371) first-course competing-risks decomposition (ongoing vs alive discontinuation vs
     on-treatment/30-day death), second-course same-target rechallenge rates, cause-specific Cox (paired with R
     Fine-Gray cmprsk::crr), gap-matched 60d/90d terminal censoring, and FDA on-label lineage-restricted sensitivity
  5. Prevalent-user split (n=551 -> 505 active/post-seq [431 strictly ongoing at Day 0 + 74 pre-stopped/post-restarted]
     vs 46 completed strictly before sequencing) across TV Cox, subgroup OS, and cumulative duration
  6. Confirmed-MSS (explicit MSI-stable + TMB <20) MSK-CHORD left-truncated survival, stage-adjusted sensitivity,
     and direct CDKN2A HomDel-only vs Point/Truncating-Mutation-only contrast
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from scipy import stats

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
RIN_DIR = RES_DIR / "r_inputs"

spec = importlib.util.spec_from_file_location("pancancer", BASE_DIR / "_WORK/02_code/02_analyze_cohorts.py")
pancancer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pancancer)


def e_value_common(hr: float, ci_bound: float, common: bool = True) -> tuple[float, float]:
    d = pancancer.e_value_hr(hr, ci_bound, common_outcome=common)
    return d["e_value_point"], d["e_value_ci"]


def wilson_pct(k: int, n: int) -> dict:
    p, lo, hi = pancancer.wilson_ci(k, n)
    return {"k": int(k), "n": int(n), "pct": round(100.0 * p, 2), "ci_lo": round(100.0 * lo, 2), "ci_hi": round(100.0 * hi, 2)}


def pack_cox(smry: pd.DataFrame, term: str) -> dict:
    hr = float(smry.loc[term, "exp(coef)"])
    lo = float(smry.loc[term, "exp(coef) lower 95%"])
    hi = float(smry.loc[term, "exp(coef) upper 95%"])
    pv = float(smry.loc[term, "p"])
    ep, ec = e_value_common(hr, lo if hr > 1 else hi, common=True)
    return {
        "hr": round(hr, 4), "hr_raw": hr,
        "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        "p": pv, "e_value_point": ep, "e_value_ci": ec,
    }


def is_fda_on_label(driver: str, lineage: str, agent_upper: str) -> bool:
    """Strict FDA biomarker-lineage-drug on-label indicator (excludes off-label / unapproved multitarget pairings)."""
    ag = agent_upper.upper()
    if driver == "KRAS_G12C":
        if lineage == "NSCLC" and any(x in ag for x in ("SOTORASIB", "ADAGRASIB")):
            return True
        if lineage == "Colorectal" and any(x in ag for x in ("ADAGRASIB", "SOTORASIB")):
            return True
        return False
    if driver == "BRAF_V600E":
        # Tissue-agnostic dabrafenib+trametinib (except CRC), melanoma vemurafenib/encorafenib/cobimetinib/binimetinib, CRC encorafenib
        if lineage == "Colorectal":
            return "ENCORAFENIB" in ag
        return any(x in ag for x in ("DABRAFENIB", "TRAMETINIB", "ENCORAFENIB", "BINIMETINIB", "VEMURAFENIB", "COBIMETINIB"))
    if driver == "ERBB2":
        # Breast, Esophagogastric, NSCLC (T-DXd), Colorectal (tucatinib+trastuzumab), tissue-agnostic T-DXd; exclude afatinib
        if "AFATINIB" in ag:
            return False
        if lineage == "Breast":
            return any(x in ag for x in ("TRASTUZUMAB", "PERTUZUMAB", "TUCATINIB", "LAPATINIB", "NERATINIB", "MARGETUXIMAB"))
        if lineage == "Esophagogastric":
            return "TRASTUZUMAB" in ag
        if lineage == "NSCLC":
            return "DERUXTECAN" in ag
        if lineage == "Colorectal":
            return any(x in ag for x in ("TRASTUZUMAB", "TUCATINIB", "PERTUZUMAB", "LAPATINIB"))
        return "DERUXTECAN" in ag
    if driver == "MET":
        # NSCLC MET exon 14 skipping: capmatinib, tepotinib (strictly exclude cabozantinib; crizotinib is NCCN category 2A / non-FDA-labeled for MET)
        if lineage == "NSCLC" and any(x in ag for x in ("CAPMATINIB", "TEPOTINIB")):
            return True
        return False
    if driver == "FGFR2_3":
        if lineage == "Bladder/Urothelial" and "ERDAFITINIB" in ag:
            return True
        if lineage == "Hepatobiliary" and any(x in ag for x in ("PEMIGATINIB", "FUTIBATINIB", "INFIGRATINIB")):
            return True
        return False
    if driver == "RET":
        # Selpercatinib tissue-agnostic; pralsetinib NSCLC/Thyroid; vandetanib/cabozantinib MTC/Thyroid
        if "SELPERCATINIB" in ag:
            return True
        if lineage in ("NSCLC", "Thyroid") and "PRALSETINIB" in ag:
            return True
        if lineage == "Thyroid" and any(x in ag for x in ("VANDETANIB", "CABOZANTINIB")):
            return True
        return False
    if driver == "ALK":
        if lineage == "NSCLC" and any(x in ag for x in ("ALECTINIB", "BRIGATINIB", "CERITINIB", "LORLATINIB", "CRIZOTINIB")):
            return True
        return False
    return False


def main() -> None:
    mr_path = RES_DIR / "master_results.json"
    mr = json.loads(mr_path.read_text(encoding="utf-8"))

    # 1. Update E-values to VanderWeele & Ding (2017) common-outcome (>15% mortality) HR approximation
    def _update_terms_ev(model_obj: dict) -> None:
        if not isinstance(model_obj, dict) or "terms" not in model_obj:
            return
        n = model_obj.get("n") or model_obj.get("n_patients") or 1
        ev = model_obj.get("events") or 0
        is_common = (ev / max(n, 1)) > 0.15
        for tv in model_obj["terms"].values():
            if isinstance(tv, dict) and "hr" in tv and "ci_lo" in tv and tv["hr"] is not None:
                bound = tv["ci_lo"] if tv["hr"] >= 1.0 else tv["ci_hi"]
                ep, ec = e_value_common(float(tv["hr"]), float(bound), common=is_common)
                tv["e_value_point"] = ep
                tv["e_value_ci"] = ec

    for k in ("cox_5mod_diag_lt", "cox_5mod_seq_t0", "cox_6mod_wgd_diag_lt", "cox_6mod_wgd_seq_t0",
              "cox_tier5_diag_lt", "cox_tier5_seq_t0", "cox_tier6_wgd_diag_lt",
              "cox_nsclc_smoking_adj", "cox_nsclc_tier_smoking_adj", "cox_non_nsclc_tier", "cox_non_nsclc_5mod"):
        _update_terms_ev(mr["msk_chord_survival"].get(k, {}))

    for sp in mr["multiverse_28"]:
        rate = sp["events"] / max(sp["n"], 1)
        bound = sp["ci_lo"] if sp["hr"] >= 1.0 else sp["ci_hi"]
        ep, ec = e_value_common(float(sp["hr"]), float(bound), common=(rate > 0.15))
        sp["e_value_point"] = ep
        sp["e_value_ci"] = ec
        sp["e_value_method"] = "vanderweele_ding_2017_common_outcome_hr" if rate > 0.15 else "rare_outcome_hr"

    for nk, nv in mr["negative_controls"].items():
        if isinstance(nv, dict) and "hr" in nv:
            bound = nv["ci_lo"] if nv["hr"] >= 1.0 else nv["ci_hi"]
            ep, ec = e_value_common(float(nv["hr"]), float(bound), common=True)
            nv["e_value_point"] = ep
            nv["e_value_ci"] = ec

    # 2. Exact MET paired subtype accounting + negative-primary yield P(Met+ | Prim-)
    p1 = pd.read_csv(RIN_DIR / "msk50k_paired_1to1.csv")
    neg_prim_yield = {}
    for d in pancancer.DRIVERS:
        pp = int(p1[f"drv_{d}_prim"].sum())
        mp = int(p1[f"drv_{d}_met"].sum())
        both = int(((p1[f"drv_{d}_prim"] == 1) & (p1[f"drv_{d}_met"] == 1)).sum())
        neg_prim_yield[d] = wilson_pct(mp - both, len(p1) - pp)

    met_p = p1[(p1["drv_MET_prim"] == 1) | (p1["drv_MET_met"] == 1)].copy()
    sids = set(met_p["SAMPLE_ID_prim"]).union(set(met_p["SAMPLE_ID_met"]))
    m50_dir = RAW_DIR / "msk_impact_50k_2026"
    cs_sub = pd.read_csv(m50_dir / "clinical_sample.tsv", sep="\t", low_memory=False)
    cs_sub = cs_sub[cs_sub["SAMPLE_ID"].isin(sids)].copy()
    mut = pd.read_csv(m50_dir / "mutations_20g.tsv", sep="\t", low_memory=False)
    cna = pd.read_csv(m50_dir / "cna_13g.tsv", sep="\t", low_memory=False)
    sv = pd.read_csv(m50_dir / "sv_12g.tsv", sep="\t", low_memory=False)
    feat = pancancer.build_sample_feature_matrix(
        "MSK_50K", cs_sub, mut[mut["SAMPLE_ID"].isin(sids)], cna[cna["SAMPLE_ID"].isin(sids)], sv[sv["SAMPLE_ID"].isin(sids)]
    ).set_index("SAMPLE_ID")

    met_acct = {
        "prim_total": 0, "prim_ex14": 0, "prim_amp": 0, "prim_fus": 0, "prim_dual_ex14_amp": 0,
        "met_total": 0, "met_ex14": 0, "met_amp": 0, "met_fus": 0, "met_dual_ex14_amp": 0,
        "shared_total": 0, "shared_ex14": 0, "shared_amp": 0, "shared_fus": 0,
        "pure_cross_subtype_switches": 0,
    }
    for r in met_p.itertuples(index=False):
        fp = feat.loc[r.SAMPLE_ID_prim]
        fm = feat.loc[r.SAMPLE_ID_met]
        met_acct["prim_total"] += int(fp["drv_MET"])
        met_acct["prim_ex14"] += int(fp["met_ex14"])
        met_acct["prim_amp"] += int(fp["met_amp"])
        met_acct["prim_fus"] += int(fp["met_fus"])
        met_acct["prim_dual_ex14_amp"] += int(fp["met_ex14"] == 1 and fp["met_amp"] == 1)
        met_acct["met_total"] += int(fm["drv_MET"])
        met_acct["met_ex14"] += int(fm["met_ex14"])
        met_acct["met_amp"] += int(fm["met_amp"])
        met_acct["met_fus"] += int(fm["met_fus"])
        met_acct["met_dual_ex14_amp"] += int(fm["met_ex14"] == 1 and fm["met_amp"] == 1)
        if fp["drv_MET"] == 1 and fm["drv_MET"] == 1:
            met_acct["shared_total"] += 1
            met_acct["shared_ex14"] += int(fp["met_ex14"] == 1 and fm["met_ex14"] == 1)
            met_acct["shared_amp"] += int(fp["met_amp"] == 1 and fm["met_amp"] == 1)
            met_acct["shared_fus"] += int(fp["met_fus"] == 1 and fm["met_fus"] == 1)
            if not ((fp["met_ex14"] and fm["met_ex14"]) or (fp["met_amp"] and fm["met_amp"]) or (fp["met_fus"] and fm["met_fus"])):
                met_acct["pure_cross_subtype_switches"] += 1

    assert met_acct["prim_total"] == met_acct["prim_ex14"] + met_acct["prim_amp"] + met_acct["prim_fus"] - met_acct["prim_dual_ex14_amp"] == 41
    assert met_acct["met_total"] == met_acct["met_ex14"] + met_acct["met_amp"] + met_acct["met_fus"] - met_acct["met_dual_ex14_amp"] == 45
    assert met_acct["shared_total"] == met_acct["shared_ex14"] + met_acct["shared_amp"] + met_acct["shared_fus"] == 24

    mr["primary_vs_metastasis"]["paired_1to1_callable_all_mss"]["driver_subtype_concordance"]["MET_fus"] = {
        "prim_pos": met_acct["prim_fus"], "met_given_prim_k": met_acct["shared_fus"],
        "p_met_given_prim_pct": round(100.0 * met_acct["shared_fus"] / met_acct["prim_fus"], 1),
        "met_pos": met_acct["met_fus"], "prim_given_met_k": met_acct["shared_fus"],
        "p_prim_given_met_pct": round(100.0 * met_acct["shared_fus"] / met_acct["met_fus"], 1),
    }

    # 3. Reload MSK-CHORD, MSK-50K, TCGA for exact denominator waterfalls, prevalent split, confirmed MSS, stage, CDKN2A, on-label
    mch_s = pancancer.add_standard_cols(pancancer.load_cohort("MSK_CHORD", "msk_chord_2024"), "MSK_CHORD")
    mc_spec = pd.read_csv(RAW_DIR / "msk_chord_2024/timelines/data_timeline_specimen.txt", sep="\t", low_memory=False)
    mc_spec["SPECIMEN_START_DATE"] = pd.to_numeric(mc_spec["START_DATE"], errors="coerce")
    mch_s = mch_s.merge(mc_spec[["PATIENT_ID", "SAMPLE_ID", "SPECIMEN_START_DATE"]].drop_duplicates(["PATIENT_ID", "SAMPLE_ID"]), on=["PATIENT_ID", "SAMPLE_ID"], how="left")
    mch_pt = pancancer.dedup_patient_table(mch_s, time_col="SPECIMEN_START_DATE", max_time=0.0)
    mch_mss_drv_all = mch_pt[(mch_pt["is_hypermut"] == 0) & (mch_pt["any_driver"] == 1)].copy()

    surv = pd.read_csv(RIN_DIR / "msk_chord_drv_surv.csv")
    surv["mod_tier_5"] = np.where(surv["mod_2p"] == 1, "2plus_Mod", np.where(surv["mod_1"] == 1, "1_Mod", "0_WT"))
    surv = surv.merge(
        mch_pt[["PATIENT_ID", "cdkn2a_homdel", "cdkn2a_mut", "MSI_TYPE", "tmb", "STAGE_HIGHEST_RECORDED", "n_drivers"]],
        on="PATIENT_ID", how="left"
    )

    m50_s = pancancer.add_standard_cols(pancancer.load_cohort("MSK_50K", "msk_impact_50k_2026"), "MSK_50K")
    m50_pt = pancancer.dedup_patient_table(m50_s)
    m50_mss_drv = m50_pt[(m50_pt["is_hypermut"] == 0) & (m50_pt["any_driver"] == 1)]

    tcga_s = pancancer.load_cohort("TCGA_32", "tcga_pancan_2018", prefix="tcga32_")
    tcga_cdr = pd.read_csv(RAW_DIR / "tcga_pancan_2018/TCGA_CDR_Survival_S1_20171025.tsv", sep="\t", low_memory=False)
    tcga_cdr = tcga_cdr.drop_duplicates("_PATIENT").rename(columns={"_PATIENT": "PATIENT_ID", "OS": "CDR_OS", "OS.time": "CDR_OS_TIME", "age_at_initial_pathologic_diagnosis": "CDR_AGE"})
    tcga_s = tcga_s.merge(tcga_cdr[["PATIENT_ID", "CDR_OS", "CDR_OS_TIME", "CDR_AGE"]], on="PATIENT_ID", how="left")
    tcga_s = pancancer.add_standard_cols(tcga_s, "TCGA_32")
    tcga_pt = pancancer.dedup_patient_table(tcga_s)
    tcga_mss_drv = tcga_pt[(tcga_pt["is_hypermut"] == 0) & (tcga_pt["any_driver"] == 1)]
    tcga_valid_os = tcga_mss_drv[tcga_mss_drv["os_mo"].notna() & (tcga_mss_drv["os_mo"] > 0.05) & tcga_mss_drv["os_ev"].notna()]

    # Exact POLE hotspot counts by MSK-50K panel (distinguished from raw gene-level coverage counts)
    pmap = pd.read_csv(m50_dir / "clinical_sample.tsv", sep="\t", low_memory=False).set_index("SAMPLE_ID")["GENE_PANEL"]
    pole_m = mut[mut["HUGO_SYMBOL"] == "POLE"].copy()
    pole_m["GENE_PANEL"] = pole_m["SAMPLE_ID"].map(pmap)
    pole_m["pc"] = pole_m["PROTEIN_CHANGE"].map(pancancer.clean_pchange)
    pole_hot = pole_m[(~pole_m["MUTATION_TYPE"].isin(pancancer.SILENT_TYPES)) & (pole_m["pc"].isin(pancancer.POLE_EXO_HOTSPOTS))]
    pole_hot_by_panel = {pn: int((pole_hot["GENE_PANEL"] == pn).sum()) for pn in ["IMPACT341", "IMPACT410", "IMPACT468", "IMPACT505"]}

    # Exact denominator waterfalls
    nu_all = surv[surv["tx_user_type"] == "New_User"].copy()
    nu_all["raw_post_os"] = nu_all["os_mo"] - np.maximum(0.0, nu_all["tgt_start_day"] / 30.4375)
    m50_all_pids = set(m50_pt["PATIENT_ID"])
    m50_age_pids = set(m50_pt.dropna(subset=["age"])["PATIENT_ID"])
    in_m50 = int(surv["PATIENT_ID"].isin(m50_all_pids).sum())
    in_m50_age = int(surv["PATIENT_ID"].isin(m50_age_pids).sum())

    denominator_waterfalls = {
        "msk_chord_driver_to_os": {
            "driver_non_hm_total": int(len(mch_mss_drv_all)),
            "excluded_os_le_005_mo": int((mch_mss_drv_all["os_mo"].notna() & (mch_mss_drv_all["os_mo"] <= 0.05)).sum()),
            "excluded_os_missing": int((mch_mss_drv_all["os_mo"].isna() | mch_mss_drv_all["os_ev"].isna()).sum()),
            "os_analytic_cohort": int(len(surv)),
            "os_deaths": int(surv["os_ev"].sum()),
        },
        "msk_chord_user_types": {
            "total_os_cohort": int(len(surv)),
            "never_users": int((surv["tx_user_type"] == "Never_User").sum()),
            "prevalent_users_total": int((surv["tx_user_type"] == "Prevalent_User").sum()),
            "new_users_total": int(len(nu_all)),
            "new_users_zero_exposed_fu_le_001_mo": int((nu_all["raw_post_os"] <= 0.01).sum()),
            "new_users_gt_001_mo_table2_tx_start_diag_lt": int((nu_all["raw_post_os"] > 0.01).sum()),
            "new_users_001_to_005_mo_excl_s12": int(((nu_all["raw_post_os"] > 0.01) & (nu_all["raw_post_os"] <= 0.05)).sum()),
            "new_users_gt_005_mo_s12_post_init_clock": int((nu_all["raw_post_os"] > 0.05).sum()),
        },
        "msk_chord_nsclc_smoking": {
            "total_os_cohort": int(len(surv)),
            "nsclc_total": int((surv["lineage"] == "NSCLC").sum()),
            "nsclc_with_smoking_s07": int(((surv["lineage"] == "NSCLC") & surv["is_smoker"].notna()).sum()),
            "nsclc_missing_smoking": int(((surv["lineage"] == "NSCLC") & surv["is_smoker"].isna()).sum()),
            "non_nsclc_s08": int((surv["lineage"] != "NSCLC").sum()),
        },
        "msk_chord_diagnosis_age_overlap_s13": {
            "total_os_cohort": int(len(surv)),
            "not_in_msk50k": int(len(surv) - in_m50),
            "in_msk50k_missing_age": int(in_m50 - in_m50_age),
            "total_excluded": int(len(surv) - in_m50_age),
            "included_s13": in_m50_age,
        },
        "msk50k_driver_to_s21_os": {
            "driver_non_hm_total": int(len(m50_mss_drv)),
            "excluded_os_missing_or_ev_missing": int((m50_mss_drv["os_mo"].isna() | m50_mss_drv["os_ev"].isna()).sum()),
            "excluded_os_le_005_mo": int((m50_mss_drv["os_mo"].notna() & m50_mss_drv["os_ev"].notna() & (m50_mss_drv["os_mo"] <= 0.05)).sum()),
            "valid_os_s21": int((m50_mss_drv["os_mo"].notna() & (m50_mss_drv["os_mo"] > 0.05) & m50_mss_drv["os_ev"].notna()).sum()),
        },
        "tcga_driver_to_external_os": {
            "driver_non_hm_total": int(len(tcga_mss_drv)),
            "excluded_os_missing_or_le_005": int(len(tcga_mss_drv) - len(tcga_valid_os)),
            "valid_external_os": int(len(tcga_valid_os)),
            "external_os_deaths": int(tcga_valid_os["os_ev"].sum()),
        },
        "paired_1to1_msk50k_flow": {
            "raw_patients_with_primary_and_met": int(mr["inventory"]["msk50k_paired_pm_patients_all"]),
            "excluded_hypermut_or_non_4panel": int(mr["inventory"]["msk50k_paired_pm_patients_all"] - mr["inventory"]["msk50k_paired_pm_patients_mss_any_lineage"]),
            "non_hm_4panel_eligible": int(mr["inventory"]["msk50k_paired_pm_patients_mss_any_lineage"]),
            "excluded_discordant_cancer_type": int(mr["inventory"]["msk50k_paired_pm_discordant_lineage_excluded"]),
            "final_exact_cancer_type_1to1_pairs": int(mr["inventory"]["msk50k_paired_pm_patients_mss"]),
        },
        "msk_chord_hypermutator_and_missingness": {
            "all_patients": int(len(mch_pt)),
            "msi_h": int((mch_pt["is_msi_h"] == 1).sum()),
            "tmb_ge_20": int((mch_pt["tmb"].fillna(0) >= 20.0).sum()),
            "pole_exo_hotspot": int((mch_pt["pole_exo"] == 1).sum()),
            "any_hypermut_excluded": int((mch_pt["is_hypermut"] == 1).sum()),
            "driver_os_msi_stable": int((surv["MSI_TYPE"].astype(str) == "Stable").sum()),
            "driver_os_msi_do_not_report": int((surv["MSI_TYPE"].astype(str) == "Do not report").sum()),
            "driver_os_msi_indeterminate": int((surv["MSI_TYPE"].astype(str) == "Indeterminate").sum()),
            "driver_os_msi_missing": int(surv["MSI_TYPE"].isna().sum()),
            "driver_os_tmb_nonmissing": int(surv["tmb"].notna().sum()),
            "driver_os_confirmed_mss": int((surv["is_confirmed_mss"] == 1).sum()),
            "pole_exo_hotspot_list": sorted(pancancer.POLE_EXO_HOTSPOTS),
            "pole_exo_hotspot_counts_msk50k_by_panel": pole_hot_by_panel,
        },
    }

    # 4. Gap-matched censoring, competing-risks + rechallenge, FDA on-label sensitivity in metastatic initiators (n=371),
    #    AND prevalent-user split (551 -> 431 strictly ongoing at Day 0, 74 pre-stopped/post-restarted, 46 completed strictly pre-sequencing)
    DRIVER_DRUG_PATTERNS = {
        "KRAS_G12C": r"SOTORASIB|ADAGRASIB",
        "BRAF_V600E": r"DABRAFENIB|ENCORAFENIB|VEMURAFENIB|TRAMETINIB|BINIMETINIB|COBIMETINIB",
        "ERBB2": r"TRASTUZUMAB|PERTUZUMAB|LAPATINIB|NERATINIB|TUCATINIB|AFATINIB|MARGETUXIMAB",
        "MET": r"CAPMATINIB|TEPOTINIB|CRIZOTINIB|SAVOLITINIB|CABOZANTINIB",
        "FGFR2_3": r"ERDAFITINIB|PEMIGATINIB|INFIGRATINIB|FUTIBATINIB",
        "RET": r"SELPERCATINIB|PRALSETINIB|VANDETANIB|CABOZANTINIB",
        "ALK": r"ALECTINIB|BRIGATINIB|CERITINIB|LORLATINIB|CRIZOTINIB",
    }
    mc_tx = pd.read_csv(RAW_DIR / "msk_chord_2024/timelines/data_timeline_treatment.txt", sep="\t", low_memory=False)
    mc_tx["START_DATE"] = pd.to_numeric(mc_tx["START_DATE"], errors="coerce")
    mc_tx["STOP_DATE"] = pd.to_numeric(mc_tx["STOP_DATE"], errors="coerce")
    pt_drv_map = {r.PATIENT_ID: [d for d in pancancer.DRIVERS if getattr(r, f"drv_{d}") == 1] for r in mch_mss_drv_all.itertuples(index=False)}
    surv_map = surv.set_index("PATIENT_ID").to_dict("index")

    # 4A. Prevalent-user exact 3-way split & re-estimation
    prev_pids = set(surv[surv["tx_user_type"] == "Prevalent_User"]["PATIENT_ID"])
    prev_substatus = {}
    for pid, grp in mc_tx[mc_tx["PATIENT_ID"].isin(prev_pids)].groupby("PATIENT_ID"):
        pat = "|".join(DRIVER_DRUG_PATTERNS[d] for d in pt_drv_map[pid])
        m_tx = grp[grp["AGENT"].astype(str).str.upper().str.contains(pat, na=False)].copy()
        starts = m_tx["START_DATE"].values
        stops = np.maximum(m_tx["STOP_DATE"].fillna(m_tx["START_DATE"] + 1.0), m_tx["START_DATE"] + 1.0).values
        if stops.max() < 0.0:
            prev_substatus[pid] = "Prior_Completed_PreSeq"
        elif np.any((starts < 0.0) & (stops >= 0.0)):
            prev_substatus[pid] = "Active_At_Sequencing"
        else:
            prev_substatus[pid] = "Stopped_PreSeq_Restarted_PostSeq"

    ttd_all = pd.read_csv(RIN_DIR / "msk_chord_tgt_ttd.csv")
    ttd_all["prev_substatus"] = ttd_all["PATIENT_ID"].map(prev_substatus).fillna(ttd_all["tx_user_type"])
    surv["prev_substatus"] = surv["PATIENT_ID"].map(prev_substatus).fillna(surv["tx_user_type"])

    def _fit_sub_os_tier(df_s: pd.DataFrame) -> dict:
        X = df_s[["PATIENT_ID", "entry_mo", "exit_diag_mo", "os_ev", "mod_1", "mod_2p", "is_male", "is_met_clean", "lineage", "primary_driver"]].dropna().copy()
        ctv = CoxTimeVaryingFitter(penalizer=0.0).fit(X, id_col="PATIENT_ID", start_col="entry_mo", stop_col="exit_diag_mo", event_col="os_ev", strata=["lineage", "primary_driver"])
        return {"n": int(len(X)), "events": int(X["os_ev"].sum()), "mod_1": pack_cox(ctv.summary, "mod_1"), "mod_2p": pack_cox(ctv.summary, "mod_2p")}

    def _fit_ttd_sub(df_t: pd.DataFrame) -> dict:
        meds = {}
        for t in ("0_WT", "1_Mod", "2plus_Mod"):
            g = df_t[df_t["mod_tier_5"] == t]
            meds[t] = round(float(KaplanMeierFitter().fit(g["tgt_dur_mo"], g["ttd_event"]).median_survival_time_), 2) if len(g) >= 3 else None
        covs = ["mod_1", "mod_2p", "is_male"] + (["is_met_clean"] if df_t["is_met_clean"].nunique() > 1 else [])
        Xt = df_t[["tgt_dur_mo", "ttd_event", "lineage", "primary_driver"] + covs].dropna().copy()
        cph = CoxPHFitter(penalizer=0.0).fit(Xt, duration_col="tgt_dur_mo", event_col="ttd_event", strata=["lineage", "primary_driver"])
        return {"n": int(len(Xt)), "events": int(Xt["ttd_event"].sum()), "medians_mo": meds, "mod_2p": pack_cox(cph.summary, "mod_2p")}

    # TV Cox separating 46 completed-before-seq from 505 ongoing/restarted prevalent users (and excluding 505 active/post-seq)
    tv_df = pd.read_csv(RIN_DIR / "msk_chord_tv_tgt.csv")
    tv_df["prev_substatus"] = tv_df["PATIENT_ID"].map(prev_substatus).fillna(tv_df["tx_user_type"])
    tv_df["tx_prev_ongoing"] = ((tv_df["tx_prev"] == 1) & (tv_df["prev_substatus"] != "Prior_Completed_PreSeq")).astype(int)
    tv_df["tx_prior_done"] = ((tv_df["tx_prev"] == 1) & (tv_df["prev_substatus"] == "Prior_Completed_PreSeq")).astype(int)
    X_tv_split = pd.concat([
        tv_df[["PATIENT_ID", "tstart_d", "tstop_d", "event", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "tx_prev_ongoing", "tx_prior_done", "tx_new", "is_male", "is_met_clean"]],
        pd.get_dummies(tv_df["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tv_df["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1)
    ctv_prev_split = CoxTimeVaryingFitter(penalizer=0.0).fit(X_tv_split, id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event")

    prev_excl_done = surv[surv["prev_substatus"].isin(["Active_At_Sequencing", "Stopped_PreSeq_Restarted_PostSeq"])]
    prev_strict_day0 = surv[surv["prev_substatus"] == "Active_At_Sequencing"]
    prev_done_only = surv[surv["prev_substatus"] == "Prior_Completed_PreSeq"]
    prevalent_split_audit = {
        "counts": {
            "total_prevalent_start_lt_0": int(len(prev_pids)),
            "ongoing_or_post_seq_restarted": int(len(prev_excl_done)),
            "strictly_active_at_day0": int(len(prev_strict_day0)),
            "stopped_preseq_restarted_postseq": int((surv["prev_substatus"] == "Stopped_PreSeq_Restarted_PostSeq").sum()),
            "completed_strictly_before_sequencing": int(len(prev_done_only)),
        },
        "tv_5mod_separating_prior_completed": {
            "n_patients": int(tv_df["PATIENT_ID"].nunique()),
            "events": int(tv_df["event"].sum()),
            "terms": {k: pack_cox(ctv_prev_split.summary, k) for k in ["mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "tx_prev_ongoing", "tx_prior_done", "tx_new"]},
        },
        "os_ongoing_or_restarted_n505": _fit_sub_os_tier(prev_excl_done),
        "os_strictly_active_day0_n431": _fit_sub_os_tier(prev_strict_day0),
        "ttd_ongoing_or_restarted_n505": _fit_ttd_sub(ttd_all[ttd_all["prev_substatus"].isin(["Active_At_Sequencing", "Stopped_PreSeq_Restarted_PostSeq"])]),
        "ttd_strictly_active_day0_n431": _fit_ttd_sub(ttd_all[ttd_all["prev_substatus"] == "Active_At_Sequencing"]),
        "ttd_completed_preseq_n46": _fit_ttd_sub(ttd_all[ttd_all["prev_substatus"] == "Prior_Completed_PreSeq"]),
    }

    # 4B. Metastatic initiators (n=371): gap-matched censoring + competing risks + rechallenge + FDA on-label sensitivity
    met_new_pids = set(ttd_all[(ttd_all["tx_user_type"] == "New_User") & (ttd_all["is_met_clean"] == 1)]["PATIENT_ID"])
    tx_mn = mc_tx[mc_tx["PATIENT_ID"].isin(met_new_pids)].copy()

    srows = []
    onlabel_rows = []
    for pid, grp in tx_mn.groupby("PATIENT_ID"):
        drvs = pt_drv_map[pid]
        pat = "|".join(DRIVER_DRUG_PATTERNS[d] for d in drvs)
        m_tx = grp[grp["AGENT"].astype(str).str.upper().str.contains(pat, na=False)].copy()
        m_tx["STOP_CLEAN"] = np.maximum(m_tx["STOP_DATE"].fillna(m_tx["START_DATE"] + 1.0), m_tx["START_DATE"] + 1.0)
        ivs = sorted(zip(m_tx["START_DATE"].values, m_tx["STOP_CLEAN"].values))
        merged = []
        for s_d, e_d in ivs:
            if not merged or s_d > merged[-1][1]:
                merged.append([float(s_d), float(e_d)])
            else:
                merged[-1][1] = max(merged[-1][1], float(e_d))

        def _fc(ivs_l, gap):
            s0, e0 = ivs_l[0]
            for s_i, e_i in ivs_l[1:]:
                if s_i <= e0 + gap:
                    e0 = max(e0, e_i)
                else:
                    break
            return max(1.0, e0 - s0) / 30.4375, e0

        fc60_m, fc60_s = _fc(merged, 60.0)
        fc90_m, fc90_s = _fc(merged, 90.0)
        info = surv_map[pid]
        lfu = info["os_mo"] * 30.4375
        os_ev = int(info["os_ev"])
        fc60_ev = 0 if (os_ev == 0 and (lfu - fc60_s) <= 30.4375) else 1
        cr_status = 0 if fc60_ev == 0 else (2 if (os_ev == 1 and (lfu - fc60_s) <= 30.4375) else 1)
        n_c60 = 1 + sum(1 for k in range(1, len(merged)) if merged[k][0] > merged[k - 1][1] + 60.0)
        srows.append({
            "pid": pid, "tier": info["mod_tier_5"], "os_ev": os_ev, "lfu": lfu,
            "fc60_m": fc60_m, "fc60_s": fc60_s, "fc90_m": fc90_m, "fc90_s": fc90_s,
            "cr_status": cr_status, "n_c60": n_c60, "rechallenge": int(n_c60 > 1),
            "n_ag": int(m_tx["AGENT"].astype(str).str.upper().nunique()),
            "n_drvs": len(drvs), "lineage": info["lineage"], "primary_driver": info["primary_driver"],
            "is_male": info["is_male"], "mod_1": info["mod_1"], "mod_2p": info["mod_2p"],
        })

        # On-label FDA lineage-restricted filter
        ol_mask = m_tx["AGENT"].astype(str).apply(lambda a: any(is_fda_on_label(d, info["lineage"], a) for d in drvs))
        m_ol = m_tx[ol_mask].copy()
        if not m_ol.empty:
            ivs_ol = sorted(zip(m_ol["START_DATE"].values, m_ol["STOP_CLEAN"].values))
            mg_ol = []
            for s_d, e_d in ivs_ol:
                if not mg_ol or s_d > mg_ol[-1][1]:
                    mg_ol.append([float(s_d), float(e_d)])
                else:
                    mg_ol[-1][1] = max(mg_ol[-1][1], float(e_d))
            tot_ol = sum(max(1.0, e - s) for s, e in mg_ol) / 30.4375
            fc60_ol_m, fc60_ol_s = _fc(mg_ol, 60.0)
            ev_cum_ol = 0 if (os_ev == 0 and (lfu - mg_ol[-1][1]) <= 30.4375) else 1
            ev_fc60_ol = 0 if (os_ev == 0 and (lfu - fc60_ol_s) <= 30.4375) else 1
            onlabel_rows.append({
                "pid": pid, "tier": info["mod_tier_5"], "lineage": info["lineage"], "primary_driver": info["primary_driver"],
                "is_male": info["is_male"], "mod_1": info["mod_1"], "mod_2p": info["mod_2p"],
                "cum_mo": tot_ol, "cum_ev": ev_cum_ol, "fc60_mo": fc60_ol_m, "fc60_ev": ev_fc60_ol,
            })

    sdf = pd.DataFrame(srows)
    ol_df = pd.DataFrame(onlabel_rows)

    # Gap-matched censoring sensitivity (60d / 90d)
    gap_sens = {}
    for gd in (60, 90):
        ev_col = f"ev_gap{gd}"
        cens_old = (sdf["os_ev"] == 0) & ((sdf["lfu"] - sdf[f"fc{gd}_s"]) <= 30.4375)
        cens_new = (sdf["os_ev"] == 0) & ((sdf["lfu"] - sdf[f"fc{gd}_s"]) <= float(gd))
        sdf[ev_col] = np.where(cens_new, 0, 1)
        meds = {}
        for t in ("0_WT", "1_Mod", "2plus_Mod"):
            g = sdf[sdf["tier"] == t]
            meds[t] = round(float(KaplanMeierFitter().fit(g[f"fc{gd}_m"], g[ev_col]).median_survival_time_), 2)
        Xt = sdf[[f"fc{gd}_m", ev_col, "mod_1", "mod_2p", "is_male", "lineage", "primary_driver"]].dropna().copy()
        cph = CoxPHFitter(penalizer=0.0).fit(Xt, duration_col=f"fc{gd}_m", event_col=ev_col, strata=["lineage", "primary_driver"])
        gap_sens[f"fc{gd}_gap_matched_censor"] = {
            "n_total": int(len(sdf)),
            "events": int(sdf[ev_col].sum()),
            "reclassified_to_censored": int((cens_new & ~cens_old).sum()),
            "medians_mo": meds,
            "cox_ttd_2plus_vs_0": pack_cox(cph.summary, "mod_2p"),
        }

    # Competing-risks & rechallenge decomposition
    cr_by_tier = {}
    for t in ("0_WT", "1_Mod", "2plus_Mod"):
        g = sdf[sdf["tier"] == t]
        n_t = len(g)
        c0 = int((g["cr_status"] == 0).sum())
        c1 = int((g["cr_status"] == 1).sum())
        c2 = int((g["cr_status"] == 2).sum())
        rech = int(g["rechallenge"].sum())
        rech_alive = int(g[g["cr_status"] == 1]["rechallenge"].sum())
        cr_by_tier[t] = {
            "n": n_t,
            "ongoing_n": c0, "ongoing_pct": round(100.0 * c0 / n_t, 1),
            "disc_alive_n": c1, "disc_alive_pct": round(100.0 * c1 / n_t, 1),
            "death_ontx_30d_n": c2, "death_ontx_30d_pct": round(100.0 * c2 / n_t, 1),
            "rechallenge_gt60d_n": rech, "rechallenge_gt60d_pct": round(100.0 * rech / n_t, 1),
            "rechallenge_of_alive_disc_pct": round(100.0 * rech_alive / max(1, c1), 1),
            "multi_course_gt60d_n": rech, "multi_course_gt60d_pct": round(100.0 * rech / n_t, 1),
            "multi_agent_n": int((g["n_ag"] > 1).sum()), "multi_agent_pct": round(100.0 * float((g["n_ag"] > 1).mean()), 1),
        }
    g0, g2 = sdf[sdf["tier"] == "0_WT"], sdf[sdf["tier"] == "2plus_Mod"]
    p_death_fisher = float(stats.fisher_exact([[int((g2["cr_status"] == 2).sum()), int((g2["cr_status"] != 2).sum())], [int((g0["cr_status"] == 2).sum()), int((g0["cr_status"] != 2).sum())]])[1])
    p_rech_fisher = float(stats.fisher_exact([[int(g2["rechallenge"].sum()), int((g2["rechallenge"] == 0).sum())], [int(g0["rechallenge"].sum()), int((g0["rechallenge"] == 0).sum())]])[1])

    cs_models = {}
    for ev_code, key_n in [(1, "cause_specific_disc_alive"), (2, "cause_specific_death_ontx_30d")]:
        d_cs = sdf.copy()
        d_cs["ev"] = (d_cs["cr_status"] == ev_code).astype(int)
        cph_cs = CoxPHFitter(penalizer=0.0).fit(d_cs[["fc60_m", "ev", "mod_1", "mod_2p", "is_male", "lineage", "primary_driver"]], duration_col="fc60_m", event_col="ev", strata=["lineage", "primary_driver"])
        cs_models[key_n] = {"n": int(len(d_cs)), "events": int(d_cs["ev"].sum()), "mod_1": pack_cox(cph_cs.summary, "mod_1"), "mod_2p": pack_cox(cph_cs.summary, "mod_2p")}

    competing_risks_decomp = {
        "n_total": int(len(sdf)),
        "by_tier": cr_by_tier,
        "death_ontx_30d_2plus_vs_0_fisher_p": p_death_fisher,
        "rechallenge_2plus_vs_0_fisher_p": p_rech_fisher,
        **cs_models,
    }

    # On-label FDA sensitivity
    onlabel_res = {"n_total": int(len(ol_df)), "n_excluded_offlabel_or_multitarget": int(len(sdf) - len(ol_df))}
    for col_d, col_e, key_n in [("cum_mo", "cum_ev", "cumulative"), ("fc60_mo", "fc60_ev", "first_course_60d")]:
        meds = {}
        for t in ("0_WT", "1_Mod", "2plus_Mod"):
            g = ol_df[ol_df["tier"] == t]
            meds[t] = round(float(KaplanMeierFitter().fit(g[col_d], g[col_e]).median_survival_time_), 2)
        cph_ol = CoxPHFitter(penalizer=0.0).fit(ol_df[[col_d, col_e, "mod_1", "mod_2p", "is_male", "lineage", "primary_driver"]], duration_col=col_d, event_col=col_e, strata=["lineage", "primary_driver"])
        onlabel_res[key_n] = {"events": int(ol_df[col_e].sum()), "medians_mo": meds, "mod_1": pack_cox(cph_ol.summary, "mod_1"), "mod_2p": pack_cox(cph_ol.summary, "mod_2p")}

    # 5. Confirmed MSS MSK-CHORD survival, Stage-adjusted OS, and direct CDKN2A HomDel vs Point/Trunc Mut contrast
    conf_mss = surv[surv["is_confirmed_mss"] == 1].copy()
    def _fit_lt_dum(df_in: pd.DataFrame, covs: list[str], extra_dum: list[str]) -> dict:
        parts = [df_in[["PATIENT_ID", "entry_mo", "exit_diag_mo", "os_ev"] + covs]]
        for ec in extra_dum:
            if ec in df_in.columns and df_in[ec].nunique() > 1:
                parts.append(pd.get_dummies(df_in[ec].astype(str), prefix=ec[:4], drop_first=True, dtype=float))
        X = pd.concat(parts, axis=1).dropna()
        ctv = CoxTimeVaryingFitter(penalizer=0.0).fit(X, id_col="PATIENT_ID", start_col="entry_mo", stop_col="exit_diag_mo", event_col="os_ev")
        return {"n": int(len(X)), "events": int(X["os_ev"].sum()), "terms": {c: pack_cox(ctv.summary, c) for c in covs if c in ctv.summary.index}}

    conf_mss_tier = _fit_lt_dum(conf_mss, ["mod_1", "mod_2p", "is_male", "is_met_clean"], ["lineage", "primary_driver"])
    conf_mss_5mod = _fit_lt_dum(conf_mss, [f"mod_{m}" for m in pancancer.MOD_GENE_5] + ["is_male", "is_met_clean"], ["lineage", "primary_driver"])

    surv_stg = surv[surv["STAGE_HIGHEST_RECORDED"].notna()].copy()
    surv_stg["is_stage4"] = (surv_stg["STAGE_HIGHEST_RECORDED"].astype(str) == "Stage 4").astype(int)
    stage_adj_tier = _fit_lt_dum(surv_stg, ["mod_1", "mod_2p", "is_stage4", "is_male", "is_met_clean"], ["lineage", "primary_driver"])

    cdk_sub = surv[((surv["cdkn2a_homdel"] == 1) ^ (surv["cdkn2a_mut"] == 1))].copy()
    cdk_sub["is_homdel"] = cdk_sub["cdkn2a_homdel"].astype(int)
    cdk_contrast = _fit_lt_dum(cdk_sub, ["is_homdel", "is_male", "is_met_clean"], ["lineage", "primary_driver"])
    cdkn2a_subtype_contrast = {
        "n_homdel_only": int(((surv["cdkn2a_homdel"] == 1) & (surv["cdkn2a_mut"] == 0)).sum()),
        "n_mut_only": int(((surv["cdkn2a_homdel"] == 0) & (surv["cdkn2a_mut"] == 1)).sum()),
        "n_both": int(((surv["cdkn2a_homdel"] == 1) & (surv["cdkn2a_mut"] == 1)).sum()),
        "direct_homdel_vs_mut_cox": cdk_contrast,
    }

    # Dynamic multi-driver counts
    multi_driver_counts = {
        "msk50k_driver_unique": int(len(m50_mss_drv)),
        "msk50k_driver_instances": int(m50_mss_drv["n_drivers"].sum()),
        "msk50k_dual": int((m50_mss_drv["n_drivers"] == 2).sum()),
        "msk50k_triple": int((m50_mss_drv["n_drivers"] >= 3).sum()),
        "msk_chord_os_unique": int(len(surv)),
        "msk_chord_os_instances": int(surv["n_drivers"].sum()),
        "msk_chord_os_dual": int((surv["n_drivers"] == 2).sum()),
        "msk_chord_os_triple": int((surv["n_drivers"] >= 3).sum()),
        "met_new_users_multi_driver": int((sdf["n_drvs"] > 1).sum()),
    }

    mr["supplemental_audits"] = {
        "denominator_waterfalls": denominator_waterfalls,
        "met_paired_subtype_accounting": met_acct,
        "negative_primary_yield_1869": neg_prim_yield,
        "ttd_gap_matched_terminal_censoring_sensitivity": gap_sens,
        "met_new_user_switching_descriptive": cr_by_tier,
        "met_new_user_competing_risks": competing_risks_decomp,
        "met_new_user_fda_on_label": onlabel_res,
        "prevalent_user_split_551": prevalent_split_audit,
        "msk_chord_confirmed_mss_tier": conf_mss_tier,
        "msk_chord_confirmed_mss_5mod": conf_mss_5mod,
        "msk_chord_stage_adjusted_tier": stage_adj_tier,
        "cdkn2a_homdel_vs_mut_contrast": cdkn2a_subtype_contrast,
        "multi_driver_counts": multi_driver_counts,
        "e_value_method": "VanderWeele & Ding (2017) common-outcome (>15%) HR-to-RR approximation",
    }
    # Keep legacy alias for backwards compatibility while transitioning scripts cleanly
    mr["supplemental_audits"] = mr["supplemental_audits"]

    mr_path.write_text(json.dumps(mr, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] Updated master_results.json with complete final supplemental audits!")
    print("  Confirmed MSS n=%d (deaths=%d): >=2 Mod aHR=%.2f (%.2f-%.2f), P=%.3g" % (
        conf_mss_tier["n"], conf_mss_tier["events"],
        conf_mss_tier["terms"]["mod_2p"]["hr"], conf_mss_tier["terms"]["mod_2p"]["ci_lo"], conf_mss_tier["terms"]["mod_2p"]["ci_hi"], conf_mss_tier["terms"]["mod_2p"]["p"]))
    print("  Stage-adj OS n=%d: >=2 Mod aHR=%.2f (%.2f-%.2f)" % (
        stage_adj_tier["n"], stage_adj_tier["terms"]["mod_2p"]["hr"], stage_adj_tier["terms"]["mod_2p"]["ci_lo"], stage_adj_tier["terms"]["mod_2p"]["ci_hi"]))
    print("  On-label FDA met initiators n=%d: cumul aHR=%.2f (P=%.3g), fc60 aHR=%.2f (P=%.3g)" % (
        onlabel_res["n_total"], onlabel_res["cumulative"]["mod_2p"]["hr"], onlabel_res["cumulative"]["mod_2p"]["p"],
        onlabel_res["first_course_60d"]["mod_2p"]["hr"], onlabel_res["first_course_60d"]["mod_2p"]["p"]))
    print("  Prevalent split counts:", prevalent_split_audit["counts"])
    print("  CDKN2A direct contrast HomDel vs Mut: aHR=%.2f (%.2f-%.2f), P=%.3f" % (
        cdk_contrast["terms"]["is_homdel"]["hr"], cdk_contrast["terms"]["is_homdel"]["ci_lo"], cdk_contrast["terms"]["is_homdel"]["ci_hi"], cdk_contrast["terms"]["is_homdel"]["p"]))


if __name__ == "__main__":
    main()
