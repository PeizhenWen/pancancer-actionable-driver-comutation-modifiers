#!/usr/bin/env python3
"""
Stage 1 Full Multi-Cohort Clinical-Genomic Analysis Engine — final:
Co-Mutation Modifiers of Actionable Drivers, Anatomical Site Divergence, and
Survival Across 78,629 Patients.

100% REAL open public data across 10 multi-continental cohorts (78,629 strictly
unique patients after excluding 19,567 MSK-50K/MSK-CHORD institutional overlap
and 801 TCGA-US donors inside PCAWG; 79,430 intermediate MSK-deduplicated; ZERO
MSK-on-MSK external validation; ZERO synthetic data):
  - Institutional MSK Discovery & Overlapping Clinical-Treatment Layer (53,562 unique MSK pts;
    EXACT 19,567-patient overlap = 78.4% of MSK-CHORD; NEVER treated as independent!):
      1. msk_impact_50k_2026 (48,179 pts / 54,331 samples; ZERO sampling-date column;
         panel-eligible same-patient exact-cancer-type 1:1 Primary-vs-Metastasis pairs N=1,869)
      2. msk_chord_2024 (24,950 pts; 134,943 longitudinal drug rows; left-truncated Cox with
         explicit Prevalent-User vs Post-Sequencing Initiator stratification; excludes CURRENT_AGE_DEID)
  - 8 Strictly Non-Overlapping Non-MSK External Source Cohorts (25,868 raw records; 25,067 unique):
      3. pan_origimed_2020 (China East Asian, N=10,194; 100% TUMOR_PURTITY; excluded from OS/MSI)
      4. 32 TCGA PanCanAtlas 2018 studies + Xena CDR + NCI GDC official ABSOLUTE WGD (N=10,953)
      5. pancan_pcawg_2020 (WGS + explicit WGD, N=2,583; strict ICGC non-TCGA=1,782; no public SV table)
      6. pog570_bcgsc_2020 (Canada metastatic WGS, N=570)
      7. metastatic_solid_tumors_mich_2017 (UMich Met500 metastatic WES, N=500)
      8. luad_oncosg_2020 (Singapore East Asian LUAD, N=305, smoking + OS)
      9. coadread_dfci_2016 (DFCI CRC, N=619)
     10. mel_dfci_2019 (DFCI Melanoma, N=144, ploidy WGD proxy + anti-PD-1 OS)
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
R_IN_DIR = RES_DIR / "r_inputs"
VER_DIR = BASE_DIR / "_WORK/06_verification"
for d in (RES_DIR, R_IN_DIR, VER_DIR):
    d.mkdir(parents=True, exist_ok=True)

DRIVERS = ["KRAS_G12C", "BRAF_V600E", "ERBB2", "MET", "FGFR2_3", "RET", "ALK"]
MODIFIERS = ["TP53", "STK11", "KEAP1", "CDKN2A", "MDM2", "WGD"]
MOD_GENE_5 = ["TP53", "STK11", "KEAP1", "CDKN2A", "MDM2"]

SILENT_TYPES = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA", "Targeted_Region", "lincRNA"}
TRUNC_TYPES = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}
POLE_EXO_HOTSPOTS = {"P286R", "V411L", "S459F", "A456P", "S297F", "F367S", "L424V", "L424I", "P436R", "M444K", "P286H"}

ERBB2_HOTSPOTS = {
    "S310F", "S310Y", "R678Q", "L755S", "L755P", "L755A", "L755M", "I767M",
    "D769H", "D769Y", "D769N", "V777L", "V777M", "V842I", "T862A", "L869R",
    "G309A", "G309E", "G776V", "G776S", "G776C", "G776L", "P780_Y781insGSP",
    "Y772_A775dup", "A775_G776insYVMA", "G778_P780dup", "S335C",
}
FGFR2_HOTSPOTS = {"S252W", "P253R", "F276C", "W290C", "Y375C", "C382R", "N549K", "N549H", "N549D", "N549S", "K659E", "K659N", "K659M", "I547V"}
FGFR3_HOTSPOTS = {"R248C", "S249C", "G370C", "S371C", "Y373C", "G380R", "F384L", "K650E", "K650M", "K650Q", "K650T"}
RET_HOTSPOTS = {"M918T", "A883F", "V804L", "V804M", "S891A", "E768D", "L790F", "C634R", "C634Y", "C634W", "C634G", "C634S", "C634F", "C630R", "C618R", "C618S", "C620R"}
ALK_HOTSPOTS = {"F1174L", "F1174I", "F1174V", "F1174C", "F1174S", "R1275Q", "R1275L", "F1245C", "F1245V", "F1245L", "L1196M", "G1202R", "C1156Y", "I1171T", "I1171N", "I1171S", "G1269A", "S1206Y"}


def norm_lineage(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if any(k in s for k in ("non-small cell lung", "lung adenocarcinoma", "lung squamous", "nsclc", "luad", "lusc", "lung cancer")):
        return "NSCLC"
    if any(k in s for k in ("colorectal", "colon", "rectal", "coad", "read", "bowel")):
        return "Colorectal"
    if any(k in s for k in ("breast", "brca", "invasive ductal", "invasive lobular")):
        return "Breast"
    if any(k in s for k in ("pancrea", "paad")):
        return "Pancreatic"
    if any(k in s for k in ("prostat", "prad")):
        return "Prostate"
    if "non-melanoma" in s:
        return "Non-Melanoma Skin"
    if any(k in s for k in ("melanoma", "skcm")):
        return "Melanoma"
    if any(k in s for k in ("bladder", "urothel", "blca")):
        return "Bladder/Urothelial"
    if any(k in s for k in ("hepatobiliary", "cholangio", "biliary", "gallbladder", "liver", "hepato", "lihc", "chol")):
        return "Hepatobiliary"
    if any(k in s for k in ("esophago", "gastric", "stomach", "esophag", "stad", "esca")):
        return "Esophagogastric"
    if any(k in s for k in ("endometr", "uterine", "ucec", "ucs")):
        return "Endometrial"
    if any(k in s for k in ("ovarian", "ovary", "fallopian", "ov_")):
        return "Ovarian"
    if any(k in s for k in ("thyroid", "thca")):
        return "Thyroid"
    if any(k in s for k in ("glioma", "glioblast", "gbm", "lgg", "cns", "brain")):
        return "CNS/Glioma"
    if any(k in s for k in ("renal", "kidney", "kirc", "kirp", "kich")):
        return "Renal"
    if any(k in s for k in ("head and neck", "hnsc", "salivary", "nasopharyn")):
        return "Head & Neck"
    if any(k in s for k in ("sarcoma", "sarc", "gist", "soft tissue")):
        return "Sarcoma"
    if any(k in s for k in ("cervic", "cesc")):
        return "Cervical"
    return "Other Solid"


def wilson_ci(k: int, n: int) -> tuple[float, float, float]:
    if n <= 0:
        return (np.nan, np.nan, np.nan)
    z = 1.959964
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (p, max(0.0, ctr - hlf), min(1.0, ctr + hlf))


def haldane_or_ci(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Two-sided Fisher exact P + Haldane-Anscombe OR & 95% CI."""
    _, pv = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    lor = math.log((aa * dd) / (bb * cc))
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    or_v = math.exp(lor)
    lo = math.exp(lor - 1.959964 * se)
    hi = math.exp(lor + 1.959964 * se)
    return {"a": int(a), "b": int(b), "c": int(c), "d": int(d), "or": round(or_v, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "p": float(pv)}


def e_value_hr(hr: float, ci_bound: float, common_outcome: bool = True) -> dict[str, float]:
    """VanderWeele & Ding (2017) E-value; uses common-outcome (>15%) HR-to-RR approximation by default."""
    def _hr_to_rr(h: float) -> float:
        r = h if h >= 1.0 else (1.0 / max(h, 1e-6))
        if not common_outcome:
            return r
        return (1.0 - 0.5 ** math.sqrt(r)) / max(1e-9, 1.0 - 0.5 ** math.sqrt(1.0 / r))

    def _ev(h: float) -> float:
        r = _hr_to_rr(h)
        return round(r + math.sqrt(max(0.0, r * (r - 1.0))), 2)

    ci_same_side = (hr > 1 and ci_bound > 1) or (hr < 1 and ci_bound < 1)
    return {"e_value_point": _ev(hr), "e_value_ci": _ev(ci_bound) if ci_same_side else 1.0}


def clean_pchange(x: Any) -> str:
    s = str(x or "").strip()
    if s.startswith("p."):
        s = s[2:]
    return s


BAD_SV_PARTNERS = {"", "nan", "none", "na", "intergenic", "-"}


def is_actionable_sv(row: pd.Series, gene: str) -> bool:
    """Identify oncogenic gene fusion / activating structural rearrangement.

    Handles both richly annotated MSK-IMPACT SV records (requiring explicit fusion or
    in-frame rearrangement calls and excluding antisense, out-of-frame, intragenic, or
    mid-exon deletions) and cBioPortal cross-gene fusion tables whose VARIANT_CLASS and
    ANNOTATION columns are NA (e.g., China OrigiMed and TCGA PanCanAtlas, where canonical
    fusions such as EML4-ALK, KIF5B-RET, FGFR3-TACC3, and FGFR2-BICC1 appear as two
    distinct valid HUGO symbols without a 'fusion' suffix).
    """
    s1 = str(row.get("SITE1_HUGO", "") or "").strip()
    s2 = str(row.get("SITE2_HUGO", "") or "").strip()
    if s1 != gene and s2 != gene:
        return False
    ev = str(row.get("EVENT_INFO", "") or "").lower().strip()
    vc = str(row.get("VARIANT_CLASS", "") or "").upper().strip()
    ann = str(row.get("ANNOTATION", "") or "").lower().strip()
    ev_ann = f"{ev} {ann}"
    if any(bad in ev_ann for bad in ("out of frame", "out-of-frame", "antisense", "mid-exon deletion within transcript")):
        return False
    if "mid-exon" in ev and "deletion within transcript" in ev:
        return False
    if "intergenic" in ev:
        return False
    if "intragenic" in ev and not (gene == "MET" and is_met_ex14_sv(row)):
        return False

    valid_cross_gene = (
        bool(s1) and bool(s2) and (s1 != s2)
        and (s1.lower() not in BAD_SV_PARTNERS)
        and (s2.lower() not in BAD_SV_PARTNERS)
    )
    is_bare_cbio_fusion_table = (
        vc in ("", "NAN", "NA", "NONE")
        and ann in ("", "nan", "na", "none")
        and ("deletion" not in ev)
        and ("duplication" not in ev)
        and ("mid-exon" not in ev)
    )

    if gene == "MET":
        # Strictly distinguish MET exon 14 skipping intragenic in-frame deletions vs canonical intergenic MET fusions
        if is_met_ex14_sv(row):
            return True
        if valid_cross_gene and vc != "DELETION" and "deletion" not in ev and "mid-exon" not in ev:
            if "in frame" in ev or "in-frame" in ev or "archer" in ev or "fusion" in ev:
                return True
            if is_bare_cbio_fusion_table:
                return True
        return False

    # ALK / RET / FGFR2 / FGFR3: reject intragenic exon deletions/duplications and unconfirmed mid-exon rearrangements
    if s1 == s2 and "fusion" not in ev and "fusion" not in ann and vc != "FUSION":
        return False
    if vc == "DUPLICATION" and "fusion" not in ev and "fusion" not in ann:
        return False
    if "deletion of" in ev and "fusion" not in ev and "fusion" not in ann:
        return False
    if "mid-exon" in ev and "in frame" not in ev and "in-frame" not in ev:
        return False
    if "fusion" in ev or "fusion" in ann or "in frame" in ev or "in-frame" in ev or vc == "FUSION":
        return True
    # Bare cBioPortal cross-gene fusion table (two distinct valid HUGO symbols, no negative flags)
    if valid_cross_gene and is_bare_cbio_fusion_table:
        return True
    return False


def is_met_ex14_sv(row: pd.Series) -> bool:
    """Identify true canonical intragenic MET exon 14 skipping deletions (explicit Archer/RNA exon-14 skipping OR intragenic MET-to-MET 1-exon in-frame exon-14 deletion)."""
    s1 = str(row.get("SITE1_HUGO", "") or "").strip()
    s2 = str(row.get("SITE2_HUGO", "") or "").strip()
    if not (s1 == "MET" and (s2 == "MET" or s2 in ("", "nan", "None"))):
        return False
    ev = str(row.get("EVENT_INFO", "") or "").lower()
    ann = str(row.get("ANNOTATION", "") or "").lower()
    d1 = str(row.get("SITE1_DESC", "") or "").lower()
    d2 = str(row.get("SITE2_DESC", "") or "").lower()
    ev_ann = f"{ev} {ann}"
    if "out of frame" in ev_ann or "out-of-frame" in ev_ann or "antisense" in ev_ann:
        return False
    # Reject intergenic multi-gene deletions/rearrangements whose breakpoint descriptions name another gene (e.g., IMMP2L-MET, SMURF1-MET)
    for desc in (d1, d2):
        if desc and desc not in ("nan", "none", "na", "-"):
            if "met(" not in desc and "of met" not in desc:
                return False
    if "exon 14" in ev or "exon14" in ev or "exon 14" in ann or "exon14" in ann:
        return True
    # DNA SV: strictly require isolated intragenic 1-exon in-frame deletion spanning MET exon 14 (intron 13 to intron 14)
    if (
        "deletion of 1 exon" in ev
        and ("in frame" in ev or "in-frame" in ev)
        and "intron of met" in d1
        and "intron of met" in d2
        and any(tok in ann for tok in ("c.2887", "c.2888", "c.3028", "c.3029"))
    ):
        return True
    return False


def build_sample_feature_matrix(
    study_id: str,
    clin_s: pd.DataFrame,
    mut_df: pd.DataFrame | None,
    cna_df: pd.DataFrame | None,
    sv_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build uniform sample-level binary matrix for 7 actionable drivers, 5 gene modifiers, POLE guard & negative controls."""
    sids = clin_s["SAMPLE_ID"].astype(str).unique().tolist()
    feat = pd.DataFrame({"SAMPLE_ID": sids})
    idx_map = {sid: i for i, sid in enumerate(sids)}
    n = len(sids)

    cols_bin = (
        [f"drv_{d}" for d in DRIVERS]
        + [f"mod_{m}" for m in MOD_GENE_5]
        + ["erbb2_mut", "erbb2_amp", "met_ex14", "met_fus", "met_amp", "fgfr_mut", "fgfr_fus", "ret_mut", "ret_fus", "alk_mut", "alk_fus"]
        + ["cdkn2a_homdel", "cdkn2a_mut", "pole_exo", "nc_PTPRD", "nc_PTPRT", "nc_GRIN2A", "nc_TTN", "nc_MUC16"]
    )
    arr = {c: np.zeros(n, dtype=np.int8) for c in cols_bin}

    # 1. Mutations
    if mut_df is not None and not mut_df.empty:
        m = mut_df.copy()
        m["SAMPLE_ID"] = m["SAMPLE_ID"].astype(str)
        m = m[m["SAMPLE_ID"].isin(idx_map)]
        for row in m.itertuples(index=False):
            i = idx_map[row.SAMPLE_ID]
            g = str(getattr(row, "HUGO_SYMBOL", "") or "")
            mt = str(getattr(row, "MUTATION_TYPE", "") or "")
            if mt in SILENT_TYPES:
                continue
            pc = clean_pchange(getattr(row, "PROTEIN_CHANGE", ""))
            pos_raw = getattr(row, "PROTEIN_POS_START", "")
            try:
                pos = int(float(pos_raw)) if str(pos_raw) not in ("", "nan", "None") else -1
            except Exception:
                pos = -1
            gstart_raw = getattr(row, "START_POS", "")
            gend_raw = getattr(row, "END_POS", "")
            try:
                g_start = int(float(gstart_raw)) if str(gstart_raw) not in ("", "nan", "None") else -1
            except Exception:
                g_start = -1
            try:
                g_end = int(float(gend_raw)) if str(gend_raw) not in ("", "nan", "None") else g_start
            except Exception:
                g_end = g_start

            # Actionable drivers
            if g == "KRAS" and pc == "G12C" and mt in ("Missense_Mutation", "In_Frame_Ins", "In_Frame_Del"):
                arr["drv_KRAS_G12C"][i] = 1
            elif g == "BRAF" and pc == "V600E" and mt in ("Missense_Mutation", "In_Frame_Ins", "In_Frame_Del"):
                arr["drv_BRAF_V600E"][i] = 1
            elif g == "ERBB2":
                if mt in ("Missense_Mutation", "In_Frame_Ins", "In_Frame_Del") and (
                    (pc in ERBB2_HOTSPOTS)
                    or (mt == "In_Frame_Ins" and 765 <= pos <= 788)
                    or any(pc.startswith(p) for p in ("Y772_", "A775_", "G776", "G778_", "P780_", "V777", "L755", "S310", "D769"))
                ):
                    arr["drv_ERBB2"][i] = 1
                    arr["erbb2_mut"][i] = 1
            elif g == "MET":
                # Strict GRCh37 MET (NM_000245) exon 14 coordinate & residue guard:
                # Exon 14 spans chr7:116,411,903-116,412,043 (aa 963-1010); flanking canonical splice window
                # [116,411,855 .. 116,412,060] covers intron 13 polypyrimidine/acceptor (-48 bp) through
                # intron 14 donor (+17 bp) and large exon-14-spanning deletions, while strictly excluding
                # exon-13 donor (116,411,709), exon-15 acceptor (116,414,934), and all non-exon-14 splice sites.
                ov_ex14 = (g_start > 0) and (g_start <= 116412060) and (g_end >= 116411855)
                is_ex14_splice = (mt in ("Splice_Site", "Splice_Region")) and ov_ex14 and (963 <= pos <= 1010)
                is_ex14_hotspot = (
                    ov_ex14
                    and mt in ("Missense_Mutation", "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Splice_Region")
                    and any(pc.startswith(p) for p in ("D1010", "Y1003"))
                )
                if is_ex14_splice or is_ex14_hotspot:
                    assert ov_ex14 and (963 <= pos <= 1010), f"MET ex14 guard breach: {study_id} {row.SAMPLE_ID} {mt} {pc} pos={pos} g={g_start}-{g_end}"
                    arr["drv_MET"][i] = 1
                    arr["met_ex14"][i] = 1
            elif g == "FGFR2":
                if mt in ("Missense_Mutation", "In_Frame_Ins", "In_Frame_Del") and (
                    pc in FGFR2_HOTSPOTS or any(pc.startswith(p) for p in ("S252", "P253", "C382", "N549", "K659", "Y375"))
                ):
                    arr["drv_FGFR2_3"][i] = 1
                    arr["fgfr_mut"][i] = 1
            elif g == "FGFR3":
                if mt in ("Missense_Mutation", "In_Frame_Ins", "In_Frame_Del") and (
                    pc in FGFR3_HOTSPOTS or any(pc.startswith(p) for p in ("S249", "R248", "Y373", "G370", "K650", "G380"))
                ):
                    arr["drv_FGFR2_3"][i] = 1
                    arr["fgfr_mut"][i] = 1
            elif g == "RET":
                if mt in ("Missense_Mutation", "In_Frame_Ins", "In_Frame_Del") and (
                    pc in RET_HOTSPOTS or any(pc.startswith(p) for p in ("M918", "C634", "V804", "A883", "C618", "C620", "C630"))
                ):
                    arr["drv_RET"][i] = 1
                    arr["ret_mut"][i] = 1
            elif g == "ALK":
                if mt in ("Missense_Mutation", "In_Frame_Ins", "In_Frame_Del") and (
                    pc in ALK_HOTSPOTS or any(pc.startswith(p) for p in ("F1174", "R1275", "F1245", "L1196", "G1202", "I1171", "C1156", "G1269"))
                ):
                    arr["drv_ALK"][i] = 1
                    arr["alk_mut"][i] = 1

            # 5 Gene Modifiers
            if g == "TP53":
                arr["mod_TP53"][i] = 1
            elif g == "STK11":
                arr["mod_STK11"][i] = 1
            elif g == "KEAP1":
                arr["mod_KEAP1"][i] = 1
            elif g == "CDKN2A" and mt in TRUNC_TYPES:
                arr["mod_CDKN2A"][i] = 1
                arr["cdkn2a_mut"][i] = 1

            # POLE guard & negative-control passengers
            if g == "POLE" and pc in POLE_EXO_HOTSPOTS:
                arr["pole_exo"][i] = 1
            elif g == "PTPRD":
                arr["nc_PTPRD"][i] = 1
            elif g == "PTPRT":
                arr["nc_PTPRT"][i] = 1
            elif g == "GRIN2A":
                arr["nc_GRIN2A"][i] = 1
            elif g == "TTN":
                arr["nc_TTN"][i] = 1
            elif g == "MUC16":
                arr["nc_MUC16"][i] = 1

    # 2. Discrete Copy Number Alterations (-2 HomDel / +2 High-Level Amp)
    if cna_df is not None and not cna_df.empty:
        c = cna_df.copy()
        c["SAMPLE_ID"] = c["SAMPLE_ID"].astype(str)
        c["ALT_NUM"] = pd.to_numeric(c["ALTERATION"], errors="coerce")
        c = c[c["SAMPLE_ID"].isin(idx_map)]
        for row in c.itertuples(index=False):
            i = idx_map[row.SAMPLE_ID]
            g = str(getattr(row, "HUGO_SYMBOL", "") or "")
            alt = getattr(row, "ALT_NUM", 0)
            if g == "ERBB2" and alt == 2:
                arr["drv_ERBB2"][i] = 1
                arr["erbb2_amp"][i] = 1
            elif g == "MET" and alt == 2:
                arr["drv_MET"][i] = 1
                arr["met_amp"][i] = 1
            elif g == "CDKN2A" and alt == -2:
                arr["mod_CDKN2A"][i] = 1
                arr["cdkn2a_homdel"][i] = 1
            elif g == "TP53" and alt == -2:
                arr["mod_TP53"][i] = 1
            elif g == "MDM2" and alt == 2:
                arr["mod_MDM2"][i] = 1
            elif g == "STK11" and alt == -2:
                arr["mod_STK11"][i] = 1
            elif g == "KEAP1" and alt == -2:
                arr["mod_KEAP1"][i] = 1

    # 3. Structural Variants / Fusions (ALK, RET, FGFR2, FGFR3, MET — strictly separating MET ex14 SVs vs MET fusions!)
    if sv_df is not None and not sv_df.empty:
        sv = sv_df.copy()
        sv["SAMPLE_ID"] = sv["SAMPLE_ID"].astype(str)
        sv = sv[sv["SAMPLE_ID"].isin(idx_map)]
        for _, row in sv.iterrows():
            i = idx_map[row["SAMPLE_ID"]]
            for g, dk, fk in [("ALK", "drv_ALK", "alk_fus"), ("RET", "drv_RET", "ret_fus"), ("FGFR2", "drv_FGFR2_3", "fgfr_fus"), ("FGFR3", "drv_FGFR2_3", "fgfr_fus")]:
                if is_actionable_sv(row, g):
                    arr[dk][i] = 1
                    arr[fk][i] = 1
            if is_met_ex14_sv(row):
                arr["drv_MET"][i] = 1
                arr["met_ex14"][i] = 1
            elif is_actionable_sv(row, "MET"):
                arr["drv_MET"][i] = 1
                arr["met_fus"][i] = 1

    for col_k, v in arr.items():
        feat[col_k] = v
    feat["any_driver"] = (sum(feat[f"drv_{d}"] for d in DRIVERS) > 0).astype(np.int8)
    feat["n_drivers"] = sum(feat[f"drv_{d}"] for d in DRIVERS).astype(np.int8)

    # Primary driver assignment (canonical specificity order)
    pdrv = np.full(n, "None", dtype=object)
    for d in reversed(DRIVERS):
        pdrv = np.where(feat[f"drv_{d}"].values == 1, d, pdrv)
    feat["primary_driver"] = pdrv
    return feat


def load_cohort(study_id: str, subdir: str, prefix: str = "") -> pd.DataFrame:
    d = RAW_DIR / subdir
    cp = pd.read_csv(d / f"{prefix}clinical_patient.tsv", sep="\t", dtype=str, low_memory=False)
    cs = pd.read_csv(d / f"{prefix}clinical_sample.tsv", sep="\t", dtype=str, low_memory=False)
    mut_p = d / f"{prefix}mutations_20g.tsv"
    cna_p = d / f"{prefix}cna_13g.tsv"
    sv_p = d / f"{prefix}sv_12g.tsv"
    mut = pd.read_csv(mut_p, sep="\t", dtype=str, low_memory=False) if mut_p.exists() and mut_p.stat().st_size > 20 else None
    cna = pd.read_csv(cna_p, sep="\t", dtype=str, low_memory=False) if cna_p.exists() and cna_p.stat().st_size > 20 else None
    sv = pd.read_csv(sv_p, sep="\t", dtype=str, low_memory=False) if sv_p.exists() and sv_p.stat().st_size > 20 else None

    feat = build_sample_feature_matrix(study_id, cs, mut, cna, sv)
    # Avoid duplicate non-key columns when merging clinical_sample & clinical_patient
    p_cols = ["PATIENT_ID"] + [c for c in cp.columns if c not in cs.columns and c != "PATIENT_ID"]
    df = cs.merge(cp[p_cols], on="PATIENT_ID", how="left").merge(feat, on="SAMPLE_ID", how="left")
    df["COHORT"] = study_id
    return df


def iptw_delta_rmst(df: pd.DataFrame, tx_col: str, covs: list[str], tau: float = 36.0, n_boot: int = 250, seed: int = 42) -> dict[str, Any]:
    """Overlap-weighted RMST difference at tau months with bootstrap 95% CI & two-sided P."""
    import statsmodels.api as sm
    d = df.dropna(subset=["time_mo", "event", tx_col]).copy()
    d = d[d["time_mo"] > 0].copy()
    n1, n0 = int((d[tx_col] == 1).sum()), int((d[tx_col] == 0).sum())
    if n1 < 12 or n0 < 12:
        return {"n_tx": n1, "n_ctl": n0, "rmst_tx": None, "rmst_ctl": None, "delta_rmst": None, "ci_lo": None, "ci_hi": None, "p_value": None}

    def _calc(sub: pd.DataFrame) -> tuple[float, float, float]:
        X_parts = []
        for c in covs:
            if c not in sub.columns:
                continue
            if sub[c].dtype == object or str(sub[c].dtype) == "category":
                X_parts.append(pd.get_dummies(sub[c].fillna("UNK"), prefix=c, drop_first=True, dtype=float))
            else:
                v = pd.to_numeric(sub[c], errors="coerce")
                X_parts.append(v.fillna(v.median() if v.notna().any() else 0.0).to_frame())
        X = pd.concat(X_parts, axis=1) if X_parts else pd.DataFrame({"const": np.ones(len(sub))})
        y = sub[tx_col].astype(int).values
        X_glm = sm.add_constant(X.reset_index(drop=True), has_constant="add")
        try:
            res_glm = sm.GLM(y, X_glm, family=sm.families.Binomial()).fit(maxiter=200)
            ps = np.clip(np.asarray(res_glm.predict(X_glm), dtype=float), 0.02, 0.98)
        except Exception:
            lr = LogisticRegression(C=1e6, max_iter=500)
            lr.fit(X.values, y)
            ps = np.clip(lr.predict_proba(X.values)[:, 1], 0.02, 0.98)
        ow = np.where(y == 1, 1.0 - ps, ps)

        def _rmst(t_arr, e_arr, w_arr):
            kmf = KaplanMeierFitter()
            kmf.fit(t_arr, event_observed=e_arr, weights=w_arr)
            sf = kmf.survival_function_
            times = sf.index.values
            surv = sf.iloc[:, 0].values
            grid_t = np.concatenate(([0.0], times[times < tau], [tau]))
            # Step-function right-continuous integration
            area = 0.0
            for j in range(len(grid_t) - 1):
                t_a, t_b = grid_t[j], grid_t[j + 1]
                idx = np.searchsorted(times, t_a, side="right") - 1
                s_val = surv[idx] if idx >= 0 else 1.0
                area += s_val * (t_b - t_a)
            return float(area)

        m1 = y == 1
        m0 = y == 0
        r1 = _rmst(sub.loc[m1, "time_mo"].values, sub.loc[m1, "event"].values, ow[m1])
        r0 = _rmst(sub.loc[m0, "time_mo"].values, sub.loc[m0, "event"].values, ow[m0])
        return r1, r0, r1 - r0

    r1, r0, delta = _calc(d)
    rng = np.random.default_rng(seed)
    boots = []
    idx_all = np.arange(len(d))
    for _ in range(n_boot):
        bi = rng.choice(idx_all, size=len(d), replace=True)
        bs = d.iloc[bi]
        if (bs[tx_col] == 1).sum() < 5 or (bs[tx_col] == 0).sum() < 5:
            continue
        try:
            _, _, bd = _calc(bs)
            boots.append(bd)
        except Exception:
            continue
    se = float(np.std(boots, ddof=1)) if len(boots) > 10 else np.nan
    ci_lo = delta - 1.959964 * se if np.isfinite(se) else np.nan
    ci_hi = delta + 1.959964 * se if np.isfinite(se) else np.nan
    pv = float(2.0 * stats.norm.sf(abs(delta / se))) if (np.isfinite(se) and se > 0) else np.nan
    return {
        "n_tx": n1, "n_ctl": n0,
        "rmst_tx": round(r1, 2), "rmst_ctl": round(r0, 2),
        "delta_rmst": round(delta, 2),
        "delta_rmst_raw": float(delta),
        "se": round(se, 3) if np.isfinite(se) else None,
        "ci_lo": round(ci_lo, 2) if np.isfinite(ci_lo) else None,
        "ci_hi": round(ci_hi, 2) if np.isfinite(ci_hi) else None,
        "p_value": pv if np.isfinite(pv) else None,
    }


def dedup_patient_table(
    df: pd.DataFrame,
    prefer_met: bool = False,
    time_col: str | None = None,
    max_time: float | None = None,
) -> pd.DataFrame:
    """Deduplicate sample table to 1 canonical sample per unique PATIENT_ID.

    When ``time_col`` is supplied (e.g., MSK-CHORD ``SPECIMEN_START_DATE``), strictly
    enforces chronological baseline deduplication (dropping any ``time_col > max_time``
    specimen and sorting purely by ``[PATIENT_ID, time_col, SAMPLE_ID]`` with ZERO
    driver/WGD/outcome priority to guarantee zero post-baseline future-specimen leakage).
    """
    d = df.copy()
    if time_col is not None:
        assert time_col in d.columns, f"Missing time_col {time_col} for chronological dedup"
        d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
        assert d[time_col].notna().all(), f"NaN values in {time_col} during chronological dedup"
        if max_time is not None:
            d = d[d[time_col] <= max_time].copy()
        d = d.sort_values(["PATIENT_ID", time_col, "SAMPLE_ID"], ascending=[True, True, True])
        out = d.drop_duplicates("PATIENT_ID", keep="first").reset_index(drop=True)
        if max_time is not None:
            assert int((out[time_col] > max_time).sum()) == 0, "Post-baseline specimen leaked after chronological dedup!"
        return out
    d["_is_met_sort"] = (d["SAMPLE_TYPE"].astype(str).str.lower().str.contains("metast")).astype(int) if "SAMPLE_TYPE" in d.columns else 0
    d["_has_drv"] = d["any_driver"].astype(int)
    d["_has_wgd"] = d["mod_WGD"].notna().astype(int) if "mod_WGD" in d.columns else 0
    asc = [True, False, False, not prefer_met, True]
    d = d.sort_values(["PATIENT_ID", "_has_drv", "_has_wgd", "_is_met_sort", "SAMPLE_ID"], ascending=asc)
    return d.drop_duplicates("PATIENT_ID", keep="first").drop(columns=["_is_met_sort", "_has_drv", "_has_wgd"]).reset_index(drop=True)


def add_standard_cols(df: pd.DataFrame, cohort_key: str) -> pd.DataFrame:
    d = df.copy()
    d["lineage"] = d["CANCER_TYPE"].map(norm_lineage) if "CANCER_TYPE" in d.columns else "Other Solid"

    # Sample type (Primary vs Metastasis)
    if "SAMPLE_TYPE" in d.columns:
        st = d["SAMPLE_TYPE"].astype(str).str.lower()
        d["is_met"] = np.where(st.str.contains("metast"), 1, np.where(st.str.contains("prim"), 0, np.nan))
    else:
        d["is_met"] = 1.0 if cohort_key in ("POG570", "UMich_Met500", "DFCI_Mel") else 0.0

    # Purity (native TUMOR_PURTITY for OrigiMed!)
    if cohort_key == "OrigiMed":
        p_raw = pd.to_numeric(d.get("TUMOR_PURTITY"), errors="coerce")
        d["purity"] = np.where(p_raw > 1.0, p_raw / 100.0, p_raw)
    elif cohort_key == "MSK_50K":
        p1 = pd.to_numeric(d.get("FACETS_PURITY"), errors="coerce")
        p2 = pd.to_numeric(d.get("TUMOR_PURITY"), errors="coerce")
        p2 = np.where(p2 > 1.0, p2 / 100.0, p2)
        d["purity"] = p1.fillna(pd.Series(p2, index=d.index))
    elif cohort_key == "MSK_CHORD":
        p2 = pd.to_numeric(d.get("TUMOR_PURITY"), errors="coerce")
        d["purity"] = np.where(p2 > 1.0, p2 / 100.0, p2)
    elif cohort_key == "TCGA_32":
        d["purity"] = pd.to_numeric(d.get("ABS_PURITY"), errors="coerce")
    elif cohort_key in ("PCAWG", "OncoSG", "DFCI_Mel"):
        p_raw = pd.to_numeric(d.get("PURITY"), errors="coerce")
        d["purity"] = np.where(p_raw > 1.0, p_raw / 100.0, p_raw)
    elif cohort_key == "DFCI_CRC":
        p_raw = pd.to_numeric(d.get("TUMOR_PURITY"), errors="coerce")
        d["purity"] = np.where(p_raw > 1.0, p_raw / 100.0, p_raw)
    else:
        d["purity"] = np.nan

    # TMB & MSI & Hypermutation Guard
    tmb_col = "TMB_SCORE" if "TMB_SCORE" in d.columns else ("TMB_NONSYNONYMOUS" if "TMB_NONSYNONYMOUS" in d.columns else None)
    d["tmb"] = pd.to_numeric(d[tmb_col], errors="coerce") if tmb_col else np.nan
    msi_h = np.zeros(len(d), dtype=int)
    if cohort_key != "OrigiMed":
        if "MSI_TYPE" in d.columns:
            msi_h |= d["MSI_TYPE"].astype(str).str.lower().str.contains("instab|msi-h|high", na=False).astype(int).values
        if "MSI_STATUS" in d.columns:
            msi_h |= d["MSI_STATUS"].astype(str).str.lower().str.contains("msi-h|high|instab", na=False).astype(int).values
        if "MSI_SCORE_MANTIS" in d.columns:
            msi_h |= (pd.to_numeric(d["MSI_SCORE_MANTIS"], errors="coerce") >= 0.4).astype(int).values
        if "MSI_SCORE" in d.columns:
            msi_h |= (pd.to_numeric(d["MSI_SCORE"], errors="coerce") >= 10.0).astype(int).values
    d["is_msi_h"] = msi_h
    d["is_hypermut"] = ((d["is_msi_h"] == 1) | (d["tmb"].fillna(0) >= 20.0) | (d["pole_exo"] == 1)).astype(int)

    # WGD (explicit platform-verified WGD!)
    if cohort_key == "MSK_50K":
        w = d["FACETS_WGD"].astype(str).str.upper()
        d["mod_WGD"] = np.where(w == "TRUE", 1.0, np.where(w == "FALSE", 0.0, np.nan))
    elif cohort_key == "TCGA_32":
        gd = pd.to_numeric(d.get("ABS_WGD"), errors="coerce")
        d["mod_WGD"] = np.where(gd >= 1, 1.0, np.where(gd == 0, 0.0, np.nan))
    elif cohort_key == "PCAWG":
        w = d["WGD"].astype(str).str.lower()
        d["mod_WGD"] = np.where(w == "wgd", 1.0, np.where(w == "no_wgd", 0.0, np.nan))
    elif cohort_key == "DFCI_Mel":
        pl = pd.to_numeric(d.get("PLOIDY"), errors="coerce")
        d["mod_WGD"] = np.where(pl >= 2.5, 1.0, np.where(pl.notna(), 0.0, np.nan))
    else:
        if "mod_WGD" not in d.columns:
            d["mod_WGD"] = np.nan

    # Composite modifier burden (strictly 5-gene count everywhere + 6-modifier count including WGD where WGD available!)
    d["mod_count_5"] = sum(d[f"mod_{m}"].astype(int) for m in MOD_GENE_5)
    d["mod_count_6"] = d["mod_count_5"] + d["mod_WGD"].fillna(0).astype(int)
    d["mod_tier_5"] = np.where(d["mod_count_5"] == 0, "0_WT", np.where(d["mod_count_5"] == 1, "1_Mod", "2plus_Mod"))
    d["mod_tier_6"] = np.where(d["mod_count_6"] == 0, "0_WT", np.where(d["mod_count_6"] == 1, "1_Mod", "2plus_Mod"))
    d["any_mod_5"] = (d["mod_count_5"] >= 1).astype(int)
    d["any_mod_6"] = (d["mod_count_6"] >= 1).astype(int)

    # Negative-control composite indicators
    d["nc_panel_any"] = ((d["nc_PTPRD"] == 1) | (d["nc_PTPRT"] == 1) | (d["nc_GRIN2A"] == 1)).astype(int)
    d["nc_wes_any"] = ((d["nc_TTN"] == 1) | (d["nc_MUC16"] == 1)).astype(int)

    # True Baseline Age & Sex (STRICTLY exclude CURRENT_AGE_DEID from MSK-CHORD to prevent reverse-causality leakage!)
    if cohort_key == "MSK_CHORD":
        d["age"] = np.nan
    else:
        age_col = next((c for c in ["AGE_AT_DX", "CDR_AGE", "DIAGNOSIS AGE", "AGE"] if c in d.columns), None)
        d["age"] = pd.to_numeric(d[age_col], errors="coerce") if age_col else np.nan
    sex_col = next((c for c in ["SEX", "GENDER"] if c in d.columns), None)
    d["is_male"] = (d[sex_col].astype(str).str.upper().str.startswith("M")).astype(int) if sex_col else 0

    # OS (strictly excluded for OrigiMed, UMich, DFCI CRC!)
    if cohort_key in ("OrigiMed", "UMich_Met500", "DFCI_CRC"):
        d["os_mo"] = np.nan
        d["os_ev"] = np.nan
    elif cohort_key == "TCGA_32":
        d["os_mo"] = pd.to_numeric(d.get("CDR_OS_TIME"), errors="coerce") / 30.4375
        d["os_ev"] = pd.to_numeric(d.get("CDR_OS"), errors="coerce")
    else:
        d["os_mo"] = pd.to_numeric(d.get("OS_MONTHS"), errors="coerce")
        d["os_ev"] = np.where(d["OS_STATUS"].astype(str).str.startswith("1"), 1.0,
                              np.where(d["OS_STATUS"].astype(str).str.startswith("0"), 0.0, np.nan)) if "OS_STATUS" in d.columns else np.nan

    return d


def main() -> None:
    print("=========================================================================")
    print("Pan-Cancer Actionable Driver Study (PanCancer) — 10-Cohort Driver x Co-Mutation Modifier Analysis Engine")
    print("=========================================================================")

    # 1. Load & Harmonize All 10 Cohorts
    m50_s = load_cohort("MSK_50K", "msk_impact_50k_2026")
    mch_s = load_cohort("MSK_CHORD", "msk_chord_2024")
    ori_s = load_cohort("OrigiMed", "pan_origimed_2020")
    tcga_s = load_cohort("TCGA_32", "tcga_pancan_2018", prefix="tcga32_")
    pc_s = load_cohort("PCAWG", "pancan_pcawg_2020")
    pg_s = load_cohort("POG570", "pog570_bcgsc_2020")
    um_s = load_cohort("UMich_Met500", "metastatic_solid_tumors_mich_2017")
    osg_s = load_cohort("OncoSG", "luad_oncosg_2020")
    crc_s = load_cohort("DFCI_CRC", "coadread_dfci_2016")
    mel_s = load_cohort("DFCI_Mel", "mel_dfci_2019")

    # Attach TCGA official Xena CDR OS & NCI GDC ABSOLUTE WGD/purity/ploidy
    tcga_cdr = pd.read_csv(RAW_DIR / "tcga_pancan_2018/TCGA_CDR_Survival_S1_20171025.tsv", sep="\t", low_memory=False)
    tcga_cdr = tcga_cdr.drop_duplicates("_PATIENT").rename(columns={"_PATIENT": "PATIENT_ID", "OS": "CDR_OS", "OS.time": "CDR_OS_TIME", "PFI": "CDR_PFI", "PFI.time": "CDR_PFI_TIME", "age_at_initial_pathologic_diagnosis": "CDR_AGE"})
    tcga_abs = pd.read_csv(RAW_DIR / "tcga_pancan_2018/TCGA_ABSOLUTE_WGD_mastercalls.tsv", sep="\t", low_memory=False)
    tcga_abs = tcga_abs.drop_duplicates("array").rename(columns={"array": "SAMPLE_ID", "purity": "ABS_PURITY", "ploidy": "ABS_PLOIDY", "Genome doublings": "ABS_WGD"})
    tcga_s = tcga_s.merge(tcga_cdr[["PATIENT_ID", "CDR_OS", "CDR_OS_TIME", "CDR_PFI", "CDR_PFI_TIME", "CDR_AGE"]], on="PATIENT_ID", how="left")
    tcga_s = tcga_s.merge(tcga_abs[["SAMPLE_ID", "ABS_PURITY", "ABS_PLOIDY", "ABS_WGD"]], on="SAMPLE_ID", how="left")
    if "AGE" in tcga_s.columns:
        tcga_s["AGE"] = pd.to_numeric(tcga_s["AGE"], errors="coerce").fillna(pd.to_numeric(tcga_s["CDR_AGE"], errors="coerce"))

    # Add standardized columns
    m50_s = add_standard_cols(m50_s, "MSK_50K")
    # Link MSK-50K FACETS_WGD onto MSK-CHORD strictly by EXACT SAMPLE_ID match (zero cross-specimen / future WGD leakage!)
    m50_sid_wgd = m50_s.drop_duplicates("SAMPLE_ID").set_index("SAMPLE_ID")["mod_WGD"].rename("mod_WGD_from_50k")
    mch_s = mch_s.merge(m50_sid_wgd, on="SAMPLE_ID", how="left")
    mch_s["mod_WGD"] = mch_s["mod_WGD_from_50k"]
    mch_s = add_standard_cols(mch_s, "MSK_CHORD")
    ori_s = add_standard_cols(ori_s, "OrigiMed")
    tcga_s = add_standard_cols(tcga_s, "TCGA_32")
    pc_s = add_standard_cols(pc_s, "PCAWG")
    pc_s["is_icgc_non_tcga"] = (~pc_s["PROJECT_CODE"].astype(str).str.contains("US$", na=False)).astype(int) if "PROJECT_CODE" in pc_s.columns else 1
    pg_s = add_standard_cols(pg_s, "POG570")
    um_s = add_standard_cols(um_s, "UMich_Met500")
    osg_s = add_standard_cols(osg_s, "OncoSG")
    crc_s = add_standard_cols(crc_s, "DFCI_CRC")
    mel_s = add_standard_cols(mel_s, "DFCI_Mel")

    # Attach exact MSK-CHORD specimen sequencing timestamp before deduplication (ZERO future-specimen leakage!)
    mc_spec_tl = pd.read_csv(RAW_DIR / "msk_chord_2024/timelines/data_timeline_specimen.txt", sep="\t", low_memory=False)
    mc_spec_tl["SPECIMEN_START_DATE"] = pd.to_numeric(mc_spec_tl["START_DATE"], errors="coerce")
    mc_spec_map = mc_spec_tl[["PATIENT_ID", "SAMPLE_ID", "SPECIMEN_START_DATE"]].drop_duplicates(["PATIENT_ID", "SAMPLE_ID"])
    mch_s = mch_s.merge(mc_spec_map, on=["PATIENT_ID", "SAMPLE_ID"], how="left")
    assert mch_s["SPECIMEN_START_DATE"].notna().all(), "Missing SPECIMEN_START_DATE in MSK-CHORD!"
    n_mch_post_baseline_specimens = int((mch_s["SPECIMEN_START_DATE"] > 0).sum())

    # Patient-level deduplicated tables
    m50_pt = dedup_patient_table(m50_s)
    # Strictly chronological Day-0 baseline deduplication for MSK-CHORD (ZERO driver-priority future specimen leakage!)
    mch_pt = dedup_patient_table(mch_s, time_col="SPECIMEN_START_DATE", max_time=0.0)
    assert len(mch_pt) == mch_s["PATIENT_ID"].nunique(), f"Lost MSK-CHORD patients in Day-0 dedup: {len(mch_pt)} vs {mch_s['PATIENT_ID'].nunique()}"
    assert int((mch_pt["SPECIMEN_START_DATE"] > 0).sum()) == 0, "Future specimen leaked into mch_pt!"
    ori_pt = dedup_patient_table(ori_s)
    tcga_pt = dedup_patient_table(tcga_s)
    pc_pt = dedup_patient_table(pc_s)
    pg_pt = dedup_patient_table(pg_s)
    um_pt = dedup_patient_table(um_s)
    osg_pt = dedup_patient_table(osg_s)
    crc_pt = dedup_patient_table(crc_s)
    mel_pt = dedup_patient_table(mel_s)

    # Exact MSK deduplication (ZERO MSK-on-MSK external validation!)
    msk_overlap_pts = set(m50_pt["PATIENT_ID"]).intersection(set(mch_pt["PATIENT_ID"]))
    msk_union_pts = set(m50_pt["PATIENT_ID"]).union(set(mch_pt["PATIENT_ID"]))
    non_msk_cohorts = [
        ("OrigiMed", ori_pt), ("TCGA_32", tcga_pt), ("PCAWG", pc_pt), ("POG570", pg_pt),
        ("UMich_Met500", um_pt), ("OncoSG", osg_pt), ("DFCI_CRC", crc_pt), ("DFCI_Mel", mel_pt),
    ]
    non_msk_total = sum(len(df) for _, df in non_msk_cohorts)
    pcawg_tcga_overlap = int((pc_pt["is_icgc_non_tcga"] == 0).sum())
    total_dedup_10 = len(msk_union_pts) + non_msk_total
    total_dedup_strict = total_dedup_10 - pcawg_tcga_overlap

    print(f"[DEDUP] MSK-50K={len(m50_pt):,}, MSK-CHORD={len(mch_pt):,}, overlap={len(msk_overlap_pts):,} -> Unique MSK={len(msk_union_pts):,}")
    print(f"[DEDUP] 8 Non-MSK cohorts={non_msk_total:,} (PCAWG TCGA-US overlap={pcawg_tcga_overlap}) -> Total 10-cohort unique={total_dedup_10:,} (strict non-TCGA PCAWG={total_dedup_strict:,})")

    # 2. Cohort Summaries (Table 1!)
    all_10 = [("MSK_50K", m50_pt), ("MSK_CHORD", mch_pt)] + non_msk_cohorts
    cohort_summaries = {}
    for cname, df in all_10:
        mss = df[df["is_hypermut"] == 0]
        drv_counts = {d: int(mss[f"drv_{d}"].sum()) for d in DRIVERS}
        mod_counts = {m: int((mss[f"mod_{m}"] == 1).sum()) for m in MODIFIERS}
        wgd_eval = int(mss["mod_WGD"].notna().sum())
        cohort_summaries[cname] = {
            "n_patients": int(len(df)),
            "n_mss": int(len(mss)),
            "n_hypermut": int((df["is_hypermut"] == 1).sum()),
            "pct_metastatic": round(100.0 * float((df["is_met"] == 1).mean()), 1) if df["is_met"].notna().any() else None,
            "n_primary": int((df["is_met"] == 0).sum()),
            "n_metastatic": int((df["is_met"] == 1).sum()),
            "n_any_driver_mss": int(mss["any_driver"].sum()),
            "pct_any_driver_mss": round(100.0 * float(mss["any_driver"].mean()), 2),
            "drivers_mss": drv_counts,
            "modifiers_mss": mod_counts,
            "wgd_eval_mss": wgd_eval,
            "wgd_pct_mss": round(100.0 * mod_counts["WGD"] / wgd_eval, 1) if wgd_eval > 0 else None,
            "os_eval_n": int((df["os_mo"].notna() & (df["os_mo"] > 0) & df["os_ev"].notna()).sum()),
            "os_events_n": int(df.loc[df["os_mo"].notna() & (df["os_mo"] > 0), "os_ev"].sum()) if df["os_ev"].notna().any() else 0,
        }
        print(f"  {cname:13s}: N={len(df):6,} (MSS={len(mss):6,}) | AnyDrv={cohort_summaries[cname]['n_any_driver_mss']:5,} ({cohort_summaries[cname]['pct_any_driver_mss']:5.2f}%) | WGD={cohort_summaries[cname]['wgd_pct_mss']}% | OS_eval={cohort_summaries[cname]['os_eval_n']:,}")

    # =========================================================================
    # 3. DRIVER x MODIFIER CO-OCCURRENCE & MUTUAL EXCLUSIVITY MATRIX (Figure 1)
    #    Three-Continent Comparison: MSK-50K (US) + OrigiMed (East Asia) + TCGA (Primary WES)
    # =========================================================================
    cooccur = {}
    for cname, df in [("MSK_50K", m50_pt), ("OrigiMed", ori_pt), ("TCGA_32", tcga_pt), ("MSK_CHORD", mch_pt)]:
        mss = df[df["is_hypermut"] == 0].copy()
        mat = {}
        for d in DRIVERS:
            sub_d = mss[mss[f"drv_{d}"] == 1]
            sub_nod = mss[mss[f"drv_{d}"] == 0]
            mat[d] = {"n_driver": int(len(sub_d)), "modifiers": {}}
            for m in MODIFIERS:
                valid_d = sub_d[sub_d[f"mod_{m}"].notna()]
                valid_nod = sub_nod[sub_nod[f"mod_{m}"].notna()]
                if len(valid_d) == 0:
                    mat[d]["modifiers"][m] = {"n_eval": 0, "k": 0, "pct": None, "or": None, "p": None}
                    continue
                k1, n1 = int((valid_d[f"mod_{m}"] == 1).sum()), len(valid_d)
                k0, n0 = int((valid_nod[f"mod_{m}"] == 1).sum()), len(valid_nod)
                _, lo, hi = wilson_ci(k1, n1)
                ho = haldane_or_ci(k1, n1 - k1, k0, n0 - k0)
                mat[d]["modifiers"][m] = {
                    "n_eval": n1, "k": k1, "pct": round(100.0 * k1 / n1, 1),
                    "ci_lo": round(100.0 * lo, 1), "ci_hi": round(100.0 * hi, 1),
                    "or_vs_nodrv": ho["or"], "or_ci_lo": ho["ci_lo"], "or_ci_hi": ho["ci_hi"], "p_fisher": ho["p"],
                }
        cooccur[cname] = mat

    # Classic Context-Specificity Check: MDM2 Amp vs TP53 Mut Mutual Exclusivity + STK11/KEAP1 Co-Occurrence in KRAS G12C!
    m50_mss = m50_pt[m50_pt["is_hypermut"] == 0].copy()
    m50_drv = m50_mss[m50_mss["any_driver"] == 1].copy()
    mdm2_tp53_all = haldane_or_ci(
        int(((m50_mss["mod_MDM2"] == 1) & (m50_mss["mod_TP53"] == 1)).sum()),
        int(((m50_mss["mod_MDM2"] == 1) & (m50_mss["mod_TP53"] == 0)).sum()),
        int(((m50_mss["mod_MDM2"] == 0) & (m50_mss["mod_TP53"] == 1)).sum()),
        int(((m50_mss["mod_MDM2"] == 0) & (m50_mss["mod_TP53"] == 0)).sum()),
    )
    mdm2_tp53_drv = haldane_or_ci(
        int(((m50_drv["mod_MDM2"] == 1) & (m50_drv["mod_TP53"] == 1)).sum()),
        int(((m50_drv["mod_MDM2"] == 1) & (m50_drv["mod_TP53"] == 0)).sum()),
        int(((m50_drv["mod_MDM2"] == 0) & (m50_drv["mod_TP53"] == 1)).sum()),
        int(((m50_drv["mod_MDM2"] == 0) & (m50_drv["mod_TP53"] == 0)).sum()),
    )
    kras_sub = m50_mss[m50_mss["drv_KRAS_G12C"] == 1]
    stk_keap_kras = haldane_or_ci(
        int(((kras_sub["mod_STK11"] == 1) & (kras_sub["mod_KEAP1"] == 1)).sum()),
        int(((kras_sub["mod_STK11"] == 1) & (kras_sub["mod_KEAP1"] == 0)).sum()),
        int(((kras_sub["mod_STK11"] == 0) & (kras_sub["mod_KEAP1"] == 1)).sum()),
        int(((kras_sub["mod_STK11"] == 0) & (kras_sub["mod_KEAP1"] == 0)).sum()),
    )
    print(f"\n[Specificity] MDM2 Amp vs TP53 Mut Mutual Exclusivity (MSK-50K Driver+): OR={mdm2_tp53_drv['or']} (P={mdm2_tp53_drv['p']:.2e})")
    print(f"[Specificity] STK11 x KEAP1 Co-Occurrence in KRAS G12C (MSK-50K): OR={stk_keap_kras['or']} (P={stk_keap_kras['p']:.2e})")

    # East Asian (OrigiMed + OncoSG) vs Western (MSK-50K + TCGA) Driver x Modifier Divergence
    # Includes crude Haldane-Anscombe OR, lineage-stratified Mantel-Haenszel aOR, BH-FDR q-values, AND pure NSCLC/LUAD sensitivity!
    from statsmodels.stats.contingency_tables import StratifiedTable
    from statsmodels.stats.multitest import multipletests as _mt_bh

    ea_vs_west = {}
    ea_vs_west_nsclc = {}
    ea_pool = pd.concat([ori_pt[ori_pt["is_hypermut"] == 0], osg_pt[osg_pt["is_hypermut"] == 0]], ignore_index=True)
    we_pool = pd.concat([m50_pt[m50_pt["is_hypermut"] == 0], tcga_pt[tcga_pt["is_hypermut"] == 0]], ignore_index=True)
    ea_pool["is_ea"] = 1
    we_pool["is_ea"] = 0
    both_reg = pd.concat([ea_pool, we_pool], ignore_index=True)

    crude_p_keys: list[tuple[str, str]] = []
    crude_p_vals: list[float] = []
    mh_p_keys: list[tuple[str, str]] = []
    mh_p_vals: list[float] = []

    for d in DRIVERS:
        ea_d = ea_pool[ea_pool[f"drv_{d}"] == 1]
        we_d = we_pool[we_pool[f"drv_{d}"] == 1]
        sub_reg_d = both_reg[both_reg[f"drv_{d}"] == 1].copy()
        ea_vs_west[d] = {"ea_n": int(len(ea_d)), "west_n": int(len(we_d)), "modifiers": {}}
        for m in MOD_GENE_5:
            k_e, n_e = int((ea_d[f"mod_{m}"] == 1).sum()), len(ea_d)
            k_w, n_w = int((we_d[f"mod_{m}"] == 1).sum()), len(we_d)
            ho = haldane_or_ci(k_e, n_e - k_e, k_w, n_w - k_w) if (n_e > 0 and n_w > 0) else {}

            # Mantel-Haenszel lineage-stratified OR across shared cancer lineages (both EA and West >= 1 patient)
            tables_mh = []
            shared_lins = []
            for lin_name, lg in sub_reg_d.groupby("lineage"):
                le = lg[lg["is_ea"] == 1]
                lw = lg[lg["is_ea"] == 0]
                if len(le) >= 1 and len(lw) >= 1:
                    a1 = int((le[f"mod_{m}"] == 1).sum())
                    b1 = int((le[f"mod_{m}"] == 0).sum())
                    c1 = int((lw[f"mod_{m}"] == 1).sum())
                    d1 = int((lw[f"mod_{m}"] == 0).sum())
                    if (a1 + c1) > 0 and (b1 + d1) > 0:
                        tables_mh.append(np.array([[a1, b1], [c1, d1]], dtype=float))
                        shared_lins.append(lin_name)
            mh_or, mh_lo, mh_hi, mh_p = None, None, None, None
            if len(tables_mh) >= 1:
                try:
                    st_mh = StratifiedTable(tables_mh)
                    or_val = float(st_mh.oddsratio_pooled)
                    ci_l, ci_h = st_mh.oddsratio_pooled_confint()
                    p_mh_val = float(st_mh.test_null_odds().pvalue)
                    if np.isfinite(or_val) and np.isfinite(ci_l) and np.isfinite(ci_h) and or_val > 0:
                        mh_or = round(or_val, 3)
                        mh_lo = round(float(ci_l), 3)
                        mh_hi = round(float(ci_h), 3)
                        mh_p = p_mh_val
                except Exception:
                    pass
            # Fallback/complement: lineage-adjusted logistic regression if MH failed or for sparse tables
            if mh_or is None and len(tables_mh) >= 1:
                try:
                    tabs_c = [t + 0.5 for t in tables_mh]
                    st_c = StratifiedTable(tabs_c)
                    or_val = float(st_c.oddsratio_pooled)
                    ci_l, ci_h = st_c.oddsratio_pooled_confint()
                    p_mh_val = float(st_c.test_null_odds().pvalue)
                    if np.isfinite(or_val) and np.isfinite(ci_l) and np.isfinite(ci_h):
                        mh_or, mh_lo, mh_hi, mh_p = round(or_val, 3), round(float(ci_l), 3), round(float(ci_h), 3), p_mh_val
                except Exception:
                    pass

            ea_vs_west[d]["modifiers"][m] = {
                "ea_pct": round(100.0 * k_e / max(1, n_e), 1), "ea_k": k_e, "ea_n": n_e,
                "west_pct": round(100.0 * k_w / max(1, n_w), 1), "west_k": k_w, "west_n": n_w,
                "or_ea_vs_west": ho.get("or"), "or_ci_lo": ho.get("ci_lo"), "or_ci_hi": ho.get("ci_hi"), "p": ho.get("p"),
                "mh_lineage_or": mh_or, "mh_ci_lo": mh_lo, "mh_ci_hi": mh_hi, "mh_p": mh_p,
                "n_shared_lineages": len(shared_lins),
                "bh_q_crude_35": None, "bh_q_mh_35": None,
            }
            if ho.get("p") is not None:
                crude_p_keys.append((d, m))
                crude_p_vals.append(float(ho["p"]))
            if mh_p is not None and np.isfinite(mh_p):
                mh_p_keys.append((d, m))
                mh_p_vals.append(float(mh_p))

    if crude_p_vals:
        q_cr = _mt_bh(crude_p_vals, method="fdr_bh")[1]
        for (dk, mk), qv in zip(crude_p_keys, q_cr):
            ea_vs_west[dk]["modifiers"][mk]["bh_q_crude_35"] = float(qv)
    if mh_p_vals:
        q_mh = _mt_bh(mh_p_vals, method="fdr_bh")[1]
        for (dk, mk), qv in zip(mh_p_keys, q_mh):
            ea_vs_west[dk]["modifiers"][mk]["bh_q_mh_35"] = float(qv)

    # Pure NSCLC/LUAD East Asian vs Western comparison (completely eliminates melanoma/thyroid/CRC case-mix!)
    ea_nsclc = ea_pool[ea_pool["lineage"] == "NSCLC"]
    we_nsclc = we_pool[we_pool["lineage"] == "NSCLC"]
    nsclc_p_keys, nsclc_p_vals = [], []
    for d in DRIVERS:
        en_d = ea_nsclc[ea_nsclc[f"drv_{d}"] == 1]
        wn_d = we_nsclc[we_nsclc[f"drv_{d}"] == 1]
        ea_vs_west_nsclc[d] = {"ea_n": int(len(en_d)), "west_n": int(len(wn_d)), "modifiers": {}}
        for m in MOD_GENE_5:
            k_e, n_e = int((en_d[f"mod_{m}"] == 1).sum()), len(en_d)
            k_w, n_w = int((wn_d[f"mod_{m}"] == 1).sum()), len(wn_d)
            ho = haldane_or_ci(k_e, n_e - k_e, k_w, n_w - k_w) if (n_e >= 5 and n_w >= 5) else {}
            ea_vs_west_nsclc[d]["modifiers"][m] = {
                "ea_pct": round(100.0 * k_e / max(1, n_e), 1) if n_e > 0 else None, "ea_k": k_e, "ea_n": n_e,
                "west_pct": round(100.0 * k_w / max(1, n_w), 1) if n_w > 0 else None, "west_k": k_w, "west_n": n_w,
                "or_ea_vs_west": ho.get("or"), "ci_lo": ho.get("ci_lo"), "ci_hi": ho.get("ci_hi"), "p": ho.get("p"),
                "bh_q_nsclc": None,
            }
            if ho.get("p") is not None:
                nsclc_p_keys.append((d, m))
                nsclc_p_vals.append(float(ho["p"]))
    if nsclc_p_vals:
        q_ns = _mt_bh(nsclc_p_vals, method="fdr_bh")[1]
        for (dk, mk), qv in zip(nsclc_p_keys, q_ns):
            ea_vs_west_nsclc[dk]["modifiers"][mk]["bh_q_nsclc"] = float(qv)

    # =========================================================================
    # 4. PRIMARY VS METASTASIS CROSS-SECTIONAL ENRICHMENT & SAME-PATIENT 1:1 PAIRS
    #    (a) Cross-sectional MSK-50K (Unadjusted, Cancer/Purity/TMB Adjusted, IPW Biopsy-Weighted)
    #    (b) Same-Patient Callable Exact-Cancer-Type 1:1 Primary-vs-Metastasis Pairs in MSK-50K (Undated!)
    #    (c) External Non-MSK East Asian Replication in China OrigiMed (N=10,194, native TUMOR_PURTITY!)
    #    (d) Metastatic Non-MSK (POG570 + UMich Met500) vs Predominantly Primary TCGA PanCanAtlas
    # =========================================================================
    import statsmodels.api as sm

    def compute_met_enrichment(df_in: pd.DataFrame, mods: list[str], use_purity: bool = True, restrict_driver: bool = False) -> dict[str, Any]:
        sub = df_in[(df_in["is_hypermut"] == 0) & (df_in["is_met"].isin([0, 1]))].copy()
        if restrict_driver:
            sub = sub[sub["any_driver"] == 1].copy()
        sub["is_met_int"] = sub["is_met"].astype(int)
        sub["tmb_log"] = np.log1p(sub["tmb"].fillna(sub["tmb"].median() if sub["tmb"].notna().any() else 3.0).clip(lower=0))
        sub["pur_clean"] = sub["purity"].fillna(sub["purity"].median() if sub["purity"].notna().any() else 0.4)
        sub["age_clean"] = sub["age"].fillna(sub["age"].median() if sub["age"].notna().any() else 60.0)
        # Keep top lineages with >=25 samples to prevent separation
        lin_cnt = sub["lineage"].value_counts()
        sub["lin_grp"] = np.where(sub["lineage"].isin(lin_cnt[lin_cnt >= 25].index), sub["lineage"], "Other Solid")

        # Biopsy-propensity IPW weights for is_met given lineage + purity + tmb_log + age_clean + is_male
        lin_d = pd.get_dummies(sub["lin_grp"], prefix="lin", drop_first=True, dtype=float)
        cov_cols = ["tmb_log", "age_clean", "is_male"] + (["pur_clean"] if use_purity else [])
        X_ps = pd.concat([sub[cov_cols], lin_d], axis=1)
        lr_ps = LogisticRegression(C=5.0, max_iter=500).fit(X_ps.values, sub["is_met_int"].values)
        ps = np.clip(lr_ps.predict_proba(X_ps.values)[:, 1], 0.05, 0.95)
        p_marg = float(sub["is_met_int"].mean())
        sub["ipw"] = np.where(sub["is_met_int"] == 1, p_marg / ps, (1.0 - p_marg) / (1.0 - ps))
        sub["ipw"] = np.clip(sub["ipw"], 0.1, 10.0)

        out = {"n_total": int(len(sub)), "n_primary": int((sub["is_met_int"] == 0).sum()), "n_metastatic": int((sub["is_met_int"] == 1).sum()), "by_modifier": {}}
        for m in mods:
            col = f"mod_{m}"
            s_m = sub[sub[col].notna()].copy()
            if len(s_m) < 50:
                continue
            y = s_m[col].astype(int)
            p_pr = s_m[s_m["is_met_int"] == 0][col]
            p_mt = s_m[s_m["is_met_int"] == 1][col]
            k_mt, n_mt = int((p_mt == 1).sum()), len(p_mt)
            k_pr, n_pr = int((p_pr == 1).sum()), len(p_pr)
            crude = haldane_or_ci(k_mt, n_mt - k_mt, k_pr, n_pr - k_pr)

            # Multivariable Logistic adjusted for cancer type + purity + TMB
            ld_m = pd.get_dummies(s_m["lin_grp"], prefix="lin", drop_first=True, dtype=float)
            Xm = sm.add_constant(pd.concat([s_m[["is_met_int"] + cov_cols], ld_m], axis=1))
            try:
                glm_adj = sm.GLM(y, Xm, family=sm.families.Binomial()).fit()
                b_adj = float(glm_adj.params["is_met_int"])
                se_adj = float(glm_adj.bse["is_met_int"])
                p_adj = float(glm_adj.pvalues["is_met_int"])
                aor, alo, ahi = math.exp(b_adj), math.exp(b_adj - 1.959964 * se_adj), math.exp(b_adj + 1.959964 * se_adj)
            except Exception:
                aor, alo, ahi, p_adj = np.nan, np.nan, np.nan, np.nan

            # IPW biopsy-propensity weighted Logistic (robust HC0 SE!)
            try:
                X_ipw = sm.add_constant(s_m[["is_met_int"]])
                glm_ipw = sm.GLM(y, X_ipw, family=sm.families.Binomial(), freq_weights=s_m["ipw"]).fit(cov_type="HC0")
                b_w = float(glm_ipw.params["is_met_int"])
                se_w = float(glm_ipw.bse["is_met_int"])
                p_w = float(glm_ipw.pvalues["is_met_int"])
                wor, wlo, whi = math.exp(b_w), math.exp(b_w - 1.959964 * se_w), math.exp(b_w + 1.959964 * se_w)
            except Exception:
                wor, wlo, whi, p_w = np.nan, np.nan, np.nan, np.nan

            out["by_modifier"][m] = {
                "prim_k": k_pr, "prim_n": n_pr, "prim_pct": round(100.0 * k_pr / max(1, n_pr), 1),
                "met_k": k_mt, "met_n": n_mt, "met_pct": round(100.0 * k_mt / max(1, n_mt), 1),
                "abs_delta_pp": round(100.0 * k_mt / max(1, n_mt) - 100.0 * k_pr / max(1, n_pr), 1),
                "crude_or": crude["or"], "crude_ci_lo": crude["ci_lo"], "crude_ci_hi": crude["ci_hi"], "crude_p": crude["p"],
                "adj_or": round(aor, 3) if np.isfinite(aor) else None,
                "adj_ci_lo": round(alo, 3) if np.isfinite(alo) else None,
                "adj_ci_hi": round(ahi, 3) if np.isfinite(ahi) else None,
                "adj_p": p_adj if np.isfinite(p_adj) else None,
                "ipw_or": round(wor, 3) if np.isfinite(wor) else None,
                "ipw_ci_lo": round(wlo, 3) if np.isfinite(wlo) else None,
                "ipw_ci_hi": round(whi, 3) if np.isfinite(whi) else None,
                "ipw_p": p_w if np.isfinite(p_w) else None,
                **(e_value_hr(aor, alo if aor > 1 else ahi) if np.isfinite(aor) else {}),
            }
        return out

    met_msk50k_all = compute_met_enrichment(m50_pt, MODIFIERS, use_purity=True, restrict_driver=False)
    met_msk50k_drv = compute_met_enrichment(m50_pt, MODIFIERS, use_purity=True, restrict_driver=True)
    met_origimed_all = compute_met_enrichment(ori_pt, MOD_GENE_5, use_purity=True, restrict_driver=False)
    met_origimed_drv = compute_met_enrichment(ori_pt, MOD_GENE_5, use_purity=True, restrict_driver=True)

    # Multi-sample patient deduplication sensitivity on MSK-IMPACT-50K (pure lexicographical SAMPLE_ID order, zero driver/site/WGD priority)
    m50_lex_pt = m50_s.sort_values(["PATIENT_ID", "SAMPLE_ID"], ascending=[True, True]).drop_duplicates("PATIENT_ID", keep="first").reset_index(drop=True)
    m50_lex_mss = m50_lex_pt[m50_lex_pt["is_hypermut"] == 0]
    lex_xs, lex_ys = [], []
    for d in DRIVERS:
        sd_l = m50_lex_mss[m50_lex_mss[f"drv_{d}"] == 1]
        for m in MOD_GENE_5:
            if len(sd_l) > 0:
                lex_xs.append(cooccur["MSK_50K"][d]["modifiers"][m]["pct"])
                lex_ys.append(round(100.0 * float((sd_l[f"mod_{m}"] == 1).mean()), 1))
    lex_r = float(np.corrcoef(lex_xs, lex_ys)[0, 1]) if len(lex_xs) >= 5 else np.nan
    met_msk50k_drv_lex = compute_met_enrichment(m50_lex_pt, MODIFIERS, use_purity=True, restrict_driver=True)
    msk50k_lex_dedup_sens = {
        "n_patients": int(len(m50_lex_pt)),
        "n_driver_mss": int(m50_lex_mss["any_driver"].sum()),
        "heatmap_35cell_pearson_r_vs_primary": round(lex_r, 4) if np.isfinite(lex_r) else None,
        "max_abs_cell_diff_pp": round(float(max(abs(a - b) for a, b in zip(lex_xs, lex_ys))), 2) if lex_xs else None,
        "driver_met_enrichment_adj_or": {
            m: {
                "adj_or": met_msk50k_drv_lex["by_modifier"][m]["adj_or"],
                "adj_ci_lo": met_msk50k_drv_lex["by_modifier"][m]["adj_ci_lo"],
                "adj_ci_hi": met_msk50k_drv_lex["by_modifier"][m]["adj_ci_hi"],
                "adj_p": met_msk50k_drv_lex["by_modifier"][m]["adj_p"],
            }
            for m in MODIFIERS if m in met_msk50k_drv_lex["by_modifier"]
        },
    }
    print(f"[Dedup Sensitivity] MSK-50K pure-lexicographical SAMPLE_ID dedup: 35-cell r={msk50k_lex_dedup_sens['heatmap_35cell_pearson_r_vs_primary']}, max |Δ|={msk50k_lex_dedup_sens['max_abs_cell_diff_pp']} pp")

    # Also Driver-specific Metastatic Enrichment inside MSK-50K (for Figure 2 Volcano!)
    met_by_driver_mod = []
    m50_pm = m50_pt[(m50_pt["is_hypermut"] == 0) & (m50_pt["is_met"].isin([0, 1]))].copy()
    for d in DRIVERS:
        sd = m50_pm[m50_pm[f"drv_{d}"] == 1]
        for m in MODIFIERS:
            sm_d = sd[sd[f"mod_{m}"].notna()]
            k_mt = int(((sm_d["is_met"] == 1) & (sm_d[f"mod_{m}"] == 1)).sum())
            n_mt = int((sm_d["is_met"] == 1).sum())
            k_pr = int(((sm_d["is_met"] == 0) & (sm_d[f"mod_{m}"] == 1)).sum())
            n_pr = int((sm_d["is_met"] == 0).sum())
            if n_mt >= 10 and n_pr >= 10:
                ho = haldane_or_ci(k_mt, n_mt - k_mt, k_pr, n_pr - k_pr)
                met_by_driver_mod.append({
                    "driver": d, "modifier": m,
                    "prim_pct": round(100.0 * k_pr / n_pr, 1), "prim_n": n_pr,
                    "met_pct": round(100.0 * k_mt / n_mt, 1), "met_n": n_mt,
                    "delta_pp": round(100.0 * k_mt / n_mt - 100.0 * k_pr / n_pr, 1),
                    **ho,
                })

    # =========================================================================
    # 4B. PANEL-CALLABILITY AUDIT & CALLABLE-VERIFIED SAME-PATIENT 1:1 PRIMARY-VS-METASTASIS
    #     SITE COMPARISON IN MSK-50K (v3.2: ZERO file-order pseudo-time; ZERO union conditioning!)
    # =========================================================================
    # Audit raw MSK-50K sample-type & panel counts + empirical gene-panel callability directly from raw files
    CALLABLE_PANELS = ["IMPACT341", "IMPACT410", "IMPACT468", "IMPACT505"]
    PANEL_RANK = {"IMPACT505": 4, "IMPACT468": 3, "IMPACT410": 2, "IMPACT341": 1}

    raw_m50_cs = pd.read_csv(RAW_DIR / "msk_impact_50k_2026/clinical_sample.tsv", sep="\t", low_memory=False)
    raw_m50_mut = pd.read_csv(RAW_DIR / "msk_impact_50k_2026/mutations_20g.tsv", sep="\t", low_memory=False)
    raw_m50_cna = pd.read_csv(RAW_DIR / "msk_impact_50k_2026/cna_13g.tsv", sep="\t", low_memory=False)
    raw_m50_sv = pd.read_csv(RAW_DIR / "msk_impact_50k_2026/sv_12g.tsv", sep="\t", low_memory=False)
    pmap = raw_m50_cs.set_index("SAMPLE_ID")["GENE_PANEL"]
    raw_m50_mut["GENE_PANEL"] = raw_m50_mut["SAMPLE_ID"].map(pmap)
    raw_m50_cna["GENE_PANEL"] = raw_m50_cna["SAMPLE_ID"].map(pmap)
    raw_m50_sv["GENE_PANEL"] = raw_m50_sv["SAMPLE_ID"].map(pmap)

    date_cols_m50 = [c for c in raw_m50_cs.columns if any(k in c.upper() for k in ("DATE", "TIME", "DAY", "YEAR", "SEQ_"))]
    assert len(date_cols_m50) == 0, f"Unexpected date columns in MSK-50K: {date_cols_m50}"

    panel_callability = {
        "n_samples_total": int(len(raw_m50_cs)),
        "sample_type_counts": {str(k): int(v) for k, v in raw_m50_cs["SAMPLE_TYPE"].value_counts(dropna=False).items()},
        "gene_panel_counts": {str(k): int(v) for k, v in raw_m50_cs["GENE_PANEL"].value_counts(dropna=False).items()},
        "sampling_date_columns_present": date_cols_m50,
        "gene_modality_counts_by_panel": {},
    }
    for g in ["TP53", "STK11", "KEAP1", "CDKN2A", "MDM2", "KRAS", "BRAF", "ERBB2", "MET", "FGFR2", "FGFR3", "RET", "ALK", "POLE", "POLD1"]:
        mc = raw_m50_mut[raw_m50_mut["HUGO_SYMBOL"] == g]["GENE_PANEL"].value_counts().reindex(CALLABLE_PANELS, fill_value=0).to_dict()
        cc = raw_m50_cna[raw_m50_cna["HUGO_SYMBOL"] == g]["GENE_PANEL"].value_counts().reindex(CALLABLE_PANELS, fill_value=0).to_dict()
        sc = raw_m50_sv[(raw_m50_sv["SITE1_HUGO"] == g) | (raw_m50_sv["SITE2_HUGO"] == g)]["GENE_PANEL"].value_counts().reindex(CALLABLE_PANELS, fill_value=0).to_dict()
        panel_callability["gene_modality_counts_by_panel"][g] = {
            "mut": {k: int(v) for k, v in mc.items()},
            "cna": {k: int(v) for k, v in cc.items()},
            "sv": {k: int(v) for k, v in sc.items()},
        }
    # Programmatically assert all 5 gene modifiers are callable (SNV + CNA > 0) across all 4 MSK-IMPACT panels
    for g in MOD_GENE_5:
        for pn in CALLABLE_PANELS:
            assert panel_callability["gene_modality_counts_by_panel"][g]["mut"][pn] > 0, f"{g} mut absent on {pn}"
            assert panel_callability["gene_modality_counts_by_panel"][g]["cna"][pn] > 0, f"{g} cna absent on {pn}"
    # Confirm POLD1 (0 on IMPACT341) & MET SV (0 on IMPACT341) are documented
    assert panel_callability["gene_modality_counts_by_panel"]["POLD1"]["mut"]["IMPACT341"] == 0
    assert panel_callability["gene_modality_counts_by_panel"]["MET"]["sv"]["IMPACT341"] == 0

    # Deterministic, quality-ranked 1:1 same-patient EXACT-CANCER-TYPE pairing (ZERO file-order pseudo-time; ZERO cross-cancer-type pairing!)
    from statsmodels.stats.multitest import multipletests

    m50_mss_s = m50_s[
        (m50_s["is_hypermut"] == 0)
        & (m50_s["is_met"].isin([0, 1]))
        & (m50_s["GENE_PANEL"].isin(CALLABLE_PANELS))
    ].copy()
    m50_mss_s["panel_rank"] = m50_mss_s["GENE_PANEL"].map(PANEL_RANK).astype(int)
    m50_mss_s["facets_pass"] = (m50_mss_s["FACETS_QC"].astype(str) == "Pass").astype(int)
    m50_mss_s["msi_confirmed_stable"] = (m50_mss_s["MSI_TYPE"].astype(str) == "Stable").astype(int)
    m50_mss_s["cov_num"] = pd.to_numeric(m50_mss_s["SAMPLE_COVERAGE"], errors="coerce").fillna(-1.0)
    m50_mss_s["pur_num"] = pd.to_numeric(m50_mss_s["purity"], errors="coerce").fillna(-1.0)

    p_cand = m50_mss_s[m50_mss_s["is_met"] == 0].copy()
    m_cand = m50_mss_s[m50_mss_s["is_met"] == 1].copy()
    all_pm_mss_pts = set(p_cand["PATIENT_ID"]).intersection(set(m_cand["PATIENT_ID"]))

    # Deterministic tie-breaking rule (independent of file row order and without implying temporal order):
    #   Match strictly on exact raw CANCER_TYPE (eliminating discordant second-primary & NSCLC/SCLC/Other-Solid mismatches!)
    #   Tie-breaker within (PATIENT_ID, CANCER_TYPE):
    #     1) Highest panel version (IMPACT505 > 468 > 410 > 341)
    #     2) FACETS_QC == 'Pass'
    #     3) Highest SAMPLE_COVERAGE
    #     4) Highest tumor purity
    #     5) Lexicographical SAMPLE_ID ascending
    sort_cols = ["PATIENT_ID", "CANCER_TYPE", "panel_rank", "facets_pass", "cov_num", "pur_num", "SAMPLE_ID"]
    sort_asc = [True, True, False, False, False, False, True]
    p_best = p_cand.sort_values(sort_cols, ascending=sort_asc).drop_duplicates(["PATIENT_ID", "CANCER_TYPE"], keep="first")
    m_best = m_cand.sort_values(sort_cols, ascending=sort_asc).drop_duplicates(["PATIENT_ID", "CANCER_TYPE"], keep="first")
    cand_pairs = p_best.merge(m_best, on=["PATIENT_ID", "CANCER_TYPE"], suffixes=("_prim", "_met"))
    cand_pairs["lineage"] = cand_pairs["lineage_prim"]

    # Enforce strict 1:1 per patient
    cand_pairs["min_panel_rank"] = np.minimum(cand_pairs["panel_rank_prim"], cand_pairs["panel_rank_met"])
    cand_pairs["both_facets_pass"] = ((cand_pairs["facets_pass_prim"] == 1) & (cand_pairs["facets_pass_met"] == 1)).astype(int)
    cand_pairs["both_msi_confirmed_stable"] = ((cand_pairs["msi_confirmed_stable_prim"] == 1) & (cand_pairs["msi_confirmed_stable_met"] == 1)).astype(int)
    cand_pairs["min_cov"] = np.minimum(cand_pairs["cov_num_prim"], cand_pairs["cov_num_met"])
    paired_df = cand_pairs.sort_values(
        ["PATIENT_ID", "min_panel_rank", "both_facets_pass", "min_cov", "CANCER_TYPE"],
        ascending=[True, False, False, False, True],
    ).drop_duplicates("PATIENT_ID", keep="first").reset_index(drop=True)

    # Assert panel-callable & exact same CANCER_TYPE on BOTH ends for all 1:1 pairs
    assert paired_df["GENE_PANEL_prim"].isin(CALLABLE_PANELS).all()
    assert paired_df["GENE_PANEL_met"].isin(CALLABLE_PANELS).all()
    assert paired_df["PATIENT_ID"].is_unique

    # Sensitivity flags on paired_df
    p_cnt_pt = p_cand.groupby("PATIENT_ID").size()
    m_cnt_pt = m_cand.groupby("PATIENT_ID").size()
    strict_uniq_pids = set(p_cnt_pt[p_cnt_pt == 1].index).intersection(set(m_cnt_pt[m_cnt_pt == 1].index))
    paired_df["is_strict_unique_1to1"] = paired_df["PATIENT_ID"].isin(strict_uniq_pids).astype(int)
    paired_df["is_same_panel"] = (paired_df["GENE_PANEL_prim"] == paired_df["GENE_PANEL_met"]).astype(int)
    paired_df["is_modern_panel_both"] = (
        paired_df["GENE_PANEL_prim"].isin(["IMPACT468", "IMPACT505"])
        & paired_df["GENE_PANEL_met"].isin(["IMPACT468", "IMPACT505"])
    ).astype(int)
    paired_df["is_met_sv_callable_both"] = (
        paired_df["GENE_PANEL_prim"].isin(["IMPACT410", "IMPACT468", "IMPACT505"])
        & paired_df["GENE_PANEL_met"].isin(["IMPACT410", "IMPACT468", "IMPACT505"])
    ).astype(int)

    n_discordant_lineage_excluded = len(all_pm_mss_pts) - len(paired_df)

    def summarize_paired_v32(pdf: pd.DataFrame, label: str, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        out: dict[str, Any] = {
            "label": label,
            "n_pairs": int(len(pdf)),
            "by_modifier": {},
            "driver_concordance": {},
        }
        pvals_5: list[float] = []
        for m in MODIFIERS:
            sub = pdf[pdf[f"mod_{m}_prim"].notna() & pdf[f"mod_{m}_met"].notna()].copy()
            n_p = len(sub)
            xp = sub[f"mod_{m}_prim"].astype(int).values
            xm = sub[f"mod_{m}_met"].astype(int).values
            both_wt = int(((xp == 0) & (xm == 0)).sum())
            met_only = int(((xp == 0) & (xm == 1)).sum())
            prim_only = int(((xp == 1) & (xm == 0)).sum())
            shared = int(((xp == 1) & (xm == 1)).sum())
            n_disc = met_only + prim_only
            p_mcn = float(stats.binomtest(met_only, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
            rd_pp = float((met_only - prim_only) / max(1, n_p) * 100.0)
            if n_p >= 5:
                diff_arr = xm - xp
                b_idx = rng.integers(0, n_p, size=(n_boot, n_p))
                boot_rd = diff_arr[b_idx].mean(axis=1) * 100.0
                rd_lo, rd_hi = float(np.percentile(boot_rd, 2.5)), float(np.percentile(boot_rd, 97.5))
            else:
                rd_lo, rd_hi = np.nan, np.nan
            out["by_modifier"][m] = {
                "n_eval": int(n_p),
                "prim_pct": round(100.0 * (shared + prim_only) / max(1, n_p), 2),
                "met_pct": round(100.0 * (shared + met_only) / max(1, n_p), 2),
                "rd_pp": round(rd_pp, 2),
                "rd_pp_raw": float(rd_pp),
                "rd_ci_lo": round(rd_lo, 2) if np.isfinite(rd_lo) else None,
                "rd_ci_hi": round(rd_hi, 2) if np.isfinite(rd_hi) else None,
                "shared": shared,
                "met_only": met_only,
                "prim_only": prim_only,
                "both_wt": both_wt,
                "met_to_prim_discordant_ratio": round(met_only / max(0.5, prim_only), 2),
                "mcnemar_exact_p": p_mcn,
                "bh_q_5mod": None,
            }
            if m in MOD_GENE_5:
                pvals_5.append(p_mcn)
        # 5-modifier Benjamini-Hochberg FDR across prespecified gene modifiers
        q_vals = multipletests(pvals_5, method="fdr_bh")[1]
        for m, qv in zip(MOD_GENE_5, q_vals):
            out["by_modifier"][m]["bh_q_5mod"] = float(qv)

        # Unconditioned bidirectional driver concordance (NEVER union-conditioned!)
        # Report P(driver_met=1 | driver_prim=1) and symmetric P(driver_prim=1 | driver_met=1) separately!
        for d in DRIVERS:
            s_p = pdf[pdf[f"drv_{d}_prim"] == 1]
            s_m = pdf[pdf[f"drv_{d}_met"] == 1]
            ret_p = int((s_p[f"drv_{d}_met"] == 1).sum())
            ret_m = int((s_m[f"drv_{d}_prim"] == 1).sum())
            _, plo_p, phi_p = wilson_ci(ret_p, len(s_p)) if len(s_p) > 0 else (np.nan, np.nan, np.nan)
            _, plo_m, phi_m = wilson_ci(ret_m, len(s_m)) if len(s_m) > 0 else (np.nan, np.nan, np.nan)
            out["driver_concordance"][d] = {
                "prim_pos": int(len(s_p)),
                "met_given_prim_k": ret_p,
                "p_met_given_prim_pct": round(100.0 * ret_p / max(1, len(s_p)), 1) if len(s_p) > 0 else None,
                "p_met_given_prim_pct_raw": float(100.0 * ret_p / max(1, len(s_p))) if len(s_p) > 0 else None,
                "p_met_given_prim_ci_lo": round(100.0 * plo_p, 1) if np.isfinite(plo_p) else None,
                "p_met_given_prim_ci_hi": round(100.0 * phi_p, 1) if np.isfinite(phi_p) else None,
                "met_pos": int(len(s_m)),
                "prim_given_met_k": ret_m,
                "p_prim_given_met_pct": round(100.0 * ret_m / max(1, len(s_m)), 1) if len(s_m) > 0 else None,
                "p_prim_given_met_ci_lo": round(100.0 * plo_m, 1) if np.isfinite(plo_m) else None,
                "p_prim_given_met_ci_hi": round(100.0 * phi_m, 1) if np.isfinite(phi_m) else None,
            }
        # Subtype concordance for ERBB2 (mut vs amp) and MET (ex14 vs amp, plus MET restricted to IMPACT410/468/505)
        sub_conc = {}
        for col, lbl_s, mask in [
            ("erbb2_mut", "ERBB2_mut", pd.Series(True, index=pdf.index)),
            ("erbb2_amp", "ERBB2_amp", pd.Series(True, index=pdf.index)),
            ("met_ex14", "MET_ex14", pd.Series(True, index=pdf.index)),
            ("met_amp", "MET_amp", pd.Series(True, index=pdf.index)),
            ("drv_MET", "MET_panel410plus_callable", pdf["is_met_sv_callable_both"] == 1),
        ]:
            psub = pdf[mask]
            s_p = psub[psub[f"{col}_prim"] == 1]
            s_m = psub[psub[f"{col}_met"] == 1]
            rp = int((s_p[f"{col}_met"] == 1).sum())
            rm = int((s_m[f"{col}_prim"] == 1).sum())
            sub_conc[lbl_s] = {
                "prim_pos": int(len(s_p)), "met_given_prim_k": rp,
                "p_met_given_prim_pct": round(100.0 * rp / max(1, len(s_p)), 1) if len(s_p) > 0 else None,
                "met_pos": int(len(s_m)), "prim_given_met_k": rm,
                "p_prim_given_met_pct": round(100.0 * rm / max(1, len(s_m)), 1) if len(s_m) > 0 else None,
            }
        out["driver_subtype_concordance"] = sub_conc
        return out

    paired_all_res = summarize_paired_v32(paired_df, "Primary: Callable Exact-Cancer-Type 1:1 Pairs (All MSS)")
    paired_strict_uniq_res = summarize_paired_v32(paired_df[paired_df["is_strict_unique_1to1"] == 1], "Sensitivity 1: Strictly Unique 1-Primary/1-Metastasis Exact-Cancer-Type Pairs")
    paired_same_panel_res = summarize_paired_v32(paired_df[paired_df["is_same_panel"] == 1], "Sensitivity 2: Exact Same-Panel Exact-Cancer-Type Pairs")
    paired_modern_panel_res = summarize_paired_v32(paired_df[paired_df["is_modern_panel_both"] == 1], "Sensitivity 3: Modern-Panel (IMPACT468/505 Both Ends) Pairs")
    paired_facets_pass_res = summarize_paired_v32(paired_df[paired_df["both_facets_pass"] == 1], "Sensitivity 4: Both-Ends FACETS_QC==Pass Pairs")
    paired_msi_conf_res = summarize_paired_v32(paired_df[paired_df["both_msi_confirmed_stable"] == 1], "Sensitivity 5: Both-Ends Explicitly MSI-Stable Pairs")
    # Primary-positive-only & symmetric metastasis-positive-only driver subsets (NEVER union-conditioned!)
    paired_prim_drv_res = summarize_paired_v32(paired_df[paired_df["any_driver_prim"] == 1], "Subset A: Primary-Positive Actionable-Driver Pairs (any_driver_prim==1)")
    paired_met_drv_res = summarize_paired_v32(paired_df[paired_df["any_driver_met"] == 1], "Subset B: Metastasis-Positive Actionable-Driver Pairs (any_driver_met==1)")

    print(f"\n[Primary vs Metastasis Cross-Sectional MSK-50K Driver+ (N={met_msk50k_drv['n_total']:,})]")
    for m, v in met_msk50k_drv["by_modifier"].items():
        print(f"  {m:7s}: Prim={v['prim_pct']:5.1f}% -> Met={v['met_pct']:5.1f}% | Adj OR={v['adj_or']} (P={v['adj_p']:.3g}) | IPW OR={v['ipw_or']} (P={v['ipw_p']:.3g})")
    print(f"[Callable Same-Lineage 1:1 Paired MSK-50K (N={paired_all_res['n_pairs']:,} pairs; excluded {n_discordant_lineage_excluded} discordant-lineage pts; Strictly Unique 1P-1M={paired_strict_uniq_res['n_pairs']:,}; Same-Panel={paired_same_panel_res['n_pairs']:,})]")
    for m, v in paired_all_res["by_modifier"].items():
        qs = f"q_BH={v['bh_q_5mod']:.4g}" if v["bh_q_5mod"] is not None else "exploratory"
        print(f"  Paired {m:7s}: Prim={v['prim_pct']:5.2f}% vs Met={v['met_pct']:5.2f}% | RD={v['rd_pp']:+.2f}pp ({v['rd_ci_lo']:+.2f} to {v['rd_ci_hi']:+.2f}) | MetOnly/PrimOnly={v['met_only']}/{v['prim_only']} | McNemar P={v['mcnemar_exact_p']:.4g} ({qs})")
    print(f"[External China OrigiMed Primary vs Metastasis All MSS (N={met_origimed_all['n_total']:,})]")
    for m, v in met_origimed_all["by_modifier"].items():
        print(f"  OrigiMed {m:7s}: Prim={v['prim_pct']:5.1f}% -> Met={v['met_pct']:5.1f}% | Adj OR={v['adj_or']} (P={v['adj_p']:.3g})")

    # =========================================================================
    # 5. MSK-CHORD STRICT LEFT-TRUNCATED & TIME-VARYING SURVIVAL + MATCHED TARGETED-TX TTD (Figure 3 / Table 3)
    # =========================================================================
    mc_tx = pd.read_csv(RAW_DIR / "msk_chord_2024/timelines/data_timeline_treatment.txt", sep="\t", low_memory=False)
    mc_diag = pd.read_csv(RAW_DIR / "msk_chord_2024/timelines/data_timeline_diagnosis.txt", sep="\t", low_memory=False)
    mc_diag["START_DATE"] = pd.to_numeric(mc_diag["START_DATE"], errors="coerce")
    diag_min = mc_diag.groupby("PATIENT_ID")["START_DATE"].min().rename("diag_day")

    mc_tx["START_DATE"] = pd.to_numeric(mc_tx["START_DATE"], errors="coerce")
    mc_tx["STOP_DATE"] = pd.to_numeric(mc_tx["STOP_DATE"], errors="coerce")
    ag = mc_tx["AGENT"].astype(str).str.upper()

    # Exact driver-matched FDA targeted-therapy drug regex dictionary!
    DRIVER_DRUG_PATTERNS = {
        "KRAS_G12C": r"SOTORASIB|ADAGRASIB",
        "BRAF_V600E": r"DABRAFENIB|ENCORAFENIB|VEMURAFENIB|TRAMETINIB|BINIMETINIB|COBIMETINIB",
        "ERBB2": r"TRASTUZUMAB|PERTUZUMAB|LAPATINIB|NERATINIB|TUCATINIB|AFATINIB|MARGETUXIMAB",
        "MET": r"CAPMATINIB|TEPOTINIB|CRIZOTINIB|SAVOLITINIB|CABOZANTINIB",
        "FGFR2_3": r"ERDAFITINIB|PEMIGATINIB|INFIGRATINIB|FUTIBATINIB",
        "RET": r"SELPERCATINIB|PRALSETINIB|VANDETANIB|CABOZANTINIB",
        "ALK": r"ALECTINIB|BRIGATINIB|CERITINIB|LORLATINIB|CRIZOTINIB",
    }
    all_tgt_rx = "|".join(DRIVER_DRUG_PATTERNS.values())
    mc_tx["is_any_tgt"] = ag.str.contains(all_tgt_rx, na=False).astype(int)

    # Identify driver-matched targeted therapy per patient (strictly matching patient's driver!)
    surv = mch_pt.copy().merge(diag_min, on="PATIENT_ID", how="left")
    # Smoking indicator (NSCLC smoking deconfounding!)
    smk = surv.get("SMOKING_PREDICTIONS_3_CLASSES", pd.Series("", index=surv.index)).astype(str).str.lower()
    surv["is_smoker"] = np.where(smk.str.contains("former|current|ever|smoker") & ~smk.str.contains("never|non"), 1.0,
                                 np.where(smk.str.contains("never|non"), 0.0, np.nan))
    surv["entry_mo"] = np.where(surv["diag_day"].notna() & (surv["diag_day"] < 0), (-surv["diag_day"]) / 30.4375, 0.0)
    surv["entry_mo"] = np.clip(surv["entry_mo"], 0.0, 240.0)
    # Attach TRUE baseline AGE_AT_DX from MSK-50K strictly for the overlapping sensitivity subset (NEVER CURRENT_AGE_DEID!)
    m50_age_map = m50_pt.dropna(subset=["age"]).set_index("PATIENT_ID")["age"].to_dict()
    surv["age_at_dx_m50"] = surv["PATIENT_ID"].map(m50_age_map)
    surv["is_met_clean"] = surv["is_met"].fillna(0).astype(int)
    surv["tmb_clean"] = surv["tmb"].fillna(surv["tmb"].median())
    surv = surv[(surv["os_mo"].notna()) & (surv["os_mo"] > 0.05) & (surv["os_ev"].notna())].copy()
    surv["exit_diag_mo"] = surv["entry_mo"] + surv["os_mo"]

    surv_mss = surv[surv["is_hypermut"] == 0].copy()
    surv_drv = surv_mss[surv_mss["any_driver"] == 1].copy()
    assert int((surv_drv["SPECIMEN_START_DATE"] > 0).sum()) == 0, "Future specimen leaked into surv_drv!"

    # Build patient-level matched targeted-therapy intervals (merging overlapping rows!)
    pt_drv_map = {r.PATIENT_ID: [d for d in DRIVERS if getattr(r, f"drv_{d}") == 1] for r in surv_drv.itertuples(index=False)}
    matched_rows = []
    tx_by_pt = mc_tx[mc_tx["PATIENT_ID"].isin(pt_drv_map)].copy()
    for pid, grp_df in tx_by_pt.groupby("PATIENT_ID"):
        drvs = pt_drv_map[pid]
        pat = "|".join(DRIVER_DRUG_PATTERNS[d] for d in drvs)
        m_df = grp_df[grp_df["AGENT"].astype(str).str.upper().str.contains(pat, na=False)].copy()
        if m_df.empty:
            continue
        m_df["STOP_CLEAN"] = np.maximum(m_df["STOP_DATE"].fillna(m_df["START_DATE"] + 1.0), m_df["START_DATE"] + 1.0)
        ivs = sorted(zip(m_df["START_DATE"].values, m_df["STOP_CLEAN"].values))
        merged = []
        for s_d, e_d in ivs:
            if not merged or s_d > merged[-1][1]:
                merged.append([float(s_d), float(e_d)])
            else:
                merged[-1][1] = max(merged[-1][1], float(e_d))
        tot_days = sum(max(1.0, e - s) for s, e in merged)
        # First-course continuous matched-agent TTD under 30-, 60-, and 90-day permissible treatment gaps!
        def _first_course(ivs_list, gap_days: float) -> tuple[float, float]:
            fc_start = ivs_list[0][0]
            fc_stop = ivs_list[0][1]
            for s_i, e_i in ivs_list[1:]:
                if s_i <= fc_stop + gap_days:
                    fc_stop = max(fc_stop, e_i)
                else:
                    break
            return max(1.0, fc_stop - fc_start) / 30.4375, fc_stop

        fc30_mo, fc30_stop = _first_course(merged, 30.0)
        fc60_mo, fc60_stop = _first_course(merged, 60.0)
        fc90_mo, fc90_stop = _first_course(merged, 90.0)
        matched_rows.append({
            "PATIENT_ID": pid,
            "tgt_start_day": merged[0][0],
            "tgt_stop_day": merged[-1][1],
            "tgt_dur_mo": tot_days / 30.4375,
            "fc30_dur_mo": fc30_mo, "fc30_stop_day": fc30_stop,
            "fc60_dur_mo": fc60_mo, "fc60_stop_day": fc60_stop,
            "fc90_dur_mo": fc90_mo, "fc90_stop_day": fc90_stop,
            "n_courses_gt30d": int(1 + sum(1 for k in range(1, len(merged)) if merged[k][0] > merged[k - 1][1] + 30.0)),
            "n_tgt_agents": int(m_df["AGENT"].nunique()),
        })
    matched_tx_df = pd.DataFrame(matched_rows)
    surv_drv = surv_drv.merge(matched_tx_df, on="PATIENT_ID", how="left")
    surv_drv["has_matched_tgt"] = surv_drv["tgt_start_day"].notna().astype(int)
    # Programmatically assert panel callability on MSK-CHORD Driver+ survival cohort (excludes IMPACT-HEME-400)
    assert surv_drv["GENE_PANEL"].isin(CALLABLE_PANELS).all(), f"Uncallable panel in surv_drv: {surv_drv['GENE_PANEL'].value_counts().to_dict()}"
    # Explicit Prevalent-User (tgt_start_day < 0, initiated BEFORE sequencing) vs New-User (>= 0) vs Never-User classification
    surv_drv["tx_user_type"] = np.where(
        surv_drv["tgt_start_day"].isna(), "Never_User",
        np.where(surv_drv["tgt_start_day"] < 0.0, "Prevalent_User", "New_User"),
    )

    # 5A. Primary Left-Truncated (Diag-LT) & Sequencing-Anchored (Seq-T0) Unpenalized Cox on Driver+ MSK-CHORD!
    def fit_unpenalized_cox(df_in: pd.DataFrame, cov_cols: list[str], left_trunc: bool = False, extra_dummies: list[str] = None, strata_cols: list[str] = None, time_col: str = "os_mo") -> dict[str, Any]:
        d = df_in.copy()
        extra_dummies = extra_dummies or []
        strata_cols = strata_cols or []
        parts = [d[cov_cols]]
        for ec in extra_dummies:
            if ec in d.columns and d[ec].nunique() > 1:
                parts.append(pd.get_dummies(d[ec].astype(str), prefix=ec, drop_first=True, dtype=float))
        X = pd.concat(parts, axis=1)
        for sc in strata_cols:
            X[sc] = d[sc].astype(str).values
        if left_trunc:
            X["entry"] = d["entry_mo"].values
            X["exit"] = d["exit_diag_mo"].values
            X["event"] = d["os_ev"].astype(int).values
            X["pid"] = d["PATIENT_ID"].values
            X = X.dropna()
            ctv = CoxTimeVaryingFitter(penalizer=0.0)
            ctv.fit(X, id_col="pid", start_col="entry", stop_col="exit", event_col="event", strata=strata_cols or None)
            smry = ctv.summary
            cidx = None
        else:
            X["time"] = d[time_col].values
            X["event"] = d["os_ev"].astype(int).values
            X = X.dropna()
            cph = CoxPHFitter(penalizer=0.0)
            cph.fit(X, duration_col="time", event_col="event", strata=strata_cols or None)
            smry = cph.summary
            cidx = round(float(cph.concordance_index_), 4)
        terms = {}
        for c in cov_cols:
            if c in smry.index:
                hr = float(smry.loc[c, "exp(coef)"])
                lo = float(smry.loc[c, "exp(coef) lower 95%"])
                hi = float(smry.loc[c, "exp(coef) upper 95%"])
                pv = float(smry.loc[c, "p"])
                terms[c] = {
                    "hr": round(hr, 4), "hr_raw": float(hr), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p": pv,
                    "coef": round(float(smry.loc[c, "coef"]), 5), "se": round(float(smry.loc[c, "se(coef)"]), 5),
                    **e_value_hr(hr, lo if hr > 1 else hi),
                }
        return {"n": int(len(X)), "events": int(X["event"].sum()), "c_index": cidx, "terms": terms}

    # Prepare clean indicator columns on surv_drv
    surv_drv["mod_1"] = (surv_drv["mod_count_5"] == 1).astype(int)
    surv_drv["mod_2p"] = (surv_drv["mod_count_5"] >= 2).astype(int)
    surv_drv["mod6_1"] = (surv_drv["mod_count_6"] == 1).astype(int)
    surv_drv["mod6_2p"] = (surv_drv["mod_count_6"] >= 2).astype(int)

    # ALL Primary MSK-CHORD Models EXCLUDE CURRENT_AGE_DEID (zero reverse-causality leakage!)
    # Model 1: Multivariable 5-Gene Modifiers (all Driver+ MSS MSK-CHORD, Diag-LT & Seq-T0!)
    cox_5mod_lt = fit_unpenalized_cox(surv_drv, [f"mod_{m}" for m in MOD_GENE_5] + ["is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])
    cox_5mod_seq = fit_unpenalized_cox(surv_drv, [f"mod_{m}" for m in MOD_GENE_5] + ["is_male", "is_met_clean"], left_trunc=False, extra_dummies=["lineage", "primary_driver"])

    # Model 2: Multivariable 6-Modifier incl. FACETS_WGD (WGD-evaluable Driver+ MSK-CHORD!)
    surv_drv_wgd = surv_drv[surv_drv["mod_WGD"].notna()].copy()
    cox_6mod_lt = fit_unpenalized_cox(surv_drv_wgd, [f"mod_{m}" for m in MODIFIERS] + ["is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])
    cox_6mod_seq = fit_unpenalized_cox(surv_drv_wgd, [f"mod_{m}" for m in MODIFIERS] + ["is_male", "is_met_clean"], left_trunc=False, extra_dummies=["lineage", "primary_driver"])

    # Model 3: Composite Modifier Tier (1 Modifier vs 0 WT; >=2 Modifiers vs 0 WT — Diag-LT & Seq-T0!)
    cox_tier5_lt = fit_unpenalized_cox(surv_drv, ["mod_1", "mod_2p", "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])
    cox_tier5_seq = fit_unpenalized_cox(surv_drv, ["mod_1", "mod_2p", "is_male", "is_met_clean"], left_trunc=False, extra_dummies=["lineage", "primary_driver"])
    cox_tier6_lt = fit_unpenalized_cox(surv_drv_wgd, ["mod6_1", "mod6_2p", "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])

    # Model 4: Smoking-Adjusted NSCLC Sub-Model (MSK-CHORD NSCLC Driver+!)
    nsclc_drv = surv_drv[(surv_drv["lineage"] == "NSCLC") & (surv_drv["is_smoker"].notna())].copy()
    cox_nsclc_smk = fit_unpenalized_cox(nsclc_drv, ["mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "is_smoker", "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["primary_driver"])
    cox_nsclc_tier_smk = fit_unpenalized_cox(nsclc_drv, ["mod_1", "mod_2p", "is_smoker", "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["primary_driver"])

    # Model 5: Non-NSCLC Sub-Model (proving pan-cancer generalizability outside smoking-driven lung cancer!)
    non_nsclc_drv = surv_drv[surv_drv["lineage"] != "NSCLC"].copy()
    cox_non_nsclc = fit_unpenalized_cox(non_nsclc_drv, ["mod_1", "mod_2p", "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])
    cox_non_nsclc_5m = fit_unpenalized_cox(non_nsclc_drv, [f"mod_{m}" for m in MOD_GENE_5] + ["is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])

    # Model 6: Context-Specificity Proof — MDM2 Amplification in TP53-WT Driver+ Tumors!
    tp53_wt_drv = surv_drv[surv_drv["mod_TP53"] == 0].copy()
    cox_mdm2_tp53wt = fit_unpenalized_cox(tp53_wt_drv, ["mod_MDM2", "mod_CDKN2A", "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])

    # Model 7: Full 7-Driver x 6-Modifier Matrix (Left-Truncated Cox HR + 36-mo OW ΔRMST -> Figure 3A!)
    driver_x_mod_matrix = {}
    for d in DRIVERS:
        sd = surv_drv[surv_drv[f"drv_{d}"] == 1].copy()
        driver_x_mod_matrix[d] = {"n": int(len(sd)), "events": int(sd["os_ev"].sum()), "modifiers": {}}
        for m in MODIFIERS:
            sm_d = sd[sd[f"mod_{m}"].notna()].copy()
            n_pos = int((sm_d[f"mod_{m}"] == 1).sum())
            n_neg = int((sm_d[f"mod_{m}"] == 0).sum())
            if n_pos < 10 or n_neg < 10:
                driver_x_mod_matrix[d]["modifiers"][m] = {"n_pos": n_pos, "n_neg": n_neg, "hr": None, "ci_lo": None, "ci_hi": None, "p": None, "delta_rmst_36m": None}
                continue
            try:
                res_dm = fit_unpenalized_cox(sm_d, [f"mod_{m}", "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage"] if sm_d["lineage"].nunique() > 1 else [])
                t = res_dm["terms"][f"mod_{m}"]
            except Exception:
                t = {"hr": None, "ci_lo": None, "ci_hi": None, "p": None}
            sm_d_rmst = sm_d.rename(columns={"os_mo": "time_mo", "os_ev": "event"})
            rmst_dm = iptw_delta_rmst(sm_d_rmst, f"mod_{m}", ["is_male", "is_met_clean", "lineage"], tau=36.0, n_boot=120)
            driver_x_mod_matrix[d]["modifiers"][m] = {
                "n_pos": n_pos, "n_neg": n_neg,
                "hr": t.get("hr"), "ci_lo": t.get("ci_lo"), "ci_hi": t.get("ci_hi"), "p": t.get("p"),
                "bh_q_matrix": None,
                "delta_rmst_36m": rmst_dm["delta_rmst"], "rmst_ci_lo": rmst_dm["ci_lo"], "rmst_ci_hi": rmst_dm["ci_hi"], "rmst_p": rmst_dm["p_value"],
                "rmst_time_origin": "post_sequencing_landmark_t0",
            }
    # Add BH-FDR q-values across all evaluated driver x modifier cells (29 tests)
    _dm_keys, _dm_ps = [], []
    for d in DRIVERS:
        for m in MODIFIERS:
            pv = driver_x_mod_matrix[d]["modifiers"][m].get("p")
            if pv is not None and np.isfinite(pv):
                _dm_keys.append((d, m))
                _dm_ps.append(float(pv))
    if _dm_ps:
        _dm_qs = multipletests(_dm_ps, method="fdr_bh")[1]
        for (dk, mk), qv in zip(_dm_keys, _dm_qs):
            driver_x_mod_matrix[dk]["modifiers"][mk]["bh_q_matrix"] = float(qv)

    # 5B. Right-Censored Interval-Merged Matched Targeted-Therapy TTD (All + Metastatic-Only Sensitivity + ERBB2 Met vs Adj!)
    tgt_coh = surv_drv[surv_drv["has_matched_tgt"] == 1].copy()
    tgt_coh["last_fu_day"] = tgt_coh["os_mo"] * 30.4375
    tgt_coh["ttd_event"] = np.where((tgt_coh["os_ev"] == 0) & ((tgt_coh["last_fu_day"] - tgt_coh["tgt_stop_day"]) <= 30.4375), 0, 1).astype(int)
    tgt_coh["post_tgt_os"] = (tgt_coh["os_mo"] - np.maximum(0.0, tgt_coh["tgt_start_day"] / 30.4375)).clip(lower=0.05)

    tgt_ttd_summary = {"n_total": int(len(tgt_coh)), "n_censored": int((tgt_coh["ttd_event"] == 0).sum()), "by_tier": {}, "by_driver": {}}
    for tier in ["0_WT", "1_Mod", "2plus_Mod"]:
        gs = tgt_coh[tgt_coh["mod_tier_5"] == tier]
        kmf = KaplanMeierFitter().fit(gs["tgt_dur_mo"], event_observed=gs["ttd_event"])
        sf = kmf.survival_function_
        km12 = float(sf.loc[sf.index <= 12.0].iloc[-1, 0]) if (sf.index <= 12.0).any() else 1.0
        km24 = float(sf.loc[sf.index <= 24.0].iloc[-1, 0]) if (sf.index <= 24.0).any() else 1.0
        tgt_ttd_summary["by_tier"][tier] = {
            "n": int(len(gs)), "events": int(gs["ttd_event"].sum()), "censored": int((gs["ttd_event"] == 0).sum()),
            "km_median_mo": round(float(kmf.median_survival_time_), 2) if np.isfinite(kmf.median_survival_time_) else None,
            "km_12m_pct": round(100.0 * km12, 1), "km_24m_pct": round(100.0 * km24, 1),
            "iqr_lo": round(float(gs["tgt_dur_mo"].quantile(0.25)), 2), "iqr_hi": round(float(gs["tgt_dur_mo"].quantile(0.75)), 2),
        }
    g0 = tgt_coh[tgt_coh["mod_tier_5"] == "0_WT"]
    g2 = tgt_coh[tgt_coh["mod_tier_5"] == "2plus_Mod"]
    g_any = tgt_coh[tgt_coh["mod_count_5"] >= 1]
    lr_2_vs_0 = logrank_test(g2["tgt_dur_mo"], g0["tgt_dur_mo"], event_observed_A=g2["ttd_event"], event_observed_B=g0["ttd_event"])
    lr_any_vs_0 = logrank_test(g_any["tgt_dur_mo"], g0["tgt_dur_mo"], event_observed_A=g_any["ttd_event"], event_observed_B=g0["ttd_event"])

    # Unpenalized Cox TTD on tgt_coh (NO CURRENT_AGE_DEID!)
    X_ttd = pd.concat([
        tgt_coh[["tgt_dur_mo", "ttd_event", "mod_1", "mod_2p", "is_male", "is_met_clean"]],
        pd.get_dummies(tgt_coh["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tgt_coh["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1).dropna()
    cph_ttd = CoxPHFitter(penalizer=0.0).fit(X_ttd, duration_col="tgt_dur_mo", event_col="ttd_event")
    tgt_ttd_summary["tests"] = {
        "logrank_2plus_vs_0_p": float(lr_2_vs_0.p_value),
        "logrank_any_vs_0_p": float(lr_any_vs_0.p_value),
        "cox_ttd_1mod_vs_0": {
            "hr": round(float(cph_ttd.summary.loc["mod_1", "exp(coef)"]), 4),
            "ci_lo": round(float(cph_ttd.summary.loc["mod_1", "exp(coef) lower 95%"]), 4),
            "ci_hi": round(float(cph_ttd.summary.loc["mod_1", "exp(coef) upper 95%"]), 4),
            "p": float(cph_ttd.summary.loc["mod_1", "p"]),
        },
        "cox_ttd_2plus_vs_0": {
            "hr": round(float(cph_ttd.summary.loc["mod_2p", "exp(coef)"]), 4),
            "ci_lo": round(float(cph_ttd.summary.loc["mod_2p", "exp(coef) lower 95%"]), 4),
            "ci_hi": round(float(cph_ttd.summary.loc["mod_2p", "exp(coef) upper 95%"]), 4),
            "p": float(cph_ttd.summary.loc["mod_2p", "p"]),
        },
    }
    # Metastatic-only matched targeted TTD sensitivity (removes fixed 12-mo adjuvant trastuzumab dilution!)
    tgt_met = tgt_coh[tgt_coh["is_met_clean"] == 1].copy()
    met_ttd = {"n_total": int(len(tgt_met)), "n_censored": int((tgt_met["ttd_event"] == 0).sum()), "by_tier": {}}
    for tier in ["0_WT", "1_Mod", "2plus_Mod"]:
        gs = tgt_met[tgt_met["mod_tier_5"] == tier]
        kmf = KaplanMeierFitter().fit(gs["tgt_dur_mo"], event_observed=gs["ttd_event"])
        met_ttd["by_tier"][tier] = {
            "n": int(len(gs)), "events": int(gs["ttd_event"].sum()), "censored": int((gs["ttd_event"] == 0).sum()),
            "km_median_mo": round(float(kmf.median_survival_time_), 2) if np.isfinite(kmf.median_survival_time_) else None,
        }
    gm0, gm2 = tgt_met[tgt_met["mod_tier_5"] == "0_WT"], tgt_met[tgt_met["mod_tier_5"] == "2plus_Mod"]
    lr_met_20 = logrank_test(gm2["tgt_dur_mo"], gm0["tgt_dur_mo"], event_observed_A=gm2["ttd_event"], event_observed_B=gm0["ttd_event"])
    X_ttd_met = pd.concat([
        tgt_met[["tgt_dur_mo", "ttd_event", "mod_1", "mod_2p", "is_male"]],
        pd.get_dummies(tgt_met["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tgt_met["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1).dropna()
    cph_ttd_met = CoxPHFitter(penalizer=0.0).fit(X_ttd_met, duration_col="tgt_dur_mo", event_col="ttd_event")
    met_ttd["logrank_2plus_vs_0_p"] = float(lr_met_20.p_value)
    met_ttd["cox_ttd_1mod_vs_0"] = {
        "hr": round(float(cph_ttd_met.summary.loc["mod_1", "exp(coef)"]), 4),
        "ci_lo": round(float(cph_ttd_met.summary.loc["mod_1", "exp(coef) lower 95%"]), 4),
        "ci_hi": round(float(cph_ttd_met.summary.loc["mod_1", "exp(coef) upper 95%"]), 4),
        "p": float(cph_ttd_met.summary.loc["mod_1", "p"]),
    }
    met_ttd["cox_ttd_2plus_vs_0"] = {
        "hr": round(float(cph_ttd_met.summary.loc["mod_2p", "exp(coef)"]), 4),
        "ci_lo": round(float(cph_ttd_met.summary.loc["mod_2p", "exp(coef) lower 95%"]), 4),
        "ci_hi": round(float(cph_ttd_met.summary.loc["mod_2p", "exp(coef) upper 95%"]), 4),
        "p": float(cph_ttd_met.summary.loc["mod_2p", "p"]),
    }
    # ERBB2 Primary-Adjuvant vs Metastatic split
    erbb2_split = {}
    for st_k, flag in [("primary_adjuvant", 0), ("metastatic", 1)]:
        ge = tgt_coh[(tgt_coh["drv_ERBB2"] == 1) & (tgt_coh["is_met_clean"] == flag)]
        tiers_e = {}
        for tier in ["0_WT", "1_Mod", "2plus_Mod"]:
            g_t = ge[ge["mod_tier_5"] == tier]
            if len(g_t) >= 5:
                kt = KaplanMeierFitter().fit(g_t["tgt_dur_mo"], g_t["ttd_event"])
                tiers_e[tier] = {"n": int(len(g_t)), "km_median_mo": round(float(kt.median_survival_time_), 2) if np.isfinite(kt.median_survival_time_) else None}
        ge0, ge_m = ge[ge["mod_count_5"] == 0], ge[ge["mod_count_5"] >= 1]
        lr_e = logrank_test(ge_m["tgt_dur_mo"], ge0["tgt_dur_mo"], ge_m["ttd_event"], ge0["ttd_event"]).p_value if (len(ge0) >= 5 and len(ge_m) >= 5) else None
        erbb2_split[st_k] = {"n": int(len(ge)), "by_tier": tiers_e, "logrank_any_vs_0_p": float(lr_e) if lr_e is not None else None}
    tgt_ttd_summary["metastatic_only"] = met_ttd
    tgt_ttd_summary["erbb2_setting_split"] = erbb2_split

    # Per-driver TTD summary for key targeted cohorts
    for d in DRIVERS:
        gd = tgt_coh[tgt_coh[f"drv_{d}"] == 1]
        if len(gd) >= 20:
            gd0 = gd[gd["mod_count_5"] == 0]
            gd_m = gd[gd["mod_count_5"] >= 1]
            k0 = KaplanMeierFitter().fit(gd0["tgt_dur_mo"], gd0["ttd_event"]) if len(gd0) >= 5 else None
            km = KaplanMeierFitter().fit(gd_m["tgt_dur_mo"], gd_m["ttd_event"]) if len(gd_m) >= 5 else None
            lr_d = logrank_test(gd_m["tgt_dur_mo"], gd0["tgt_dur_mo"], gd_m["ttd_event"], gd0["ttd_event"]).p_value if (len(gd0) >= 5 and len(gd_m) >= 5) else None
            tgt_ttd_summary["by_driver"][d] = {
                "n": int(len(gd)), "n_wt": int(len(gd0)), "n_mod": int(len(gd_m)),
                "km_med_wt": round(float(k0.median_survival_time_), 2) if (k0 is not None and np.isfinite(k0.median_survival_time_)) else None,
                "km_med_mod": round(float(km.median_survival_time_), 2) if (km is not None and np.isfinite(km.median_survival_time_)) else None,
                "logrank_p": float(lr_d) if lr_d is not None else None,
            }

    # 5B-2. Prevalent-User (start < 0) vs Strict Post-Sequencing New-User (start >= 0, zero LT)
    #       Reporting BOTH Cumulative Matched-Agent Exposure Duration AND First-Course Continuous TTD (30/60/90d gaps)!
    for gd in (30, 60, 90):
        tgt_coh[f"fc{gd}_event"] = np.where((tgt_coh["os_ev"] == 0) & ((tgt_coh["last_fu_day"] - tgt_coh[f"fc{gd}_stop_day"]) <= 30.4375), 0, 1).astype(int)

    def summarize_ttd_strata(sub_df: pd.DataFrame, lbl: str, dur_col: str = "tgt_dur_mo", ev_col: str = "ttd_event") -> dict[str, Any]:
        out_t: dict[str, Any] = {
            "label": lbl, "n_total": int(len(sub_df)),
            "events": int(sub_df[ev_col].sum()),
            "n_censored": int((sub_df[ev_col] == 0).sum()),
            "by_tier": {},
        }
        for tier in ["0_WT", "1_Mod", "2plus_Mod"]:
            gs = sub_df[sub_df["mod_tier_5"] == tier]
            kmf = KaplanMeierFitter().fit(gs[dur_col], event_observed=gs[ev_col])
            sf = kmf.survival_function_
            km12 = float(sf.loc[sf.index <= 12.0].iloc[-1, 0]) if (sf.index <= 12.0).any() else 1.0
            out_t["by_tier"][tier] = {
                "n": int(len(gs)), "events": int(gs[ev_col].sum()),
                "censored": int((gs[ev_col] == 0).sum()),
                "km_median_mo": round(float(kmf.median_survival_time_), 2) if np.isfinite(kmf.median_survival_time_) else None,
                "km_median_mo_raw": float(kmf.median_survival_time_) if np.isfinite(kmf.median_survival_time_) else None,
                "km_12m_pct": round(100.0 * km12, 1),
            }
        g0_s, g2_s = sub_df[sub_df["mod_tier_5"] == "0_WT"], sub_df[sub_df["mod_tier_5"] == "2plus_Mod"]
        out_t["logrank_2plus_vs_0_p"] = float(logrank_test(g2_s[dur_col], g0_s[dur_col], g2_s[ev_col], g0_s[ev_col]).p_value)
        covs_t = ["mod_1", "mod_2p", "is_male"] + (["is_met_clean"] if sub_df["is_met_clean"].nunique() > 1 else [])
        Xt = sub_df[[dur_col, ev_col, "lineage", "primary_driver"] + covs_t].dropna().copy()
        cph_s = CoxPHFitter(penalizer=0.0).fit(Xt, duration_col=dur_col, event_col=ev_col, strata=["lineage", "primary_driver"])
        for tk, key_n in [("mod_1", "cox_ttd_1mod_vs_0"), ("mod_2p", "cox_ttd_2plus_vs_0")]:
            out_t[key_n] = {
                "hr": round(float(cph_s.summary.loc[tk, "exp(coef)"]), 4),
                "hr_raw": float(cph_s.summary.loc[tk, "exp(coef)"]),
                "ci_lo": round(float(cph_s.summary.loc[tk, "exp(coef) lower 95%"]), 4),
                "ci_hi": round(float(cph_s.summary.loc[tk, "exp(coef) upper 95%"]), 4),
                "p": float(cph_s.summary.loc[tk, "p"]),
            }
        return out_t

    nu_met_sub = tgt_coh[(tgt_coh["tx_user_type"] == "New_User") & (tgt_coh["is_met_clean"] == 1)]
    tgt_ttd_summary["prevalent_vs_new_user_strata"] = {
        "all_pooled_strata": summarize_ttd_strata(tgt_coh, f"All Matched Targeted-Tx Cumulative Duration Pooled (n={len(tgt_coh):,})"),
        "new_user_all": summarize_ttd_strata(tgt_coh[tgt_coh["tx_user_type"] == "New_User"], "Strict New Users Cumulative Duration (start >= 0)"),
        "new_user_metastatic": summarize_ttd_strata(nu_met_sub, "Metastatic Strict New Users Cumulative Duration (start >= 0)"),
        "new_user_metastatic_fc30": summarize_ttd_strata(nu_met_sub, "Metastatic Strict New Users First-Course TTD (30d gap)", "fc30_dur_mo", "fc30_event"),
        "new_user_metastatic_fc60": summarize_ttd_strata(nu_met_sub, "Metastatic Strict New Users First-Course TTD (60d gap)", "fc60_dur_mo", "fc60_event"),
        "new_user_metastatic_fc90": summarize_ttd_strata(nu_met_sub, "Metastatic Strict New Users First-Course TTD (90d gap)", "fc90_dur_mo", "fc90_event"),
        "prevalent_user_all": summarize_ttd_strata(tgt_coh[tgt_coh["tx_user_type"] == "Prevalent_User"], "Prevalent Users Cumulative Duration (start < 0; survivorship-selected)"),
        "prevalent_user_metastatic": summarize_ttd_strata(tgt_coh[(tgt_coh["tx_user_type"] == "Prevalent_User") & (tgt_coh["is_met_clean"] == 1)], "Metastatic Prevalent Users Cumulative Duration (start < 0)"),
    }

    # 5C. Time-Varying Matched Targeted Therapy x Modifier Burden Interaction Cox
    #     v3.2: Explicitly separate Prevalent Users (start < 0) vs Post-Sequencing New Users (start >= 0)!
    tv_rows = []
    for r in surv_drv.itertuples(index=False):
        os_m = float(r.os_mo)
        ev = int(r.os_ev)
        ent = float(r.entry_mo)
        td = r.tgt_start_day
        base = {
            "PATIENT_ID": r.PATIENT_ID, "lineage": r.lineage, "primary_driver": r.primary_driver,
            "tx_user_type": r.tx_user_type,
            "mod_TP53": int(r.mod_TP53), "mod_STK11": int(r.mod_STK11), "mod_KEAP1": int(r.mod_KEAP1),
            "mod_CDKN2A": int(r.mod_CDKN2A), "mod_MDM2": int(r.mod_MDM2),
            "mod_1": int(r.mod_1), "mod_2p": int(r.mod_2p), "any_mod_5": int(r.any_mod_5),
            "is_male": int(r.is_male), "is_met_clean": int(r.is_met_clean),
        }
        if pd.isna(td):
            tv_rows.append({**base, "tstart_s": 0.0, "tstop_s": os_m, "tstart_d": ent, "tstop_d": ent + os_m, "event": ev, "tx_tv": 0, "tx_prev": 0, "tx_new": 0})
        else:
            tx_m = float(td) / 30.4375
            if tx_m < 0.0:
                tv_rows.append({**base, "tstart_s": 0.0, "tstop_s": os_m, "tstart_d": ent, "tstop_d": ent + os_m, "event": ev, "tx_tv": 1, "tx_prev": 1, "tx_new": 0})
            elif tx_m == 0.0:
                tv_rows.append({**base, "tstart_s": 0.0, "tstop_s": os_m, "tstart_d": ent, "tstop_d": ent + os_m, "event": ev, "tx_tv": 1, "tx_prev": 0, "tx_new": 1})
            elif tx_m >= os_m - 0.01:
                tv_rows.append({**base, "tstart_s": 0.0, "tstop_s": os_m, "tstart_d": ent, "tstop_d": ent + os_m, "event": ev, "tx_tv": 0, "tx_prev": 0, "tx_new": 0})
            else:
                tv_rows.append({**base, "tstart_s": 0.0, "tstop_s": tx_m, "tstart_d": ent, "tstop_d": ent + tx_m, "event": 0, "tx_tv": 0, "tx_prev": 0, "tx_new": 0})
                tv_rows.append({**base, "tstart_s": tx_m, "tstop_s": os_m, "tstart_d": ent + tx_m, "tstop_d": ent + os_m, "event": ev, "tx_tv": 1, "tx_prev": 0, "tx_new": 1})
    tv_df = pd.DataFrame(tv_rows)
    tv_df["tx_x_mod1"] = tv_df["tx_tv"] * tv_df["mod_1"]
    tv_df["tx_x_mod2p"] = tv_df["tx_tv"] * tv_df["mod_2p"]
    tv_df["prev_x_mod1"] = tv_df["tx_prev"] * tv_df["mod_1"]
    tv_df["prev_x_mod2p"] = tv_df["tx_prev"] * tv_df["mod_2p"]
    tv_df["new_x_mod1"] = tv_df["tx_new"] * tv_df["mod_1"]
    tv_df["new_x_mod2p"] = tv_df["tx_new"] * tv_df["mod_2p"]

    def pack_ctv_terms(ctv_obj, terms: list[str]) -> dict[str, Any]:
        sm_c = ctv_obj.summary
        out = {}
        for t in terms:
            if t in sm_c.index:
                hr = float(sm_c.loc[t, "exp(coef)"])
                lo = float(sm_c.loc[t, "exp(coef) lower 95%"])
                hi = float(sm_c.loc[t, "exp(coef) upper 95%"])
                out[t] = {
                    "hr": round(hr, 4), "hr_raw": float(hr), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                    "p": float(sm_c.loc[t, "p"]),
                    **e_value_hr(hr, lo if hr > 1 else hi),
                }
        return out

    # Legacy pooled tx_tv model retained for comparison
    X_tv_base = pd.concat([
        tv_df[["PATIENT_ID", "tstart_s", "tstop_s", "tstart_d", "tstop_d", "event", "mod_1", "mod_2p", "tx_tv", "tx_x_mod1", "tx_x_mod2p", "is_male", "is_met_clean"]],
        pd.get_dummies(tv_df["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tv_df["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1)
    ctv_seq = CoxTimeVaryingFitter(penalizer=0.0).fit(X_tv_base.drop(columns=["tstart_d", "tstop_d"]), id_col="PATIENT_ID", start_col="tstart_s", stop_col="tstop_s", event_col="event")
    ctv_lt = CoxTimeVaryingFitter(penalizer=0.0).fit(X_tv_base.drop(columns=["tstart_s", "tstop_s"]), id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event")

    # v3.2 Primary TV-1: Full Cohort (N=3,489), 5-Modifier + Separate Prevalent vs Time-Varying New-User Tx (Diag-LT)
    tv1_covs = [f"mod_{m}" for m in MOD_GENE_5] + ["tx_prev", "tx_new", "is_male", "is_met_clean"]
    X_tv1 = pd.concat([
        tv_df[["PATIENT_ID", "tstart_d", "tstop_d", "event"] + tv1_covs],
        pd.get_dummies(tv_df["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tv_df["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1)
    ctv_5mod_pn = CoxTimeVaryingFitter(penalizer=0.0).fit(X_tv1, id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event")

    # v3.2 TV-1b: Full Cohort (N=3,489), Tier + Separate Prevalent vs New-User Tx & Interactions (Diag-LT)
    tv1b_covs = ["mod_1", "mod_2p", "tx_prev", "tx_new", "prev_x_mod1", "prev_x_mod2p", "new_x_mod1", "new_x_mod2p", "is_male", "is_met_clean"]
    X_tv1b = pd.concat([
        tv_df[["PATIENT_ID", "tstart_d", "tstop_d", "event"] + tv1b_covs],
        pd.get_dummies(tv_df["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tv_df["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1)
    ctv_tier_pn = CoxTimeVaryingFitter(penalizer=0.0).fit(X_tv1b, id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event")

    # v3.2 TV-2: Strict Incident New-User Cohort (excluding 562 Prevalent Users; N=2,927) — 5-Mod & Tier x tx_new
    tv_new_df = tv_df[tv_df["tx_user_type"] != "Prevalent_User"].copy()
    tv2_5m_covs = [f"mod_{m}" for m in MOD_GENE_5] + ["tx_new", "is_male", "is_met_clean"]
    X_tv2_5m = pd.concat([
        tv_new_df[["PATIENT_ID", "tstart_d", "tstop_d", "event"] + tv2_5m_covs],
        pd.get_dummies(tv_new_df["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tv_new_df["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1)
    ctv_nu_5m = CoxTimeVaryingFitter(penalizer=0.0).fit(X_tv2_5m, id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event")

    tv2_ti_covs = ["mod_1", "mod_2p", "tx_new", "new_x_mod1", "new_x_mod2p", "is_male", "is_met_clean"]
    X_tv2_ti = pd.concat([
        tv_new_df[["PATIENT_ID", "tstart_d", "tstop_d", "event"] + tv2_ti_covs],
        pd.get_dummies(tv_new_df["lineage"], prefix="lin", drop_first=True, dtype=float),
        pd.get_dummies(tv_new_df["primary_driver"], prefix="drv", drop_first=True, dtype=float),
    ], axis=1)
    ctv_nu_ti = CoxTimeVaryingFitter(penalizer=0.0).fit(X_tv2_ti, id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event")

    # v3.2 TV-3: Metastatic-Only Strict New-User Cohort (N=1,059, strata(lineage, primary_driver))
    tv_met_nu = tv_new_df[tv_new_df["is_met_clean"] == 1].copy()
    ctv_met_nu = CoxTimeVaryingFitter(penalizer=0.0).fit(
        tv_met_nu[["PATIENT_ID", "tstart_d", "tstop_d", "event", "mod_1", "mod_2p", "tx_new", "new_x_mod1", "new_x_mod2p", "is_male", "lineage", "primary_driver"]],
        id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event", strata=["lineage", "primary_driver"],
    )

    # v3.2 Subgroup Diag-LT OS stratified by User Type:
    # CRITICAL FIX: For New_User, anchor risk-set entry strictly at TREATMENT INITIATION (entry_mo + tgt_start_day/30.4375)
    # to eliminate 91-day immortal-time selection between sequencing and drug start!
    subgroup_os_user = {}
    for ut in ["New_User", "Prevalent_User", "Never_User"]:
        sub_u = surv_drv[surv_drv["tx_user_type"] == ut].copy()
        if ut == "New_User":
            sub_u["entry_mo"] = sub_u["entry_mo"] + sub_u["tgt_start_day"].clip(lower=0.0) / 30.4375
            sub_u = sub_u[sub_u["exit_diag_mo"] > sub_u["entry_mo"] + 0.01].copy()
        r_ti = fit_unpenalized_cox(sub_u, ["mod_1", "mod_2p", "is_male", "is_met_clean"], left_trunc=True, strata_cols=["lineage", "primary_driver"])
        r_5m = fit_unpenalized_cox(sub_u, [f"mod_{m}" for m in MOD_GENE_5] + ["is_male", "is_met_clean"], left_trunc=True, strata_cols=["lineage", "primary_driver"])
        subgroup_os_user[ut] = {"tier": r_ti, "five_mod": r_5m}

    # Piecewise time-dependent left-truncated Cox (<=24 mo vs >24 mo from diagnosis) to transparently address Schoenfeld PH non-proportionality!
    pw_rows = []
    for r in surv_drv.itertuples(index=False):
        ent, ext_t, ev = float(r.entry_mo), float(r.exit_diag_mo), int(r.os_ev)
        base_pw = {
            "PATIENT_ID": r.PATIENT_ID, "lineage": r.lineage, "primary_driver": r.primary_driver,
            "mod_1": int(r.mod_1), "mod_2p": int(r.mod_2p), "is_male": int(r.is_male), "is_met_clean": int(r.is_met_clean),
        }
        if ext_t <= 24.0:
            pw_rows.append({**base_pw, "tstart": ent, "tstop": ext_t, "event": ev, "period": "0_24m"})
        elif ent >= 24.0:
            pw_rows.append({**base_pw, "tstart": ent, "tstop": ext_t, "event": ev, "period": "gt24m"})
        else:
            pw_rows.append({**base_pw, "tstart": ent, "tstop": 24.0, "event": 0, "period": "0_24m"})
            pw_rows.append({**base_pw, "tstart": 24.0, "tstop": ext_t, "event": ev, "period": "gt24m"})
    pw_df = pd.DataFrame(pw_rows)
    piecewise_ph_res = {}
    for per in ("0_24m", "gt24m"):
        spw = pw_df[pw_df["period"] == per].copy()
        Xpw = pd.concat([
            spw[["PATIENT_ID", "tstart", "tstop", "event", "mod_1", "mod_2p", "is_male", "is_met_clean"]],
            pd.get_dummies(spw["lineage"], prefix="lin", drop_first=True, dtype=float),
            pd.get_dummies(spw["primary_driver"], prefix="drv", drop_first=True, dtype=float),
        ], axis=1)
        ctv_pw = CoxTimeVaryingFitter(penalizer=0.0).fit(Xpw, id_col="PATIENT_ID", start_col="tstart", stop_col="tstop", event_col="event")
        piecewise_ph_res[per] = {
            "n_intervals": int(len(spw)), "events": int(spw["event"].sum()),
            "terms": pack_ctv_terms(ctv_pw, ["mod_1", "mod_2p"]),
        }

    # v3.2 Complementary Driver-Specific New-User Interaction Checks (KRAS G12C & BRAF V600E — ZERO single-arm pooling!)
    driver_nu_interactions = {}
    kras_braf_tv_parts = []
    for drv_k in ["KRAS_G12C", "BRAF_V600E"]:
        sd_d = surv_drv[surv_drv[f"drv_{drv_k}"] == 1].copy()
        pat_d = DRIVER_DRUG_PATTERNS[drv_k]
        sub_tx_d = mc_tx[mc_tx["PATIENT_ID"].isin(sd_d["PATIENT_ID"]) & mc_tx["AGENT"].astype(str).str.upper().str.contains(pat_d, na=False)]
        first_tx_d = sub_tx_d.groupby("PATIENT_ID")["START_DATE"].min().rename("drv_tx_day")
        sd_d = sd_d.merge(first_tx_d, on="PATIENT_ID", how="left")
        n_prev_d = int((sd_d["drv_tx_day"] < 0).sum())
        n_new_d = int((sd_d["drv_tx_day"] >= 0).sum())
        sd_nu = sd_d[sd_d["drv_tx_day"].isna() | (sd_d["drv_tx_day"] >= 0)].copy()
        rows_d = []
        for r in sd_nu.itertuples(index=False):
            os_m, ev, ent, td = float(r.os_mo), int(r.os_ev), float(r.entry_mo), r.drv_tx_day
            base_d = {
                "PATIENT_ID": r.PATIENT_ID, "driver": drv_k, "lineage": r.lineage,
                "any_mod_5": int(r.any_mod_5), "mod_2p": int(r.mod_2p),
                "is_male": int(r.is_male), "is_met_clean": int(r.is_met_clean),
            }
            if pd.isna(td) or float(td) / 30.4375 >= os_m - 0.01:
                rows_d.append({**base_d, "tstart_d": ent, "tstop_d": ent + os_m, "event": ev, "tx_new": 0})
            elif float(td) <= 0.0:
                rows_d.append({**base_d, "tstart_d": ent, "tstop_d": ent + os_m, "event": ev, "tx_new": 1})
            else:
                tx_m = float(td) / 30.4375
                rows_d.append({**base_d, "tstart_d": ent, "tstop_d": ent + tx_m, "event": 0, "tx_new": 0})
                rows_d.append({**base_d, "tstart_d": ent + tx_m, "tstop_d": ent + os_m, "event": ev, "tx_new": 1})
        tv_d = pd.DataFrame(rows_d)
        tv_d["tx_x_anymod"] = tv_d["tx_new"] * tv_d["any_mod_5"]
        kras_braf_tv_parts.append(tv_d)
        ctv_d = CoxTimeVaryingFitter(penalizer=0.0).fit(
            tv_d[["PATIENT_ID", "tstart_d", "tstop_d", "event", "any_mod_5", "tx_new", "tx_x_anymod", "is_male", "is_met_clean", "lineage"]],
            id_col="PATIENT_ID", start_col="tstart_d", stop_col="tstop_d", event_col="event", strata=["lineage"],
        )
        driver_nu_interactions[drv_k] = {
            "n_driver_total": int(len(sd_d)),
            "n_prevalent_excluded": n_prev_d,
            "n_new_user_cohort": int(tv_d["PATIENT_ID"].nunique()),
            "n_exposed_new": int(tv_d.loc[tv_d["tx_new"] == 1, "PATIENT_ID"].nunique()),
            "events": int(tv_d["event"].sum()),
            "terms": pack_ctv_terms(ctv_d, ["any_mod_5", "tx_new", "tx_x_anymod", "is_male", "is_met_clean"]),
        }
    kras_braf_tv_df = pd.concat(kras_braf_tv_parts, ignore_index=True)

    tx_int_res = {
        "n_patients": int(tv_df["PATIENT_ID"].nunique()),
        "n_events": int(tv_df["event"].sum()),
        "n_exposed": int(tv_df.loc[tv_df["tx_tv"] == 1, "PATIENT_ID"].nunique()),
        "user_type_counts": {k: int(v) for k, v in surv_drv["tx_user_type"].value_counts().items()},
        "seq_tv": pack_ctv_terms(ctv_seq, ["mod_1", "mod_2p", "tx_tv", "tx_x_mod1", "tx_x_mod2p"]),
        "diag_lt": pack_ctv_terms(ctv_lt, ["mod_1", "mod_2p", "tx_tv", "tx_x_mod1", "tx_x_mod2p"]),
        "tv_prev_new_5mod_lt": {
            "n_patients": int(tv_df["PATIENT_ID"].nunique()), "events": int(tv_df["event"].sum()),
            "terms": pack_ctv_terms(ctv_5mod_pn, tv1_covs),
        },
        "tv_prev_new_tier_int_lt": {
            "n_patients": int(tv_df["PATIENT_ID"].nunique()), "events": int(tv_df["event"].sum()),
            "terms": pack_ctv_terms(ctv_tier_pn, tv1b_covs),
        },
        "tv_strict_newuser_5mod_lt": {
            "n_patients": int(tv_new_df["PATIENT_ID"].nunique()), "events": int(tv_new_df["event"].sum()),
            "n_exposed_new": int(tv_new_df.loc[tv_new_df["tx_new"] == 1, "PATIENT_ID"].nunique()),
            "terms": pack_ctv_terms(ctv_nu_5m, tv2_5m_covs),
        },
        "tv_strict_newuser_tier_int_lt": {
            "n_patients": int(tv_new_df["PATIENT_ID"].nunique()), "events": int(tv_new_df["event"].sum()),
            "n_exposed_new": int(tv_new_df.loc[tv_new_df["tx_new"] == 1, "PATIENT_ID"].nunique()),
            "terms": pack_ctv_terms(ctv_nu_ti, tv2_ti_covs),
        },
        "tv_met_strict_newuser_tier_lt": {
            "n_patients": int(tv_met_nu["PATIENT_ID"].nunique()), "events": int(tv_met_nu["event"].sum()),
            "n_exposed_new": int(tv_met_nu.loc[tv_met_nu["tx_new"] == 1, "PATIENT_ID"].nunique()),
            "terms": pack_ctv_terms(ctv_met_nu, ["mod_1", "mod_2p", "tx_new", "new_x_mod1", "new_x_mod2p", "is_male"]),
        },
        "subgroup_os_by_user_type": subgroup_os_user,
        "piecewise_ph_diag_lt": piecewise_ph_res,
        "driver_specific_newuser_interactions": driver_nu_interactions,
    }

    # 5D. Post-Sequencing Landmark (t = 0 at sequencing) Overlap-Weighted 24m & 36m ΔRMST by Baseline Co-Mutation Tier
    surv_drv_rm = surv_drv.rename(columns={"os_mo": "time_mo", "os_ev": "event"}).copy()
    rmst_mod2_vs_0_36 = iptw_delta_rmst(surv_drv_rm[surv_drv_rm["mod_tier_5"].isin(["0_WT", "2plus_Mod"])], "mod_2p", ["is_male", "is_met_clean", "lineage", "primary_driver"], tau=36.0, n_boot=500)
    rmst_mod1_vs_0_36 = iptw_delta_rmst(surv_drv_rm[surv_drv_rm["mod_tier_5"].isin(["0_WT", "1_Mod"])], "mod_1", ["is_male", "is_met_clean", "lineage", "primary_driver"], tau=36.0, n_boot=500)
    rmst_mod2_vs_0_24 = iptw_delta_rmst(surv_drv_rm[surv_drv_rm["mod_tier_5"].isin(["0_WT", "2plus_Mod"])], "mod_2p", ["is_male", "is_met_clean", "lineage", "primary_driver"], tau=24.0, n_boot=500)
    for _rm in (rmst_mod2_vs_0_36, rmst_mod1_vs_0_36, rmst_mod2_vs_0_24):
        _rm["time_origin"] = "post_sequencing_landmark_t0"

    print(f"\n[MSK-CHORD Driver+ Left-Truncated OS (N={cox_tier5_lt['n']:,}, ev={cox_tier5_lt['events']:,}, ZERO leaked CURRENT_AGE_DEID)]")
    print(f"  1 Mod vs 0 WT: aHR={cox_tier5_lt['terms']['mod_1']['hr']} ({cox_tier5_lt['terms']['mod_1']['ci_lo']}-{cox_tier5_lt['terms']['mod_1']['ci_hi']}, P={cox_tier5_lt['terms']['mod_1']['p']:.3g}) | 36m ΔRMST={rmst_mod1_vs_0_36['delta_rmst']} mo")
    print(f"  >=2 Mod vs 0 WT: aHR={cox_tier5_lt['terms']['mod_2p']['hr']} ({cox_tier5_lt['terms']['mod_2p']['ci_lo']}-{cox_tier5_lt['terms']['mod_2p']['ci_hi']}, P={cox_tier5_lt['terms']['mod_2p']['p']:.3g}) | 36m ΔRMST={rmst_mod2_vs_0_36['delta_rmst']} mo (24m {rmst_mod2_vs_0_24['delta_rmst']} mo)")
    print(f"  6-Mod (incl. WGD, N={cox_6mod_lt['n']:,}): " + ", ".join(f"{m}={cox_6mod_lt['terms'][f'mod_{m}']['hr']}(P={cox_6mod_lt['terms'][f'mod_{m}']['p']:.3g})" for m in MODIFIERS))
    print(f"  Matched Targeted-Tx TTD All (N={tgt_ttd_summary['n_total']:,}): 0_WT={tgt_ttd_summary['by_tier']['0_WT']['km_median_mo']}m | 1_Mod={tgt_ttd_summary['by_tier']['1_Mod']['km_median_mo']}m | >=2_Mod={tgt_ttd_summary['by_tier']['2plus_Mod']['km_median_mo']}m (Cox aHR={tgt_ttd_summary['tests']['cox_ttd_2plus_vs_0']['hr']})")
    print(f"  Matched Targeted-Tx TTD Met-Only (N={met_ttd['n_total']:,}): 0_WT={met_ttd['by_tier']['0_WT']['km_median_mo']}m | 1_Mod={met_ttd['by_tier']['1_Mod']['km_median_mo']}m | >=2_Mod={met_ttd['by_tier']['2plus_Mod']['km_median_mo']}m (Cox aHR={met_ttd['cox_ttd_2plus_vs_0']['hr']}, P={met_ttd['cox_ttd_2plus_vs_0']['p']:.3g})")

    # =========================================================================
    # 6. NEGATIVE CONTROLS: PASSENGER GENES (PTPRD/PTPRT/GRIN2A + TTN/MUC16)
    # =========================================================================
    neg_ctrl = {}
    for g_nc in ["nc_PTPRD", "nc_PTPRT", "nc_GRIN2A", "nc_panel_any"]:
        r_nc = fit_unpenalized_cox(surv_drv, [g_nc, "is_male", "is_met_clean"], left_trunc=True, extra_dummies=["lineage", "primary_driver"])
        neg_ctrl[f"MSK_CHORD_{g_nc}"] = {"n_mut": int(surv_drv[g_nc].sum()), **r_nc["terms"][g_nc]}

    tcga_drv_os = tcga_pt[(tcga_pt["is_hypermut"] == 0) & (tcga_pt["any_driver"] == 1) & tcga_pt["os_mo"].notna() & (tcga_pt["os_mo"] > 0.05) & tcga_pt["os_ev"].notna()].copy()
    tcga_drv_os["age"] = tcga_drv_os["age"].fillna(tcga_drv_os["age"].median())
    for g_nc in ["nc_TTN", "nc_MUC16", "nc_wes_any", "nc_panel_any"]:
        r_nc = fit_unpenalized_cox(tcga_drv_os, [g_nc, "age", "is_male"], left_trunc=False, extra_dummies=["lineage"])
        neg_ctrl[f"TCGA_{g_nc}"] = {"n_mut": int(tcga_drv_os[g_nc].sum()), **r_nc["terms"][g_nc]}

    # =========================================================================
    # 7. 100% NON-MSK EXTERNAL SURVIVAL CALIBRATION & RISK SCORE TRANSFER (Figure 4 / Table 3)
    #    Use LINEAGE+DRIVER-ADJUSTED LEFT-TRUNCATED MSK-CHORD beta weights (ZERO lineage conflation!)
    #    Evaluate BOTH cohort-stratified strata(COHORT) AND within-lineage strata(COHORT, lineage) slopes!
    # =========================================================================
    frozen_betas = {m: round(float(cox_5mod_lt["terms"][f"mod_{m}"]["coef"]), 5) for m in MOD_GENE_5}
    print(f"\n[Frozen Primary Adjusted Left-Truncated MSK-CHORD Betas]: {frozen_betas}")

    def eval_external_cohort(df_ext: pd.DataFrame, cname: str, driver_only: bool = True, adjust_smoking: bool = False, stratify_cohort: bool = False) -> dict[str, Any]:
        sub = df_ext[(df_ext["is_hypermut"] == 0) & df_ext["os_mo"].notna() & (df_ext["os_mo"] > 0.05) & df_ext["os_ev"].notna()].copy()
        if driver_only:
            sub = sub[sub["any_driver"] == 1].copy()
        sub["age"] = sub["age"].fillna(sub["age"].median() if sub["age"].notna().any() else 60.0)
        sub["mod_1"] = (sub["mod_count_5"] == 1).astype(int)
        sub["mod_2p"] = (sub["mod_count_5"] >= 2).astype(int)
        sub["any_mod"] = (sub["mod_count_5"] >= 1).astype(int)
        sub["risk_lp"] = sum(frozen_betas[m] * sub[f"mod_{m}"].astype(float) for m in MOD_GENE_5)
        n_tot, n_ev = int(len(sub)), int(sub["os_ev"].sum())
        if n_tot < 20 or n_ev < 8:
            return {"cohort": cname, "n": n_tot, "events": n_ev, "c_index": None, "cal_slope": None}
        c_idx = float(concordance_index(sub["os_mo"], -sub["risk_lp"], sub["os_ev"]))
        # Calibration slope (stratified by COHORT when pooled; plus within-lineage strata(COHORT, lineage)!)
        st_cols = ["COHORT"] if (stratify_cohort and sub["COHORT"].nunique() > 1) else []
        cal_df = sub[["os_mo", "os_ev", "risk_lp"] + st_cols].copy()
        c_cal = CoxPHFitter(penalizer=0.0).fit(cal_df, duration_col="os_mo", event_col="os_ev", strata=st_cols or None)
        cal_slope = float(c_cal.params_["risk_lp"])
        cal_se = float(c_cal.standard_errors_["risk_lp"])
        cal_p_vs_1 = float(2.0 * stats.norm.sf(abs((cal_slope - 1.0) / cal_se))) if cal_se > 0 else None

        # Within-lineage calibration slope (strata by COHORT + lineage where multi-lineage!)
        lin_cal = None
        if sub["lineage"].nunique() > 1 and n_tot >= 100:
            st_lin = (["COHORT"] if (stratify_cohort and sub["COHORT"].nunique() > 1) else []) + ["lineage"]
            c_cal_l = CoxPHFitter(penalizer=0.0).fit(sub[["os_mo", "os_ev", "risk_lp"] + st_lin], duration_col="os_mo", event_col="os_ev", strata=st_lin)
            ls_b = float(c_cal_l.params_["risk_lp"])
            ls_se = float(c_cal_l.standard_errors_["risk_lp"])
            lin_cal = {
                "slope": round(ls_b, 4), "slope_raw": float(ls_b), "ci_lo": round(ls_b - 1.959964 * ls_se, 4), "ci_hi": round(ls_b + 1.959964 * ls_se, 4),
                "p": float(c_cal_l.summary.loc["risk_lp", "p"]),
                "p_vs_1": float(2.0 * stats.norm.sf(abs((ls_b - 1.0) / ls_se))) if ls_se > 0 else None,
            }

        covs_ext = ["mod_1", "mod_2p", "age", "is_male"] if (sub["mod_2p"].sum() >= 5 and (sub["mod_count_5"] == 0).sum() >= 5) else ["any_mod", "age", "is_male"]
        if adjust_smoking and "SMOKING_STATUS" in sub.columns:
            sub["smk_bin"] = sub["SMOKING_STATUS"].astype(str).str.lower().str.contains("yes|ever|smoker|current|former").astype(int)
            covs_ext.append("smk_bin")
        # Prevent zero-event separation (e.g., Prostate n=8, 0 deaths): collapse lineages with <5 deaths into 'Other Solid'
        ev_by_lin = sub.groupby("lineage")["os_ev"].sum()
        keep_lins = set(ev_by_lin[ev_by_lin >= 5].index)
        sub["lineage_clean"] = np.where(sub["lineage"].isin(keep_lins), sub["lineage"], "Other Solid")
        extra_d = ["lineage_clean"] if sub["lineage_clean"].nunique() > 1 and len(sub) >= 100 else []
        try:
            r_ext = fit_unpenalized_cox(sub, covs_ext, left_trunc=False, extra_dummies=extra_d, strata_cols=st_cols)
        except Exception:
            r_ext = fit_unpenalized_cox(sub, covs_ext[:1], left_trunc=False, strata_cols=st_cols)
        wgd_res = None
        if sub["mod_WGD"].notna().sum() >= 50 and (sub["mod_WGD"] == 1).sum() >= 10:
            try:
                rw = fit_unpenalized_cox(sub[sub["mod_WGD"].notna()], ["mod_WGD", "age", "is_male"], left_trunc=False, extra_dummies=extra_d, strata_cols=st_cols)
                wgd_res = rw["terms"]["mod_WGD"]
            except Exception:
                pass
        km_36 = {}
        for t_lbl in ["0_WT", "1_Mod", "2plus_Mod"]:
            gs = sub[sub["mod_tier_5"] == t_lbl]
            if len(gs) >= 5:
                kmf = KaplanMeierFitter().fit(gs["os_mo"], gs["os_ev"])
                sf = kmf.survival_function_
                s36 = float(sf.loc[sf.index <= 36.0].iloc[-1, 0]) if (sf.index <= 36.0).any() else 1.0
                km_36[t_lbl] = {"n": int(len(gs)), "os_36m_pct": round(100.0 * s36, 1), "med_os_mo": round(float(kmf.median_survival_time_), 1) if np.isfinite(kmf.median_survival_time_) else None}
        return {
            "cohort": cname, "n": n_tot, "events": n_ev,
            "c_index": round(c_idx, 4),
            "cal_slope": round(cal_slope, 4), "cal_slope_raw": float(cal_slope), "cal_slope_ci_lo": round(cal_slope - 1.959964 * cal_se, 4), "cal_slope_ci_hi": round(cal_slope + 1.959964 * cal_se, 4),
            "cal_slope_p": float(c_cal.summary.loc["risk_lp", "p"]),
            "cal_slope_p_vs_1": cal_p_vs_1,
            "within_lineage_cal": lin_cal,
            "cox_terms": r_ext["terms"], "wgd_cox": wgd_res, "km_36m": km_36,
        }

    ext_val = {
        "TCGA_Driver": eval_external_cohort(tcga_pt, "TCGA PanCanAtlas (Driver+ Primary WES)", driver_only=True),
        "PCAWG_Driver": eval_external_cohort(pc_pt, "PCAWG WGS (Driver+ All Donors)", driver_only=True),
        "PCAWG_ICGC_NonTCGA_Driver": eval_external_cohort(pc_pt[pc_pt["is_icgc_non_tcga"] == 1], "PCAWG ICGC Strictly Non-TCGA (Driver+)", driver_only=True),
        "POG570_Driver": eval_external_cohort(pg_pt, "Canada POG570 Metastatic WGS (Driver+)", driver_only=True),
        "POG570_All": eval_external_cohort(pg_pt, "Canada POG570 Metastatic WGS (All MSS)", driver_only=False),
        "OncoSG_LUAD_All": eval_external_cohort(osg_pt, "Singapore OncoSG East Asian LUAD (Smoking-Adj, Secondary All-Comer)", driver_only=False, adjust_smoking=True),
        "OncoSG_LUAD_Driver": eval_external_cohort(osg_pt, "Singapore OncoSG East Asian LUAD (Driver+ Subset)", driver_only=True),
        "DFCI_Mel_BRAF": eval_external_cohort(mel_pt[mel_pt["drv_BRAF_V600E"] == 1], "DFCI Metastatic Melanoma (BRAF V600E)", driver_only=False),
        "DFCI_Mel_All": eval_external_cohort(mel_pt, "DFCI Metastatic Melanoma (Secondary All-Comer MSS)", driver_only=False),
    }
    ext_pool_df = pd.concat([
        tcga_pt[["PATIENT_ID", "COHORT", "lineage", "any_driver", "primary_driver", "is_hypermut", "os_mo", "os_ev", "age", "is_male", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "mod_WGD", "mod_count_5", "mod_tier_5"]],
        pc_pt[pc_pt["is_icgc_non_tcga"] == 1][["PATIENT_ID", "COHORT", "lineage", "any_driver", "primary_driver", "is_hypermut", "os_mo", "os_ev", "age", "is_male", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "mod_WGD", "mod_count_5", "mod_tier_5"]],
        pg_pt[["PATIENT_ID", "COHORT", "lineage", "any_driver", "primary_driver", "is_hypermut", "os_mo", "os_ev", "age", "is_male", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "mod_WGD", "mod_count_5", "mod_tier_5"]],
        osg_pt[["PATIENT_ID", "COHORT", "lineage", "any_driver", "primary_driver", "is_hypermut", "os_mo", "os_ev", "age", "is_male", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "mod_WGD", "mod_count_5", "mod_tier_5"]],
        mel_pt[["PATIENT_ID", "COHORT", "lineage", "any_driver", "primary_driver", "is_hypermut", "os_mo", "os_ev", "age", "is_male", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "mod_WGD", "mod_count_5", "mod_tier_5"]],
    ], ignore_index=True)
    ext_val["Pooled_5NonMSK_Driver"] = eval_external_cohort(ext_pool_df, "Pooled 5 Non-MSK Cohorts (Driver+, Zero Overlap, Cohort-Stratified)", driver_only=True, stratify_cohort=True)
    ext_pool_notcga = ext_pool_df[ext_pool_df["COHORT"] != "TCGA_32"].copy()
    ext_val["Pooled_4NonMSK_ExclTCGA_Driver"] = eval_external_cohort(ext_pool_notcga, "Pooled 4 Non-MSK Cohorts Excl. TCGA (Driver+, Cohort-Stratified)", driver_only=True, stratify_cohort=True)

    # DerSimonian-Laird random-effects meta-analysis of calibration slopes across the 5 mutually exclusive external Driver+ cohorts
    def _dl_meta_slopes(keys_list: list[str]) -> dict[str, Any]:
        ys, vs, ns = [], [], []
        for ck in keys_list:
            obj = ext_val.get(ck, {})
            sl = obj.get("cal_slope_raw")
            lo = obj.get("cal_slope_ci_lo")
            hi = obj.get("cal_slope_ci_hi")
            if sl is not None and lo is not None and hi is not None and hi > lo:
                se = (hi - lo) / (2.0 * 1.959964)
                ys.append(float(sl))
                vs.append(se * se)
                ns.append(int(obj["n"]))
        k_n = len(ys)
        ys_a, vs_a = np.array(ys), np.array(vs)
        w_fe = 1.0 / vs_a
        mu_fe = float(np.sum(w_fe * ys_a) / np.sum(w_fe))
        Q = float(np.sum(w_fe * (ys_a - mu_fe) ** 2))
        df_q = max(1, k_n - 1)
        p_q = float(1.0 - stats.chi2.cdf(Q, df_q))
        c_dl = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
        tau2 = max(0.0, (Q - df_q) / c_dl) if c_dl > 0 else 0.0
        i2 = max(0.0, 100.0 * (Q - df_q) / Q) if Q > 0 else 0.0
        w_re = 1.0 / (vs_a + tau2)
        mu_re = float(np.sum(w_re * ys_a) / np.sum(w_re))
        se_re = float(math.sqrt(1.0 / np.sum(w_re)))
        p0_re = float(2.0 * stats.norm.sf(abs(mu_re / se_re))) if se_re > 0 else None
        p1_re = float(2.0 * stats.norm.sf(abs((mu_re - 1.0) / se_re))) if se_re > 0 else None
        return {
            "k_cohorts": k_n, "cohorts": keys_list, "n_total": int(sum(ns)),
            "re_slope": round(mu_re, 4), "re_ci_lo": round(mu_re - 1.959964 * se_re, 4), "re_ci_hi": round(mu_re + 1.959964 * se_re, 4),
            "re_p_vs_0": p0_re, "re_p_vs_1": p1_re,
            "fe_slope": round(mu_fe, 4), "cochran_q": round(Q, 3), "q_p": p_q, "i2_pct": round(i2, 1), "tau2": round(tau2, 4),
        }

    ext_meta_5 = _dl_meta_slopes(["TCGA_Driver", "PCAWG_ICGC_NonTCGA_Driver", "POG570_Driver", "OncoSG_LUAD_Driver", "DFCI_Mel_BRAF"])
    ext_meta_4_notcga = _dl_meta_slopes(["PCAWG_ICGC_NonTCGA_Driver", "POG570_Driver", "OncoSG_LUAD_Driver", "DFCI_Mel_BRAF"])
    ext_val["RandomEffects_Meta_5Cohorts"] = ext_meta_5
    ext_val["RandomEffects_Meta_4Cohorts_ExclTCGA"] = ext_meta_4_notcga

    print("\n[100% Non-MSK External Survival Calibration (Frozen Adjusted LT MSK-CHORD Betas)]")
    for k, v in ext_val.items():
        if v.get("c_index") is not None:
            t2 = v["cox_terms"].get("mod_2p", v["cox_terms"].get("any_mod", {}))
            wl = v.get("within_lineage_cal")
            wl_s = f" | WithinLinSlope={wl['slope']:.3f}(P={wl['p']:.3g})" if wl else ""
            print(f"  {k:28s}: N={v['n']:4d}, ev={v['events']:4d} | C={v['c_index']:.3f} | Slope={v['cal_slope']:.3f}(P={v['cal_slope_p']:.3g}){wl_s} | HighMod aHR={t2.get('hr')} (P={t2.get('p', 1):.3g})")

    # =========================================================================
    # 8. TRIPOD+AI CLINICAL UTILITY: 5-FOLD STRATIFIED OOF CV + SURVIVAL-ADJUSTED KM DCA (ZERO DROPPED CENSORED, ZERO REFITTING!)
    # =========================================================================
    from sklearn.model_selection import StratifiedKFold

    def km_event_prob_at_t(times: np.ndarray, events: np.ndarray, tau: float = 24.0) -> float:
        if len(times) == 0:
            return 0.0
        kmf = KaplanMeierFitter().fit(times, event_observed=events)
        sf = kmf.survival_function_
        idx = sf.index[sf.index <= tau]
        s_t = float(sf.loc[idx[-1]].iloc[0]) if len(idx) > 0 else 1.0
        return max(0.0, min(1.0, 1.0 - s_t))

    def ipcw_auc_brier_at_t(times: np.ndarray, events: np.ndarray, risks: np.ndarray, tau: float = 24.0) -> tuple[float, float]:
        """Inverse-probability-of-censoring weighted (IPCW) time-dependent AUC & Brier score at tau months (Blanche et al. 2013)."""
        km_c = KaplanMeierFitter().fit(times, event_observed=(1 - events))
        sf_c = km_c.survival_function_
        c_times = sf_c.index.values
        c_surv = sf_c.iloc[:, 0].values

        def _g_at(t_vals: np.ndarray) -> np.ndarray:
            idx = np.searchsorted(c_times, t_vals, side="right") - 1
            g = np.where(idx >= 0, c_surv[np.clip(idx, 0, len(c_surv) - 1)], 1.0)
            return np.clip(g, 0.05, 1.0)

        is_case = (events == 1) & (times <= tau)
        is_ctrl = times > tau
        g_case = _g_at(np.maximum(0.0, times[is_case] - 1e-6))
        g_tau = float(_g_at(np.array([tau]))[0])
        w_case = 1.0 / g_case
        w_ctrl = np.full(int(is_ctrl.sum()), 1.0 / g_tau, dtype=float)
        # IPCW Brier score at tau
        brier_num = float(np.sum(w_case * ((1.0 - risks[is_case]) ** 2)) + np.sum(w_ctrl * ((0.0 - risks[is_ctrl]) ** 2)))
        brier = brier_num / max(1e-9, float(np.sum(w_case) + np.sum(w_ctrl)))
        # IPCW cumulative/dynamic ROC-AUC at tau
        r_case = risks[is_case]
        r_ctrl = risks[is_ctrl]
        if len(r_case) == 0 or len(r_ctrl) == 0:
            return np.nan, brier
        # Vectorized weighted concordance
        cmp_gt = (r_case[:, None] > r_ctrl[None, :]).astype(float)
        cmp_eq = (r_case[:, None] == r_ctrl[None, :]).astype(float) * 0.5
        w_mat = w_case[:, None] * w_ctrl[None, :]
        auc_ipcw = float(np.sum(w_mat * (cmp_gt + cmp_eq)) / max(1e-9, float(np.sum(w_mat))))
        return auc_ipcw, brier

    def compute_oof_dca_nri(df_in: pd.DataFrame, label: str, is_external: bool = False, include_ext_driver: bool = True, n_boot: int = 500) -> dict[str, Any]:
        sub_all = df_in[(df_in["os_mo"].notna()) & (df_in["os_mo"] > 0.05) & (df_in["os_ev"].notna())].copy().reset_index(drop=True)
        sub_all["risk_lp"] = sum(frozen_betas[m] * sub_all[f"mod_{m}"].astype(float) for m in MOD_GENE_5)
        if is_external:
            sub_all["age_c"] = sub_all["age"].fillna(sub_all["age"].median() if sub_all["age"].notna().any() else 60.0)
            base_covs = ["age_c", "is_male"]
            dum_cols = ["COHORT", "lineage", "primary_driver"] if include_ext_driver else ["COHORT", "lineage"]
            add_cols = ["risk_lp"]  # SINGLE untouched frozen MSK-CHORD scalar — ZERO refitting of 5 gene weights!
        else:
            # MSK-CHORD: strictly NO CURRENT_AGE_DEID!
            base_covs = ["is_male", "is_met_clean"]
            dum_cols = ["lineage", "primary_driver"]
            add_cols = ["mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2"]

        X_dum = pd.concat([pd.get_dummies(sub_all[c].astype(str), prefix=c[:3], drop_first=True, dtype=float) for c in dum_cols if sub_all[c].nunique() > 1], axis=1)
        Xb_all = pd.concat([sub_all[base_covs].reset_index(drop=True), X_dum.reset_index(drop=True)], axis=1)
        Xf_all = pd.concat([sub_all[base_covs + add_cols].reset_index(drop=True), X_dum.reset_index(drop=True)], axis=1)

        # (A) Survival-Adjusted 5-Fold OOF Cox 24-Month Risk & KM DCA across ALL N patients (ZERO dropped censored!)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        p_surv_b = np.zeros(len(sub_all), dtype=float)
        p_surv_f = np.zeros(len(sub_all), dtype=float)
        ev_arr = sub_all["os_ev"].astype(int).values
        t_arr = sub_all["os_mo"].astype(float).values
        for tr_i, te_i in skf.split(Xb_all, ev_arr):
            for X_mat, out_p in ((Xb_all, p_surv_b), (Xf_all, p_surv_f)):
                tr_df = X_mat.iloc[tr_i].copy()
                keep_c = [c for c in tr_df.columns if tr_df[c].std() > 1e-8]
                tr_df = tr_df[keep_c].copy()
                tr_df["T"] = t_arr[tr_i]
                tr_df["E"] = ev_arr[tr_i]
                cph_cv = CoxPHFitter(penalizer=0.01).fit(tr_df, duration_col="T", event_col="E")
                sf_te = cph_cv.predict_survival_function(X_mat.iloc[te_i][keep_c], times=[24.0])
                out_p[te_i] = np.clip(1.0 - sf_te.iloc[0].values, 0.0, 1.0)

        p_all_24 = km_event_prob_at_t(t_arr, ev_arr, 24.0)
        dca_grid = []
        N_all = len(sub_all)

        def _surv_nb_arr(times_v, events_v, probs_v, pt_val):
            w_val = pt_val / (1.0 - pt_val)
            m = probs_v >= pt_val
            frac = float(m.mean())
            if frac <= 0.0:
                return 0.0
            p_ev_m = km_event_prob_at_t(times_v[m], events_v[m], 24.0)
            return frac * (p_ev_m - (1.0 - p_ev_m) * w_val)

        # Bootstrap 95% CIs for ΔNB at key thresholds & IPCW AUC/Brier + binary AUROC/NRI/IDI
        rng_b = np.random.default_rng(42)
        boot_indices = [rng_b.integers(0, N_all, size=N_all) for _ in range(n_boot)]
        key_pts = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
        boot_dnb = {pt: [] for pt in key_pts}
        for bi in boot_indices[:min(n_boot, 250)]:
            tb, eb, pbb, pfb = t_arr[bi], ev_arr[bi], p_surv_b[bi], p_surv_f[bi]
            for pt in key_pts:
                boot_dnb[pt].append(_surv_nb_arr(tb, eb, pfb, pt) - _surv_nb_arr(tb, eb, pbb, pt))

        for pt in key_pts:
            w = pt / (1.0 - pt)
            nb_all = p_all_24 - (1.0 - p_all_24) * w
            nb_b = _surv_nb_arr(t_arr, ev_arr, p_surv_b, pt)
            nb_f = _surv_nb_arr(t_arr, ev_arr, p_surv_f, pt)
            dnb_lo, dnb_hi = np.percentile(boot_dnb[pt], [2.5, 97.5])
            dca_grid.append({
                "threshold": pt, "treat_all": round(nb_all, 4), "treat_none": 0.0,
                "driver_only_model": round(nb_b, 4), "driver_plus_modifiers": round(nb_f, 4),
                "delta_nb": round(nb_f - nb_b, 4),
                "delta_nb_ci_lo": round(float(dnb_lo), 4), "delta_nb_ci_hi": round(float(dnb_hi), 4),
            })

        # (B) IPCW Time-Dependent 24-Month AUC & Brier Score across ALL N patients (no censoring drop!)
        ipcw_auc_b, ipcw_br_b = ipcw_auc_brier_at_t(t_arr, ev_arr, p_surv_b, 24.0)
        ipcw_auc_f, ipcw_br_f = ipcw_auc_brier_at_t(t_arr, ev_arr, p_surv_f, 24.0)
        b_ipcw_dauc, b_ipcw_dbr = [], []
        for bi in boot_indices[:min(n_boot, 250)]:
            ab, bb = ipcw_auc_brier_at_t(t_arr[bi], ev_arr[bi], p_surv_b[bi], 24.0)
            af, bf = ipcw_auc_brier_at_t(t_arr[bi], ev_arr[bi], p_surv_f[bi], 24.0)
            if np.isfinite(ab) and np.isfinite(af):
                b_ipcw_dauc.append(af - ab)
                b_ipcw_dbr.append(bf - bb)

        # (C) 5-Fold Stratified OOF Binary 24-Month Discrimination & Reclassification (with 500-boot 95% CIs!)
        eval_mask = ((sub_all["os_mo"] >= 24.0) | ((sub_all["os_ev"] == 1) & (sub_all["os_mo"] <= 24.0))).values
        y24 = ((sub_all.loc[eval_mask, "os_ev"] == 1) & (sub_all.loc[eval_mask, "os_mo"] <= 24.0)).astype(int).values
        pb_e = p_surv_b[eval_mask]
        pf_e = p_surv_f[eval_mask]
        auc_b, auc_f = float(roc_auc_score(y24, pb_e)), float(roc_auc_score(y24, pf_e))
        br_b, br_f = float(brier_score_loss(y24, pb_e)), float(brier_score_loss(y24, pf_e))
        ev_m, nev_m = (y24 == 1), (y24 == 0)
        nri_cont = float(((pf_e[ev_m] > pb_e[ev_m]).mean() - (pf_e[ev_m] < pb_e[ev_m]).mean()) + ((pf_e[nev_m] < pb_e[nev_m]).mean() - (pf_e[nev_m] > pb_e[nev_m]).mean()))
        thr_cat = 0.35
        cat_b, cat_f = (pb_e >= thr_cat).astype(int), (pf_e >= thr_cat).astype(int)
        nri_cat = float(((cat_f[ev_m] > cat_b[ev_m]).mean() - (cat_f[ev_m] < cat_b[ev_m]).mean()) + ((cat_f[nev_m] < cat_b[nev_m]).mean() - (cat_f[nev_m] > cat_b[nev_m]).mean()))
        idi = float((pf_e[ev_m].mean() - pf_e[nev_m].mean()) - (pb_e[ev_m].mean() - pb_e[nev_m].mean()))

        b_dauc, b_nri, b_idi = [], [], []
        n_ev24 = len(y24)
        for _ in range(n_boot):
            bi2 = rng_b.integers(0, n_ev24, size=n_ev24)
            yb, pbb2, pfb2 = y24[bi2], pb_e[bi2], pf_e[bi2]
            if yb.sum() < 5 or (1 - yb).sum() < 5:
                continue
            b_dauc.append(float(roc_auc_score(yb, pfb2) - roc_auc_score(yb, pbb2)))
            em2, nem2 = (yb == 1), (yb == 0)
            b_nri.append(float(((pfb2[em2] > pbb2[em2]).mean() - (pfb2[em2] < pbb2[em2]).mean()) + ((pfb2[nem2] < pbb2[nem2]).mean() - (pfb2[nem2] > pbb2[nem2]).mean())))
            b_idi.append(float((pfb2[em2].mean() - pfb2[nem2].mean()) - (pbb2[em2].mean() - pbb2[nem2].mean())))

        t_cnt = sub_all["mod_tier_5"].value_counts().to_dict()
        return {
            "label": label, "n_total_dca": int(N_all), "km_24m_event_pct": round(100.0 * p_all_24, 1),
            "baseline_covariates": base_covs + dum_cols,
            "n_24m_eval": int(len(y24)), "events_24m": int(y24.sum()), "event_rate_pct": round(100.0 * float(y24.mean()), 1),
            "auroc_base": round(auc_b, 4), "auroc_full": round(auc_f, 4), "delta_auroc": round(auc_f - auc_b, 4),
            "delta_auroc_ci_lo": round(float(np.percentile(b_dauc, 2.5)), 4), "delta_auroc_ci_hi": round(float(np.percentile(b_dauc, 97.5)), 4),
            "brier_base": round(br_b, 4), "brier_full": round(br_f, 4),
            "ipcw_auc_base": round(ipcw_auc_b, 4), "ipcw_auc_full": round(ipcw_auc_f, 4), "delta_ipcw_auc": round(ipcw_auc_f - ipcw_auc_b, 4),
            "delta_ipcw_auc_ci_lo": round(float(np.percentile(b_ipcw_dauc, 2.5)), 4), "delta_ipcw_auc_ci_hi": round(float(np.percentile(b_ipcw_dauc, 97.5)), 4),
            "ipcw_brier_base": round(ipcw_br_b, 4), "ipcw_brier_full": round(ipcw_br_f, 4), "delta_ipcw_brier": round(ipcw_br_f - ipcw_br_b, 4),
            "delta_ipcw_brier_ci_lo": round(float(np.percentile(b_ipcw_dbr, 2.5)), 4), "delta_ipcw_brier_ci_hi": round(float(np.percentile(b_ipcw_dbr, 97.5)), 4),
            "nri_continuous": round(nri_cont, 4),
            "nri_continuous_ci_lo": round(float(np.percentile(b_nri, 2.5)), 4), "nri_continuous_ci_hi": round(float(np.percentile(b_nri, 97.5)), 4),
            "nri_categorical_35": round(nri_cat, 4),
            "idi": round(idi, 4),
            "idi_ci_lo": round(float(np.percentile(b_idi, 2.5)), 4), "idi_ci_hi": round(float(np.percentile(b_idi, 97.5)), 4),
            "tier_counts": {k: int(v) for k, v in t_cnt.items()},
            "dca_grid": dca_grid,
        }

    cu_msk = compute_oof_dca_nri(surv_drv, "MSK-CHORD Driver+ 24-Month Mortality (5-Fold OOF Survival DCA)", is_external=False)
    cu_ext = compute_oof_dca_nri(ext_pool_df[(ext_pool_df["is_hypermut"] == 0) & (ext_pool_df["any_driver"] == 1)], "Pooled 5 Non-MSK External Driver+ (Driver-Matched Baseline + Frozen MSK LP, 5-Fold OOF Survival DCA)", is_external=True, include_ext_driver=True)
    cu_ext_nodrv = compute_oof_dca_nri(ext_pool_df[(ext_pool_df["is_hypermut"] == 0) & (ext_pool_df["any_driver"] == 1)], "Pooled 5 Non-MSK External Driver+ (Legacy No-Driver Baseline Sensitivity)", is_external=True, include_ext_driver=False, n_boot=200)
    print(f"\n[TRIPOD+AI OOF Clinical Utility] MSK-CHORD (N_DCA={cu_msk['n_total_dca']:,}): OOF AUROC {cu_msk['auroc_base']:.3f}->{cu_msk['auroc_full']:.3f} (+{cu_msk['delta_auroc']:.3f}, IPCW AUC {cu_msk['ipcw_auc_base']:.3f}->{cu_msk['ipcw_auc_full']:.3f}), cont-NRI={cu_msk['nri_continuous']:+.3f}, IDI={cu_msk['idi']:+.3f}")
    print(f"[TRIPOD+AI OOF Clinical Utility] Non-MSK Ext Driver-Matched (N_DCA={cu_ext['n_total_dca']:,}, Frozen LP): OOF AUROC {cu_ext['auroc_base']:.3f}->{cu_ext['auroc_full']:.3f} ({cu_ext['delta_auroc']:+.3f}, 95% CI {cu_ext['delta_auroc_ci_lo']:+.3f} to {cu_ext['delta_auroc_ci_hi']:+.3f}; IPCW AUC {cu_ext['ipcw_auc_base']:.3f}->{cu_ext['ipcw_auc_full']:.3f}), cont-NRI={cu_ext['nri_continuous']:+.3f}, IDI={cu_ext['idi']:+.3f}")

    # =========================================================================
    # 9. 28-SPECIFICATION MULTIVERSE SENSITIVITY GRID (Figure S2 / Table S6)
    #    ZERO CURRENT_AGE_DEID, ZERO future conditioning, exact IMPACT468/505 & mod6_1 & PCAWG non-TCGA n=26!
    # =========================================================================
    mv_specs = []
    surv_all_drv = surv[surv["any_driver"] == 1].copy()
    surv_all_drv["mod_1"] = (surv_all_drv["mod_count_5"] == 1).astype(int)
    surv_all_drv["mod_2p"] = (surv_all_drv["mod_count_5"] >= 2).astype(int)
    surv_drv["stk_keap_both"] = ((surv_drv["mod_STK11"] == 1) & (surv_drv["mod_KEAP1"] == 1)).astype(int)
    surv_drv["stk_or_keap"] = ((surv_drv["mod_STK11"] == 1) | (surv_drv["mod_KEAP1"] == 1)).astype(int)
    gp_col = surv_drv.get("GENE_PANEL", pd.Series("", index=surv_drv.index)).astype(str).str.upper()
    surv_drv["is_modern_era"] = gp_col.str.contains("468|505").astype(int)

    m50_drv_os = m50_pt[(m50_pt["is_hypermut"] == 0) & (m50_pt["any_driver"] == 1) & m50_pt["os_mo"].notna() & (m50_pt["os_mo"] > 0.05) & m50_pt["os_ev"].notna()].copy()
    m50_drv_os["age"] = m50_drv_os["age"].fillna(m50_drv_os["age"].median())
    m50_drv_os["is_met_clean"] = m50_drv_os["is_met"].fillna(0).astype(int)
    m50_drv_os["mod_1"] = (m50_drv_os["mod_count_5"] == 1).astype(int)
    m50_drv_os["mod_2p"] = (m50_drv_os["mod_count_5"] >= 2).astype(int)
    m50_drv_os["mod6_1"] = (m50_drv_os["mod_count_6"] == 1).astype(int)
    m50_drv_os["mod6_2p"] = (m50_drv_os["mod_count_6"] >= 2).astype(int)

    # Overlap subset with TRUE baseline AGE_AT_DX from MSK-50K (zero reverse-causality!)
    surv_drv_agedx = surv_drv[surv_drv["age_at_dx_m50"].notna()].copy()

    # Spec tuples: (cohort, label, df, covs, target, left_trunc, extra_dummies, strata_cols, time_col)
    spec_defs = [
        ("MSK-CHORD", "Primary: >=2 Mod vs 0 WT (Diag-LT, MSS)", surv_drv, ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Sequencing-T0 Cox: >=2 Mod vs 0 WT (MSS)", surv_drv, ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", False, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Including Hypermutated Tumors (Diag-LT)", surv_all_drv, ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "6-Modifier Burden incl. FACETS WGD (Diag-LT)", surv_drv_wgd, ["mod6_1", "mod6_2p", "is_male", "is_met_clean"], "mod6_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Primary Biopsies Only (Diag-LT)", surv_drv[surv_drv["is_met_clean"] == 0], ["mod_1", "mod_2p", "is_male"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Metastatic Biopsies Only (Diag-LT)", surv_drv[surv_drv["is_met_clean"] == 1], ["mod_1", "mod_2p", "is_male"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "NSCLC Smoking-Adjusted (Diag-LT)", nsclc_drv, ["mod_1", "mod_2p", "is_smoker", "is_male", "is_met_clean"], "mod_2p", True, ["primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Non-NSCLC Lineages Only (Diag-LT)", non_nsclc_drv, ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Never-Smokers Only (Diag-LT)", surv_drv[surv_drv["is_smoker"] == 0], ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Modern Panel Era (IMPACT468/505, Diag-LT)", surv_drv[surv_drv["is_modern_era"] == 1], ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Legacy Panel Era (IMPACT341/410, Diag-LT)", surv_drv[surv_drv["is_modern_era"] == 0], ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", True, [], ["lineage", "primary_driver"], "os_mo"),
        ("MSK-CHORD", "Strict New-User Matched Tx OS (Tx-Start Anchor)", tgt_coh[(tgt_coh["tx_user_type"] == "New_User") & (tgt_coh["post_tgt_os"] > 0.05)], ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", False, [], ["lineage", "primary_driver"], "post_tgt_os"),
        ("MSK-CHORD", "MSK-50K Overlap Baseline AGE_AT_DX-Adj (Diag-LT)", surv_drv_agedx, ["mod_1", "mod_2p", "age_at_dx_m50", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "CDKN2A HomDel (-2) Only vs Pure WT", surv_drv[(surv_drv["mod_CDKN2A"] == 0) | (surv_drv["cdkn2a_homdel"] == 1)], ["cdkn2a_homdel", "is_male", "is_met_clean"], "cdkn2a_homdel", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "CDKN2A Point/Trunc Mut Only vs Pure WT", surv_drv[(surv_drv["mod_CDKN2A"] == 0) | (surv_drv["cdkn2a_mut"] == 1)], ["cdkn2a_mut", "is_male", "is_met_clean"], "cdkn2a_mut", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "STK11+KEAP1 Double Co-Mutation (All Driver+)", surv_drv, ["stk_keap_both", "is_male", "is_met_clean"], "stk_keap_both", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "STK11 or KEAP1 Single/Any (KRAS G12C)", surv_drv[surv_drv["drv_KRAS_G12C"] == 1], ["stk_or_keap", "is_male", "is_met_clean"], "stk_or_keap", True, ["lineage"], [], "os_mo"),
        ("MSK-CHORD", "MDM2 Amp in TP53-WT Driver+ Tumors", tp53_wt_drv, ["mod_MDM2", "is_male", "is_met_clean"], "mod_MDM2", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "TMB-Adjusted Continuous Sensitivity", surv_drv, ["mod_1", "mod_2p", "tmb_clean", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-CHORD", "Excl. Paired-Biopsy Overlap Pts (MSK-50K)", surv_drv[~surv_drv["PATIENT_ID"].isin(set(paired_df["PATIENT_ID"]))], ["mod_1", "mod_2p", "is_male", "is_met_clean"], "mod_2p", True, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-50K", "MSK-50K Driver+ Pan-Cancer (5-Mod >=2 vs 0)", m50_drv_os, ["mod_1", "mod_2p", "age", "is_male", "is_met_clean"], "mod_2p", False, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-50K", "MSK-50K Non-CHORD Unique Driver+ (>=2 vs 0)", m50_drv_os[~m50_drv_os["PATIENT_ID"].isin(msk_overlap_pts)], ["mod_1", "mod_2p", "age", "is_male", "is_met_clean"], "mod_2p", False, ["lineage", "primary_driver"], [], "os_mo"),
        ("MSK-50K", "MSK-50K Driver+ WGD-Incl. 6-Mod (>=2 vs 0)", m50_drv_os[m50_drv_os["mod_WGD"].notna()], ["mod6_1", "mod6_2p", "age", "is_male", "is_met_clean"], "mod6_2p", False, ["lineage", "primary_driver"], [], "os_mo"),
        ("TCGA (Non-MSK)", "TCGA PanCanAtlas Driver+ (>=2 Mod vs 0 WT)", tcga_drv_os.assign(mod_1=(tcga_drv_os["mod_count_5"] == 1).astype(int), mod_2p=(tcga_drv_os["mod_count_5"] >= 2).astype(int)), ["mod_1", "mod_2p", "age", "is_male"], "mod_2p", False, ["lineage"], [], "os_mo"),
        ("PCAWG (Non-MSK)", "PCAWG ICGC Non-TCGA Driver+ (>=2 vs 0)", pc_pt[(pc_pt["is_icgc_non_tcga"] == 1) & (pc_pt["is_hypermut"] == 0) & (pc_pt["any_driver"] == 1) & pc_pt["os_mo"].notna() & (pc_pt["os_mo"] > 0.05)].assign(age=lambda x: x["age"].fillna(60.0), mod_1=lambda x: (x["mod_count_5"] == 1).astype(int), mod_2p=lambda x: (x["mod_count_5"] >= 2).astype(int)), ["mod_1", "mod_2p", "age", "is_male"], "mod_2p", False, [], [], "os_mo"),
        ("POG570 (Non-MSK)", "POG570 Metastatic WGS Driver+ (Any Mod vs 0)", pg_pt[(pg_pt["is_hypermut"] == 0) & (pg_pt["any_driver"] == 1) & pg_pt["os_mo"].notna() & (pg_pt["os_mo"] > 0.05)].assign(age=lambda x: x["age"].fillna(60.0), any_m=lambda x: (x["mod_count_5"] >= 1).astype(int)), ["any_m", "age", "is_male"], "any_m", False, [], [], "os_mo"),
        ("OncoSG (Non-MSK)", "OncoSG East Asian LUAD (Smoking-Adj, >=2 vs 0)", osg_pt[(osg_pt["is_hypermut"] == 0) & osg_pt["os_mo"].notna() & (osg_pt["os_mo"] > 0.05)].assign(age=lambda x: x["age"].fillna(62.0), mod_1=lambda x: (x["mod_count_5"] == 1).astype(int), mod_2p=lambda x: (x["mod_count_5"] >= 2).astype(int), smk=lambda x: x["SMOKING_STATUS"].astype(str).str.lower().str.contains("yes|ever|smoker").astype(int)), ["mod_1", "mod_2p", "smk", "age", "is_male"], "mod_2p", False, [], [], "os_mo"),
        ("Pooled 5 Non-MSK", "Pooled 5 Non-MSK External Driver+ (Cohort-Strat)", ext_pool_df[(ext_pool_df["is_hypermut"] == 0) & (ext_pool_df["any_driver"] == 1) & ext_pool_df["os_mo"].notna() & (ext_pool_df["os_mo"] > 0.05)].assign(age=lambda x: x["age"].fillna(60.0), mod_1=lambda x: (x["mod_count_5"] == 1).astype(int), mod_2p=lambda x: (x["mod_count_5"] >= 2).astype(int)), ["mod_1", "mod_2p", "age", "is_male"], "mod_2p", False, ["lineage"], ["COHORT"], "os_mo"),
    ]

    for idx_sp, (coh_l, lbl, df_sp, covs_sp, target_c, lt_flag, dum_sp, strat_sp, t_col) in enumerate(spec_defs, 1):
        try:
            r_sp = fit_unpenalized_cox(df_sp, covs_sp, left_trunc=lt_flag, extra_dummies=dum_sp, strata_cols=strat_sp, time_col=t_col)
            t = r_sp["terms"][target_c]
            mv_specs.append({
                "spec_id": idx_sp, "cohort": coh_l, "label": lbl,
                "n": r_sp["n"], "events": r_sp["events"],
                "hr": t["hr"], "hr_raw": t.get("hr_raw", t["hr"]), "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"], "p": t["p"],
                "e_value_point": t["e_value_point"], "e_value_ci": t["e_value_ci"],
            })
        except Exception as exc:
            print(f"  [WARN] Multiverse spec {idx_sp} ({lbl}) fallback without lineage dummies: {exc}")
            r_sp = fit_unpenalized_cox(df_sp, covs_sp[:3], left_trunc=lt_flag, extra_dummies=[], strata_cols=strat_sp, time_col=t_col)
            t = r_sp["terms"][target_c]
            mv_specs.append({
                "spec_id": idx_sp, "cohort": coh_l, "label": lbl,
                "n": r_sp["n"], "events": r_sp["events"],
                "hr": t["hr"], "hr_raw": t.get("hr_raw", t["hr"]), "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"], "p": t["p"],
                "e_value_point": t["e_value_point"], "e_value_ci": t["e_value_ci"],
            })
    mv_hrs = [x["hr"] for x in mv_specs]
    print(f"\n[Multiverse 28-Spec] Computed {len(mv_specs)}/28 specifications: median aHR = {np.median(mv_hrs):.2f} (range {min(mv_hrs):.2f}-{max(mv_hrs):.2f}; {sum(1 for x in mv_specs if x['hr'] > 1.0)}/{len(mv_specs)} > 1.0)")

    # =========================================================================
    # 10. EXPORT CLEAN MODELING TABLES FOR INDEPENDENT R 4.5.3 CROSS-VERIFICATION
    # =========================================================================
    m50_glmm = m50_pt[(m50_pt["is_hypermut"] == 0) & (m50_pt["is_met"].isin([0, 1]))].copy()
    m50_glmm["is_met_int"] = m50_glmm["is_met"].astype(int)
    m50_glmm["tmb_log"] = np.log1p(m50_glmm["tmb"].fillna(m50_glmm["tmb"].median()).clip(lower=0))
    m50_glmm["pur_clean"] = m50_glmm["purity"].fillna(m50_glmm["purity"].median())
    m50_glmm["age_clean"] = m50_glmm["age"].fillna(m50_glmm["age"].median())
    m50_glmm[["PATIENT_ID", "lineage", "any_driver", "is_met_int", "tmb_log", "pur_clean", "age_clean", "is_male", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "mod_WGD"]].to_csv(R_IN_DIR / "msk50k_met_glmm.csv", index=False)

    ori_glmm = ori_pt[(ori_pt["is_hypermut"] == 0) & (ori_pt["is_met"].isin([0, 1]))].copy()
    ori_glmm["is_met_int"] = ori_glmm["is_met"].astype(int)
    ori_glmm["tmb_log"] = np.log1p(ori_glmm["tmb"].fillna(ori_glmm["tmb"].median()).clip(lower=0))
    ori_glmm["pur_clean"] = ori_glmm["purity"].fillna(ori_glmm["purity"].median())
    ori_glmm["age_clean"] = ori_glmm["age"].fillna(ori_glmm["age"].median())
    ori_glmm[["PATIENT_ID", "lineage", "any_driver", "is_met_int", "tmb_log", "pur_clean", "age_clean", "is_male", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2"]].to_csv(R_IN_DIR / "origimed_met_glmm.csv", index=False)

    surv_drv["is_confirmed_mss"] = ((surv_drv["MSI_TYPE"].astype(str) == "Stable") & surv_drv["tmb"].notna() & (surv_drv["tmb"] < 20.0)).astype(int)
    surv_drv[["PATIENT_ID", "lineage", "primary_driver", "tx_user_type", "tgt_start_day", "entry_mo", "exit_diag_mo", "os_mo", "os_ev", "is_male", "is_met_clean", "is_smoker", "age_at_dx_m50", "is_confirmed_mss", "mod_TP53", "mod_STK11", "mod_KEAP1", "mod_CDKN2A", "mod_MDM2", "mod_WGD", "mod_1", "mod_2p", "mod6_1", "mod6_2p"]].to_csv(R_IN_DIR / "msk_chord_drv_surv.csv", index=False)
    tgt_coh[["PATIENT_ID", "lineage", "primary_driver", "tx_user_type", "tgt_dur_mo", "ttd_event", "fc30_dur_mo", "fc30_event", "fc60_dur_mo", "fc60_event", "fc90_dur_mo", "fc90_event", "mod_tier_5", "mod_1", "mod_2p", "is_male", "is_met_clean"]].to_csv(R_IN_DIR / "msk_chord_tgt_ttd.csv", index=False)
    # Export competing-risks table for metastatic initiators (n=371): 0=censored, 1=discontinued alive, 2=death on tx/within 30.4d
    nu_met_cr = nu_met_sub.copy()
    nu_met_cr["cr_status"] = np.where(
        nu_met_cr["fc60_event"] == 0, 0,
        np.where((nu_met_cr["os_ev"] == 1) & ((nu_met_cr["last_fu_day"] - nu_met_cr["fc60_stop_day"]) <= 30.4375), 2, 1),
    ).astype(int)
    nu_met_cr[["PATIENT_ID", "lineage", "primary_driver", "fc60_dur_mo", "fc60_event", "cr_status", "mod_tier_5", "mod_1", "mod_2p", "is_male"]].to_csv(R_IN_DIR / "msk_chord_met_nu_cr.csv", index=False)
    tv_df.to_csv(R_IN_DIR / "msk_chord_tv_tgt.csv", index=False)
    pw_df.to_csv(R_IN_DIR / "msk_chord_piecewise_ph.csv", index=False)
    kras_braf_tv_df.to_csv(R_IN_DIR / "msk_chord_kras_braf_newuser.csv", index=False)
    paired_export_cols = (
        ["PATIENT_ID", "CANCER_TYPE", "lineage", "SAMPLE_ID_prim", "SAMPLE_ID_met", "GENE_PANEL_prim", "GENE_PANEL_met",
         "is_strict_unique_1to1", "is_same_panel", "is_modern_panel_both", "both_facets_pass", "both_msi_confirmed_stable", "is_met_sv_callable_both",
         "any_driver_prim", "any_driver_met"]
        + [f"mod_{m}_prim" for m in MODIFIERS] + [f"mod_{m}_met" for m in MODIFIERS]
        + [f"drv_{d}_prim" for d in DRIVERS] + [f"drv_{d}_met" for d in DRIVERS]
    )
    paired_df[paired_export_cols].to_csv(R_IN_DIR / "msk50k_paired_1to1.csv", index=False)
    surv_drv_rm[surv_drv_rm["mod_tier_5"].isin(["0_WT", "2plus_Mod"])][["PATIENT_ID", "lineage", "primary_driver", "time_mo", "event", "mod_2p", "is_male", "is_met_clean"]].to_csv(R_IN_DIR / "msk_chord_rmst_mod2.csv", index=False)

    ext_r = ext_pool_df[(ext_pool_df["is_hypermut"] == 0) & (ext_pool_df["any_driver"] == 1) & ext_pool_df["os_mo"].notna() & (ext_pool_df["os_mo"] > 0.05) & ext_pool_df["os_ev"].notna()].copy()
    ext_r["age"] = ext_r["age"].fillna(ext_r["age"].median())
    ext_r["mod_1"] = (ext_r["mod_count_5"] == 1).astype(int)
    ext_r["mod_2p"] = (ext_r["mod_count_5"] >= 2).astype(int)
    ext_r["risk_lp"] = sum(frozen_betas[m] * ext_r[f"mod_{m}"].astype(float) for m in MOD_GENE_5)
    ev_lin_r = ext_r.groupby("lineage")["os_ev"].sum()
    ext_r["lineage_clean"] = np.where(ext_r["lineage"].isin(ev_lin_r[ev_lin_r >= 5].index), ext_r["lineage"], "Other Solid")
    ext_r[["PATIENT_ID", "COHORT", "lineage", "lineage_clean", "primary_driver", "os_mo", "os_ev", "age", "is_male", "mod_1", "mod_2p", "risk_lp"]].to_csv(R_IN_DIR / "ext_nonmsk_drv_os.csv", index=False)

    # Lock python_requirements.lock
    freeze_out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (RES_DIR / "python_requirements.lock").write_text(freeze_out, encoding="utf-8")
    (VER_DIR / "python_requirements.lock").write_text(freeze_out, encoding="utf-8")

    master = {
        "study_id": "PanCancer_Actionable_Driver_CoMutation_v51",
        "inventory": {
            "msk50k_patients": int(len(m50_pt)),
            "msk50k_samples": int(len(m50_s)),
            "msk50k_paired_pm_patients_all": int(len(set(m50_s.loc[m50_s["is_met"] == 0, "PATIENT_ID"]).intersection(set(m50_s.loc[m50_s["is_met"] == 1, "PATIENT_ID"])))),
            "msk50k_paired_pm_patients_mss_any_lineage": int(len(all_pm_mss_pts)),
            "msk50k_paired_pm_discordant_lineage_excluded": int(n_discordant_lineage_excluded),
            "msk50k_paired_pm_patients_mss": int(paired_all_res["n_pairs"]),
            "msk50k_paired_pm_strict_unique_1to1": int(paired_strict_uniq_res["n_pairs"]),
            "msk50k_paired_pm_same_panel": int(paired_same_panel_res["n_pairs"]),
            "msk50k_paired_pm_modern_panel": int(paired_modern_panel_res["n_pairs"]),
            "msk50k_paired_pm_facets_pass": int(paired_facets_pass_res["n_pairs"]),
            "msk50k_paired_pm_msi_confirmed_stable": int(paired_msi_conf_res["n_pairs"]),
            "msk50k_paired_pm_prim_driver_mss": int(paired_prim_drv_res["n_pairs"]),
            "msk50k_paired_pm_met_driver_mss": int(paired_met_drv_res["n_pairs"]),
            "msk_chord_patients": int(len(mch_pt)),
            "msk_chord_samples": int(len(mch_s)),
            "msk_chord_post_baseline_specimens_excluded": int(n_mch_post_baseline_specimens),
            "msk_chord_future_specimens_admitted": int((surv_drv["SPECIMEN_START_DATE"] > 0).sum()),
            "met_ex14_grch37_window": "chr7:116411855-116412060 (NM_000245 aa 963-1010)",
            "msk_overlap_patients": int(len(msk_overlap_pts)),
            "msk_overlap_pct_of_chord": round(100.0 * len(msk_overlap_pts) / len(mch_pt), 1),
            "msk_unique_union_patients": int(len(msk_union_pts)),
            "non_msk_8cohorts_patients": int(non_msk_total),
            "pcawg_tcga_us_overlap": int(pcawg_tcga_overlap),
            "total_dedup_patients_10cohorts": int(total_dedup_10),
            "total_dedup_strict_non_tcga_pcawg": int(total_dedup_strict),
            "origimed_tumor_purtity_nonnull": int(ori_pt["TUMOR_PURTITY"].notna().sum()),
            "tcga_absolute_wgd_matched": int(tcga_pt["mod_WGD"].notna().sum()),
        },
        "panel_callability_audit": panel_callability,
        "cohort_summaries": cohort_summaries,
        "cooccurrence_3continent": cooccur,
        "specificity_checks": {
            "mdm2_tp53_mutual_exclusivity_all_msk50k": mdm2_tp53_all,
            "mdm2_tp53_mutual_exclusivity_driver_msk50k": mdm2_tp53_drv,
            "stk11_keap1_synergy_kras_g12c_msk50k": stk_keap_kras,
            "mdm2_in_tp53wt_driver_cox_lt": cox_mdm2_tp53wt,
        },
        "east_asian_vs_western": ea_vs_west,
        "east_asian_vs_western_nsclc": ea_vs_west_nsclc,
        "msk50k_lex_dedup_sensitivity": msk50k_lex_dedup_sens,
        "primary_vs_metastasis": {
            "msk50k_all_mss": met_msk50k_all,
            "msk50k_driver_mss": met_msk50k_drv,
            "origimed_all_mss": met_origimed_all,
            "origimed_driver_mss": met_origimed_drv,
            "driver_x_modifier_volcano": met_by_driver_mod,
            "paired_1to1_callable_all_mss": paired_all_res,
            "paired_1to1_strict_unique": paired_strict_uniq_res,
            "paired_1to1_same_panel": paired_same_panel_res,
            "paired_1to1_modern_panel": paired_modern_panel_res,
            "paired_1to1_facets_pass": paired_facets_pass_res,
            "paired_1to1_msi_confirmed_stable": paired_msi_conf_res,
            "paired_1to1_prim_driver_pos": paired_prim_drv_res,
            "paired_1to1_met_driver_pos": paired_met_drv_res,
        },
        "msk_chord_survival": {
            "cox_5mod_diag_lt": cox_5mod_lt,
            "cox_5mod_seq_t0": cox_5mod_seq,
            "cox_6mod_wgd_diag_lt": cox_6mod_lt,
            "cox_6mod_wgd_seq_t0": cox_6mod_seq,
            "cox_tier5_diag_lt": cox_tier5_lt,
            "cox_tier5_seq_t0": cox_tier5_seq,
            "cox_tier6_wgd_diag_lt": cox_tier6_lt,
            "cox_nsclc_smoking_adj": cox_nsclc_smk,
            "cox_nsclc_tier_smoking_adj": cox_nsclc_tier_smk,
            "cox_non_nsclc_tier": cox_non_nsclc,
            "cox_non_nsclc_5mod": cox_non_nsclc_5m,
            "driver_x_modifier_matrix": driver_x_mod_matrix,
            "matched_targeted_ttd": tgt_ttd_summary,
            "targeted_tx_tv_interaction": tx_int_res,
            "rmst_mod2_vs_0_36m": rmst_mod2_vs_0_36,
            "rmst_mod1_vs_0_36m": rmst_mod1_vs_0_36,
            "rmst_mod2_vs_0_24m": rmst_mod2_vs_0_24,
        },
        "negative_controls": neg_ctrl,
        "frozen_msk_betas": frozen_betas,
        "external_non_msk_validation": ext_val,
        "clinical_utility": {"msk_chord": cu_msk, "non_msk_external": cu_ext, "non_msk_external_no_driver": cu_ext_nodrv},
        "multiverse_28": mv_specs,
    }

    out_json = RES_DIR / "master_results.json"
    out_json.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} ({out_json.stat().st_size / 1e3:.1f} KB) + 7 R cross-verification CSVs!")


if __name__ == "__main__":
    main()
