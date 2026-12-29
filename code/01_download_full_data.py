#!/usr/bin/env python3
"""
Stage 1 Official Real Public Data Downloader for Pan-Cancer Actionable Driver Study (PanCancer):
Co-Mutation Modifiers (TP53, STK11, KEAP1, CDKN2A, MDM2, and WGD) of Actionable
Oncogenic Drivers (KRAS G12C, BRAF V600E, ERBB2, MET, FGFR2/3, RET, and ALK)
Across Primary-to-Metastatic Progression.

Downloads 100% REAL open public data from official endpoints (zero simulation,
zero private data; zero MSK-on-MSK external validation):
  Primary Discovery + Paired Clinical-Outcome Layer (patient-deduplicated MSK):
    1. msk_chord_2024 (cBioPortal REST + DataHub timelines): 24,950 patients,
       mutations, discrete CNA, structural variants/fusions, clinical patient/sample,
       plus longitudinal treatment, diagnosis, specimen, prior_meds & progression
       timelines for strict left-truncated & time-varying survival / targeted-Tx TTD.
    2. msk_impact_50k_2026 (cBioPortal REST): 48,179 patients / 54,331 samples,
       mutations, discrete CNA, structural variants/fusions, clinical patient/sample
       incl. FACETS_WGD, FACETS_PLOIDY, FACETS_PURITY, SAMPLE_TYPE, ANCESTRY_LABEL,
       TMB_SCORE, MSI_TYPE, OS_MONTHS, and same-patient paired Primary-Metastatic
       longitudinal biopsies.
  100% Non-MSK Independent External Validation Cohorts (8 non-MSK sources across
  North America, Europe/Global, Canada, and East Asia):
    3. pan_origimed_2020 (China East Asian, N=10,194): mutations, CNA, SVs,
       clinical incl. SAMPLE_TYPE, TUMOR_PURTITY, SMOKE STATUS, AJCC stage
       (strictly excluded from OS and MSI).
    4. 32 TCGA PanCanAtlas 2018 studies (*_tcga_pan_can_atlas_2018, N~10,967):
       mutations, discrete GISTIC CNA, structural variants/fusions, clinical +
       UCSC Xena official Liu et al. CDR survival (Survival_SupplementalTable_S1_20171025_xena_sp) +
       NCI GDC official PanCanAtlas ABSOLUTE purity/ploidy/WGD table
       (TCGA_mastercalls.abs_tables_JSedit.fixed.txt, UUID 4f277128-f793-4354-a13d-30cc7fe9f6b5).
    5. pancan_pcawg_2020 (ICGC/TCGA WGS, N=2,583; ICGC non-TCGA sensitivity):
       mutations, CNA, clinical incl. explicit WGS WGD, PLOIDY, PURITY, smoking, OS.
    6. pog570_bcgsc_2020 (Canada BCGSC metastatic WGS, N=570): mutations, GISTIC,
       SVs, clinical incl. OS & treatment category.
    7. metastatic_solid_tumors_mich_2017 (UMich Met500 metastatic WES, N=500):
       mutations, SVs, clinical incl. FGA, prior therapy, biopsy site.
    8. luad_oncosg_2020 (Singapore East Asian LUAD, N=305): mutations, GISTIC,
       SVs, clinical incl. smoking status, pack-years, TKI treatment, OS.
    9. coadread_dfci_2016 (DFCI CRC, N=619): mutations, clinical incl. MSI, stage, purity.
   10. mel_dfci_2019 (DFCI Melanoma, N=144): mutations, GISTIC, clinical incl.
       PLOIDY, PURITY, PRIOR/POST_MAPK_TX, PFS, OS.

Locks SHA256SUMS.txt + _WORK/06_verification/raw_data_sha256.json (1:1 synced).
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
VER_DIR = BASE_DIR / "_WORK/06_verification"
RES_DIR = BASE_DIR / "_WORK/03_results"
for d in (RAW_DIR, VER_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

DATAHUB_MEDIA = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public"
DATAHUB_RAW = "https://raw.githubusercontent.com/cBioPortal/datahub/master/public"
CBIO_API = "https://www.cbioportal.org/api"

S = requests.Session()
S.headers.update({"User-Agent": "PanCancer-DriverModifiers-DataDownloader/1.0"})

DRIVER_GENES = ["KRAS", "BRAF", "ERBB2", "MET", "FGFR2", "FGFR3", "RET", "ALK"]
MODIFIER_GENES = ["TP53", "STK11", "KEAP1", "CDKN2A", "MDM2"]
GUARD_GENES = ["POLE", "POLD1"]
NEGCTRL_PANEL = ["PTPRD", "PTPRT", "GRIN2A"]
NEGCTRL_WES = ["TTN", "MUC16"]
ALL_GENES = DRIVER_GENES + MODIFIER_GENES + GUARD_GENES + NEGCTRL_PANEL + NEGCTRL_WES

TCGA_32 = [
    "acc_tcga_pan_can_atlas_2018", "blca_tcga_pan_can_atlas_2018", "brca_tcga_pan_can_atlas_2018",
    "cesc_tcga_pan_can_atlas_2018", "chol_tcga_pan_can_atlas_2018", "coadread_tcga_pan_can_atlas_2018",
    "dlbc_tcga_pan_can_atlas_2018", "esca_tcga_pan_can_atlas_2018", "gbm_tcga_pan_can_atlas_2018",
    "hnsc_tcga_pan_can_atlas_2018", "kich_tcga_pan_can_atlas_2018", "kirc_tcga_pan_can_atlas_2018",
    "kirp_tcga_pan_can_atlas_2018", "laml_tcga_pan_can_atlas_2018", "lgg_tcga_pan_can_atlas_2018",
    "lihc_tcga_pan_can_atlas_2018", "luad_tcga_pan_can_atlas_2018", "lusc_tcga_pan_can_atlas_2018",
    "meso_tcga_pan_can_atlas_2018", "ov_tcga_pan_can_atlas_2018", "paad_tcga_pan_can_atlas_2018",
    "pcpg_tcga_pan_can_atlas_2018", "prad_tcga_pan_can_atlas_2018", "sarc_tcga_pan_can_atlas_2018",
    "skcm_tcga_pan_can_atlas_2018", "stad_tcga_pan_can_atlas_2018", "tgct_tcga_pan_can_atlas_2018",
    "thca_tcga_pan_can_atlas_2018", "thym_tcga_pan_can_atlas_2018", "ucec_tcga_pan_can_atlas_2018",
    "ucs_tcga_pan_can_atlas_2018", "uvm_tcga_pan_can_atlas_2018",
]


def get_with_retry(url: str, retries: int = 5, timeout: int = 120, stream: bool = False) -> requests.Response:
    for att in range(retries):
        try:
            r = S.get(url, timeout=timeout, stream=stream)
            if r.status_code == 200:
                if not stream:
                    head = r.content[:200].lstrip().lower()
                    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
                        raise RuntimeError(f"HTML returned for {url}")
                return r
            if r.status_code == 404:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (att + 1))
                continue
            r.raise_for_status()
        except Exception:
            if att == retries - 1:
                raise
            time.sleep(2.0 * (att + 1))
    raise RuntimeError(f"Failed GET {url}")


def post_with_retry(url: str, payload: dict | list, retries: int = 5, timeout: int = 180) -> requests.Response:
    for att in range(retries):
        try:
            r = S.post(url, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (att + 1))
                continue
            r.raise_for_status()
        except Exception:
            if att == retries - 1:
                raise
            time.sleep(2.0 * (att + 1))
    raise RuntimeError(f"Failed POST {url}")


def fetch_entrez_map(genes: list[str]) -> dict[str, int]:
    r = post_with_retry(f"{CBIO_API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", genes)
    out = {g["hugoGeneSymbol"]: int(g["entrezGeneId"]) for g in r.json()}
    missing = [g for g in genes if g not in out]
    if missing:
        raise RuntimeError(f"Missing Entrez IDs for: {missing}")
    return out


def fetch_clinical_rest(study_id: str, clin_type: str, out_path: Path) -> int:
    """Fetch PATIENT or SAMPLE clinical data from cBioPortal REST API as wide TSV."""
    if out_path.exists() and out_path.stat().st_size > 100:
        df = pd.read_csv(out_path, sep="\t", nrows=5)
        if len(df.columns) > 1:
            return sum(1 for _ in open(out_path, "rb")) - 1
    url = f"{CBIO_API}/studies/{study_id}/clinical-data?clinicalDataType={clin_type}&projection=SUMMARY&pageSize=10000000"
    r = get_with_retry(url, timeout=180)
    rows = r.json()
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return 0
    id_col = "patientId" if clin_type == "PATIENT" else "sampleId"
    recs: dict[str, dict[str, str]] = {}
    for item in rows:
        key = item[id_col]
        d = recs.setdefault(key, {id_col: key})
        if clin_type == "SAMPLE" and "patientId" in item:
            d["patientId"] = item["patientId"]
        d[item["clinicalAttributeId"]] = item["value"]
    df = pd.DataFrame(list(recs.values()))
    # Rename id_col to standard PATIENT_ID / SAMPLE_ID
    ren = {"patientId": "PATIENT_ID", "sampleId": "SAMPLE_ID"}
    df = df.rename(columns=ren)
    cols = [c for c in ["PATIENT_ID", "SAMPLE_ID"] if c in df.columns] + [
        c for c in sorted(df.columns) if c not in ("PATIENT_ID", "SAMPLE_ID")
    ]
    df = df[cols]
    df.to_csv(out_path, sep="\t", index=False)
    return len(df)


def fetch_mutations_rest(
    study_id: str,
    profile_id: str,
    sample_list_id: str,
    entrez_ids: list[int],
    entrez_to_hugo: dict[int, str],
    out_path: Path,
) -> int:
    if out_path.exists() and out_path.stat().st_size > 50:
        return sum(1 for _ in open(out_path, "rb")) - 1
    # Chunk entrez_ids to avoid huge single responses on large WES studies
    all_rows = []
    for i in range(0, len(entrez_ids), 8):
        chunk = entrez_ids[i : i + 8]
        r = post_with_retry(
            f"{CBIO_API}/molecular-profiles/{profile_id}/mutations/fetch?projection=DETAILED",
            {"entrezGeneIds": chunk, "sampleListId": sample_list_id},
            timeout=180,
        )
        for m in r.json():
            eid = m.get("entrezGeneId")
            all_rows.append(
                {
                    "STUDY_ID": study_id,
                    "PATIENT_ID": m.get("patientId", ""),
                    "SAMPLE_ID": m.get("sampleId", ""),
                    "HUGO_SYMBOL": entrez_to_hugo.get(eid, m.get("gene", {}).get("hugoGeneSymbol", "")),
                    "ENTREZ_GENE_ID": eid,
                    "PROTEIN_CHANGE": m.get("proteinChange", ""),
                    "MUTATION_TYPE": m.get("mutationType", ""),
                    "MUTATION_STATUS": m.get("mutationStatus", ""),
                    "CHR": m.get("chr", ""),
                    "START_POS": m.get("startPosition", ""),
                    "END_POS": m.get("endPosition", ""),
                    "REF_ALLELE": m.get("referenceAllele", ""),
                    "VAR_ALLELE": m.get("variantAllele", ""),
                    "TUMOR_ALT_COUNT": m.get("tumorAltCount", ""),
                    "TUMOR_REF_COUNT": m.get("tumorRefCount", ""),
                    "NORMAL_ALT_COUNT": m.get("normalAltCount", ""),
                    "NORMAL_REF_COUNT": m.get("normalRefCount", ""),
                    "PROTEIN_POS_START": m.get("proteinPosStart", ""),
                    "PROTEIN_POS_END": m.get("proteinPosEnd", ""),
                    "VARIANT_TYPE": m.get("variantType", ""),
                }
            )
        time.sleep(0.15)
    df = pd.DataFrame(all_rows)
    if df.empty:
        df = pd.DataFrame(
            columns=[
                "STUDY_ID", "PATIENT_ID", "SAMPLE_ID", "HUGO_SYMBOL", "ENTREZ_GENE_ID",
                "PROTEIN_CHANGE", "MUTATION_TYPE", "MUTATION_STATUS", "CHR",
                "START_POS", "END_POS", "REF_ALLELE", "VAR_ALLELE",
                "TUMOR_ALT_COUNT", "TUMOR_REF_COUNT", "NORMAL_ALT_COUNT", "NORMAL_REF_COUNT",
                "PROTEIN_POS_START", "PROTEIN_POS_END", "VARIANT_TYPE",
            ]
        )
    df.to_csv(out_path, sep="\t", index=False)
    return len(df)


def fetch_cna_rest(
    study_id: str,
    profile_id: str,
    sample_list_id: str,
    entrez_ids: list[int],
    entrez_to_hugo: dict[int, str],
    out_path: Path,
) -> int:
    if out_path.exists() and out_path.stat().st_size > 50:
        return sum(1 for _ in open(out_path, "rb")) - 1
    r = post_with_retry(
        f"{CBIO_API}/molecular-profiles/{profile_id}/discrete-copy-number/fetch",
        {"entrezGeneIds": entrez_ids, "sampleListId": sample_list_id},
        timeout=180,
    )
    rows = []
    for item in r.json():
        eid = item.get("entrezGeneId")
        rows.append(
            {
                "STUDY_ID": study_id,
                "PATIENT_ID": item.get("patientId", ""),
                "SAMPLE_ID": item.get("sampleId", ""),
                "HUGO_SYMBOL": entrez_to_hugo.get(eid, ""),
                "ENTREZ_GENE_ID": eid,
                "ALTERATION": item.get("alteration", ""),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["STUDY_ID", "PATIENT_ID", "SAMPLE_ID", "HUGO_SYMBOL", "ENTREZ_GENE_ID", "ALTERATION"])
    df.to_csv(out_path, sep="\t", index=False)
    return len(df)


def fetch_sv_rest(
    study_id: str,
    profile_id: str,
    entrez_ids: list[int],
    out_path: Path,
) -> int:
    if out_path.exists() and out_path.stat().st_size > 50:
        return sum(1 for _ in open(out_path, "rb")) - 1
    r = post_with_retry(
        f"{CBIO_API}/structural-variant/fetch",
        {"molecularProfileIds": [profile_id], "entrezGeneIds": entrez_ids},
        timeout=180,
    )
    rows = []
    for item in r.json():
        rows.append(
            {
                "STUDY_ID": study_id,
                "PATIENT_ID": item.get("patientId", ""),
                "SAMPLE_ID": item.get("sampleId", ""),
                "SITE1_HUGO": item.get("site1HugoSymbol", ""),
                "SITE2_HUGO": item.get("site2HugoSymbol", ""),
                "SITE1_DESC": item.get("site1Description", ""),
                "SITE2_DESC": item.get("site2Description", ""),
                "EVENT_INFO": item.get("eventInfo", ""),
                "VARIANT_CLASS": item.get("variantClass", ""),
                "CONNECTION_TYPE": item.get("connectionType", ""),
                "SV_STATUS": item.get("svStatus", ""),
                "DNA_SUPPORT": item.get("dnaSupport", ""),
                "RNA_SUPPORT": item.get("rnaSupport", ""),
                "ANNOTATION": item.get("annotation", ""),
                "SITE1_REGION_NUM": item.get("site1RegionNumber", ""),
                "SITE2_REGION_NUM": item.get("site2RegionNumber", ""),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(
            columns=[
                "STUDY_ID", "PATIENT_ID", "SAMPLE_ID", "SITE1_HUGO", "SITE2_HUGO",
                "SITE1_DESC", "SITE2_DESC", "EVENT_INFO", "VARIANT_CLASS",
                "CONNECTION_TYPE", "SV_STATUS", "DNA_SUPPORT", "RNA_SUPPORT",
                "ANNOTATION", "SITE1_REGION_NUM", "SITE2_REGION_NUM",
            ]
        )
    df.to_csv(out_path, sep="\t", index=False)
    return len(df)


def download_datahub_file(study_id: str, filename: str, out_path: Path) -> bool:
    if out_path.exists() and out_path.stat().st_size > 100:
        return True
    for host in (DATAHUB_MEDIA, DATAHUB_RAW):
        url = f"{host}/{study_id}/{filename}"
        r = get_with_retry(url, timeout=180)
        if r.status_code == 200 and not r.content[:60].startswith(b"version https://git-lfs"):
            out_path.write_bytes(r.content)
            return True
    return False


def download_direct_url(url: str, out_path: Path) -> int:
    if out_path.exists() and out_path.stat().st_size > 100:
        return out_path.stat().st_size
    r = get_with_retry(url, timeout=240)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} for {url}")
    out_path.write_bytes(r.content)
    return len(r.content)


def get_study_profiles(study_id: str) -> dict[str, str]:
    r = get_with_retry(f"{CBIO_API}/studies/{study_id}/molecular-profiles", timeout=60)
    out = {}
    for m in r.json():
        atype = m.get("molecularAlterationType", "")
        dtype = m.get("datatype", "")
        pid = m["molecularProfileId"]
        if atype == "MUTATION_EXTENDED":
            out["mut"] = pid
        elif atype == "COPY_NUMBER_ALTERATION" and dtype == "DISCRETE":
            out["cna"] = pid
        elif atype == "STRUCTURAL_VARIANT":
            out["sv"] = pid
    return out


def main() -> None:
    t0 = time.time()
    print("=== Pan-Cancer Actionable Driver Study (PanCancer) Official Public Data Downloader ===")
    entrez_map = fetch_entrez_map(ALL_GENES)
    entrez_to_hugo = {v: k for k, v in entrez_map.items()}
    all_eids = [entrez_map[g] for g in ALL_GENES]
    # For targeted panels (MSK/OrigiMed), TTN/MUC16 aren't sequenced, but passing all_eids is harmless & uniform
    cna_genes = ["ERBB2", "MET", "FGFR2", "FGFR3", "CDKN2A", "MDM2", "KRAS", "BRAF", "RET", "ALK", "TP53", "STK11", "KEAP1"]
    cna_eids = [entrez_map[g] for g in cna_genes]
    sv_genes = ["ALK", "RET", "FGFR2", "FGFR3", "MET", "ERBB2", "BRAF", "KRAS", "CDKN2A", "TP53", "STK11", "KEAP1"]
    sv_eids = [entrez_map[g] for g in sv_genes]

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "entrez_map": entrez_map,
        "cohorts": {},
    }

    # 1. Non-TCGA 9 studies (2 MSK primary + 7 non-MSK external)
    non_tcga_studies = [
        ("msk_chord_2024", "Primary Discovery (MSK EHR-Genomic)"),
        ("msk_impact_50k_2026", "Primary Pan-Cancer Atlas (MSK-50K)"),
        ("pan_origimed_2020", "External Non-MSK #1 (China OrigiMed)"),
        ("pancan_pcawg_2020", "External Non-MSK #2b (PCAWG WGS)"),
        ("pog570_bcgsc_2020", "External Non-MSK #3a (Canada POG570 WGS)"),
        ("metastatic_solid_tumors_mich_2017", "External Non-MSK #3b (UMich Met500 WES)"),
        ("luad_oncosg_2020", "External Non-MSK #3c (Singapore OncoSG LUAD)"),
        ("coadread_dfci_2016", "External Non-MSK #3d (DFCI CRC)"),
        ("mel_dfci_2019", "External Non-MSK #3e (DFCI Melanoma)"),
    ]

    for study_id, role in non_tcga_studies:
        st_dir = RAW_DIR / study_id
        st_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{study_id}] {role}")
        profs = get_study_profiles(study_id)
        n_pat = fetch_clinical_rest(study_id, "PATIENT", st_dir / "clinical_patient.tsv")
        n_smp = fetch_clinical_rest(study_id, "SAMPLE", st_dir / "clinical_sample.tsv")
        sl = f"{study_id}_all"
        n_mut = fetch_mutations_rest(study_id, profs["mut"], sl, all_eids, entrez_to_hugo, st_dir / "mutations_20g.tsv") if "mut" in profs else 0
        n_cna = fetch_cna_rest(study_id, profs["cna"], sl, cna_eids, entrez_to_hugo, st_dir / "cna_13g.tsv") if "cna" in profs else 0
        n_sv = fetch_sv_rest(study_id, profs["sv"], sv_eids, st_dir / "sv_12g.tsv") if "sv" in profs else 0
        print(f"  patients={n_pat}, samples={n_smp}, mut_rows={n_mut}, cna_rows={n_cna}, sv_rows={n_sv}")
        manifest["cohorts"][study_id] = {
            "role": role,
            "profiles": profs,
            "patients": n_pat,
            "samples": n_smp,
            "mut_rows": n_mut,
            "cna_rows": n_cna,
            "sv_rows": n_sv,
        }
        time.sleep(0.2)

    # 2. MSK-CHORD longitudinal EHR timelines (treatment, diagnosis, specimen, prior_meds, progression)
    print("\n[msk_chord_2024] Downloading longitudinal EHR timelines...")
    tl_dir = RAW_DIR / "msk_chord_2024" / "timelines"
    tl_dir.mkdir(parents=True, exist_ok=True)
    tl_files = [
        "data_timeline_treatment.txt",
        "data_timeline_diagnosis.txt",
        "data_timeline_specimen.txt",
        "data_timeline_prior_meds.txt",
        "data_timeline_progression.txt",
    ]
    tl_ok = {}
    for fn in tl_files:
        ok = download_datahub_file("msk_chord_2024", fn, tl_dir / fn)
        sz = (tl_dir / fn).stat().st_size if ok else 0
        print(f"  {fn}: ok={ok} ({sz:,} bytes)")
        tl_ok[fn] = {"ok": ok, "bytes": sz}
    manifest["msk_chord_timelines"] = tl_ok

    # 3. 32 TCGA PanCanAtlas 2018 studies (pooled into clean unified TSVs per modality!)
    print("\n[TCGA PanCanAtlas 2018] Downloading all 32 studies via cBioPortal REST...")
    tcga_dir = RAW_DIR / "tcga_pancan_2018"
    tcga_dir.mkdir(parents=True, exist_ok=True)
    tcga_pat_out = tcga_dir / "tcga32_clinical_patient.tsv"
    tcga_smp_out = tcga_dir / "tcga32_clinical_sample.tsv"
    tcga_mut_out = tcga_dir / "tcga32_mutations_20g.tsv"
    tcga_cna_out = tcga_dir / "tcga32_cna_13g.tsv"
    tcga_sv_out = tcga_dir / "tcga32_sv_12g.tsv"

    if not (tcga_pat_out.exists() and tcga_smp_out.exists() and tcga_mut_out.exists() and tcga_cna_out.exists() and tcga_sv_out.exists()):
        pat_dfs, smp_dfs, mut_dfs, cna_dfs, sv_dfs = [], [], [], [], []
        tmp_dir = tcga_dir / "_per_study_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for st in TCGA_32:
            abbr = st.split("_")[0].upper()
            profs = get_study_profiles(st)
            sl = f"{st}_all"
            fp = tmp_dir / f"{abbr}_pat.tsv"
            fs = tmp_dir / f"{abbr}_smp.tsv"
            fm = tmp_dir / f"{abbr}_mut.tsv"
            fc = tmp_dir / f"{abbr}_cna.tsv"
            fv = tmp_dir / f"{abbr}_sv.tsv"
            fetch_clinical_rest(st, "PATIENT", fp)
            fetch_clinical_rest(st, "SAMPLE", fs)
            if "mut" in profs:
                fetch_mutations_rest(st, profs["mut"], sl, all_eids, entrez_to_hugo, fm)
            if "cna" in profs:
                fetch_cna_rest(st, profs["cna"], sl, cna_eids, entrez_to_hugo, fc)
            if "sv" in profs:
                fetch_sv_rest(st, profs["sv"], sv_eids, fv)
            for lst, fpath in [(pat_dfs, fp), (smp_dfs, fs), (mut_dfs, fm), (cna_dfs, fc), (sv_dfs, fv)]:
                if fpath.exists() and fpath.stat().st_size > 10:
                    df = pd.read_csv(fpath, sep="\t", dtype=str)
                    if not df.empty:
                        df["TCGA_STUDY"] = abbr
                        lst.append(df)
            print(f"  {abbr} done", end=" ", flush=True)
            time.sleep(0.1)
        print()
        pd.concat(pat_dfs, ignore_index=True).to_csv(tcga_pat_out, sep="\t", index=False)
        pd.concat(smp_dfs, ignore_index=True).to_csv(tcga_smp_out, sep="\t", index=False)
        pd.concat(mut_dfs, ignore_index=True).to_csv(tcga_mut_out, sep="\t", index=False)
        pd.concat(cna_dfs, ignore_index=True).to_csv(tcga_cna_out, sep="\t", index=False)
        pd.concat(sv_dfs, ignore_index=True).to_csv(tcga_sv_out, sep="\t", index=False)
        # Clean up temporary per-study staging files so SHA256 covers clean pooled canonical files
        for p in tmp_dir.glob("*.tsv"):
            p.unlink()
        tmp_dir.rmdir()

    n_tp = sum(1 for _ in open(tcga_pat_out, "rb")) - 1
    n_ts = sum(1 for _ in open(tcga_smp_out, "rb")) - 1
    n_tm = sum(1 for _ in open(tcga_mut_out, "rb")) - 1
    n_tc = sum(1 for _ in open(tcga_cna_out, "rb")) - 1
    n_tv = sum(1 for _ in open(tcga_sv_out, "rb")) - 1
    print(f"  TCGA32 pooled: patients={n_tp}, samples={n_ts}, mut={n_tm}, cna={n_tc}, sv={n_tv}")
    manifest["cohorts"]["tcga_pancan_2018"] = {
        "role": "External Non-MSK #2a (32 TCGA PanCanAtlas Primary Studies)",
        "patients": n_tp, "samples": n_ts, "mut_rows": n_tm, "cna_rows": n_tc, "sv_rows": n_tv,
    }

    # 4. Official TCGA PanCanAtlas CDR Survival (UCSC Xena) + NCI GDC Official ABSOLUTE WGD/Ploidy/Purity
    print("\n[TCGA Official Supplements] Downloading Xena CDR Survival & NCI GDC ABSOLUTE WGD...")
    xena_cdr_url = "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp"
    gdc_abs_url = "https://api.gdc.cancer.gov/data/4f277128-f793-4354-a13d-30cc7fe9f6b5"
    sz_cdr = download_direct_url(xena_cdr_url, tcga_dir / "TCGA_CDR_Survival_S1_20171025.tsv")
    sz_abs = download_direct_url(gdc_abs_url, tcga_dir / "TCGA_ABSOLUTE_WGD_mastercalls.tsv")
    print(f"  TCGA_CDR_Survival_S1_20171025.tsv: {sz_cdr:,} bytes")
    print(f"  TCGA_ABSOLUTE_WGD_mastercalls.tsv: {sz_abs:,} bytes")
    manifest["tcga_supplements"] = {
        "cdr_survival_url": xena_cdr_url, "cdr_bytes": sz_cdr,
        "absolute_wgd_url": gdc_abs_url, "absolute_wgd_bytes": sz_abs,
    }

    # Save download manifest
    (RAW_DIR / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 5. Lock SHA-256 checksums across ALL files in _WORK/01_raw_data (1:1 synced!)
    sha_records = {}
    lines = []
    total_bytes = 0
    for fpath in sorted(RAW_DIR.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.name in ("SHA256SUMS.txt", ".DS_Store"):
            continue
        rel = fpath.relative_to(RAW_DIR).as_posix()
        h = hashlib.sha256()
        with open(fpath, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        digest = h.hexdigest()
        sz = fpath.stat().st_size
        total_bytes += sz
        sha_records[rel] = {"sha256": digest, "bytes": sz}
        lines.append(f"{digest}  {rel}")

    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (VER_DIR / "raw_data_sha256.json").write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "total_files": len(sha_records),
                "total_bytes": total_bytes,
                "files": sha_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Locked {len(sha_records)} real raw data files ({total_bytes / 1e6:.2f} MB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
