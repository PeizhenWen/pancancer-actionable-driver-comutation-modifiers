#!/usr/bin/env Rscript
# Independent R 4.5.3 Dual-Engine Cross-Verification — final:
# 1. Callable-verified same-patient same-lineage 1:1 Primary-vs-Metastasis exact McNemar + 5-mod BH + RD + bidirectional driver concordance
# 2. Mixed-effects GLMMs (MSK-50K & OrigiMed)
# 3. MSK-CHORD left-truncated 5-mod, 6-mod WGD, smoking-adj NSCLC, confirmed MSS, baseline diagnosis-age, AND Prevalent vs Initiator Time-Varying Cox + TTD
# 4. Competing-risks decomposition (Fine-Gray subdistribution hazards via cmprsk::crr + cause-specific Cox) for metastatic initiators (n=371)
# 5. External Non-MSK cohort-stratified & within-lineage calibration + KRAS G12C / BRAF V600E initiator interaction parity

suppressPackageStartupMessages({
  library(survival)
  library(lme4)
  library(cmprsk)
  library(jsonlite)
  library(dplyr)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
script_path <- gsub("~\\+~", " ", script_path)
base_dir <- normalizePath(file.path(dirname(script_path), "..", ".."))
res_dir <- file.path(base_dir, "_WORK", "03_results")
rin_dir <- file.path(res_dir, "r_inputs")
ver_dir <- file.path(base_dir, "_WORK", "06_verification")

sink(file.path(res_dir, "r_session_info.txt"))
print(sessionInfo())
sink()
file.copy(file.path(res_dir, "r_session_info.txt"), file.path(ver_dir, "r_session_info.txt"), overwrite = TRUE)

ext_cox <- function(fit, term) {
  sm <- summary(fit)$coefficients
  ci <- summary(fit)$conf.int
  if (!(term %in% rownames(sm))) return(NULL)
  list(
    hr = round(as.numeric(ci[term, "exp(coef)"]), 4),
    hr_raw = as.numeric(ci[term, "exp(coef)"]),
    ci_lo = round(as.numeric(ci[term, "lower .95"]), 4),
    ci_hi = round(as.numeric(ci[term, "upper .95"]), 4),
    coef = round(as.numeric(sm[term, "coef"]), 5),
    se = round(as.numeric(sm[term, "se(coef)"]), 5),
    p = as.numeric(sm[term, "Pr(>|z|)"])
  )
}

fit_met_glmm <- function(df, mod_col) {
  sub <- df[!is.na(df[[mod_col]]) & !is.na(df$is_met_int) & !is.na(df$tmb_log) & !is.na(df$pur_clean) & !is.na(df$age_clean) & !is.na(df$is_male), ]
  sub$y <- as.integer(sub[[mod_col]])
  ev_by_lin <- tapply(sub$y, sub$lineage, sum)
  keep_lin <- names(ev_by_lin)[ev_by_lin >= 3]
  sub$lin_clean <- factor(ifelse(sub$lineage %in% keep_lin, sub$lineage, "Other Solid"))
  sub$tmb_z <- as.numeric(scale(sub$tmb_log))
  sub$pur_z <- as.numeric(scale(sub$pur_clean))
  sub$age_z <- as.numeric(scale(sub$age_clean))
  fit <- tryCatch(
    glmer(
      y ~ is_met_int + tmb_z + pur_z + age_z + is_male + (1 | lin_clean),
      data = sub, family = binomial(link = "logit"),
      control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
    ),
    error = function(e) {
      glmer(
        y ~ is_met_int + tmb_z + pur_z + age_z + is_male + (1 | lin_clean),
        data = sub, family = binomial(link = "logit"), nAGQ = 0,
        control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
      )
    }
  )
  fe <- summary(fit)$coefficients
  b <- as.numeric(fe["is_met_int", "Estimate"])
  se <- as.numeric(fe["is_met_int", "Std. Error"])
  pv <- as.numeric(fe["is_met_int", "Pr(>|z|)"])
  vc <- as.numeric(VarCorr(fit)$lin_clean[1])
  icc <- vc / (vc + (pi^2 / 3))
  conv_msgs <- fit@optinfo$conv$lme4$messages
  list(
    n = nrow(sub),
    n_lineages = length(unique(sub$lin_clean)),
    or = round(exp(b), 3),
    ci_lo = round(exp(b - 1.959964 * se), 3),
    ci_hi = round(exp(b + 1.959964 * se), 3),
    p = pv,
    icc = round(icc, 4),
    singular = isSingular(fit),
    converged = is.null(conv_msgs)
  )
}

eval_paired_r <- function(pdf) {
  mods <- c("TP53", "STK11", "KEAP1", "CDKN2A", "MDM2", "WGD")
  mods5 <- c("TP53", "STK11", "KEAP1", "CDKN2A", "MDM2")
  res <- list()
  p5 <- numeric(length(mods5))
  names(p5) <- mods5
  for (m in mods) {
    cp <- paste0("mod_", m, "_prim")
    cm <- paste0("mod_", m, "_met")
    sub <- pdf[!is.na(pdf[[cp]]) & !is.na(pdf[[cm]]), ]
    xp <- as.integer(sub[[cp]])
    xm <- as.integer(sub[[cm]])
    n_p <- nrow(sub)
    met_only <- sum(xp == 0 & xm == 1)
    prim_only <- sum(xp == 1 & xm == 0)
    n_disc <- met_only + prim_only
    pv <- if (n_disc > 0) binom.test(met_only, n_disc, p = 0.5, alternative = "two.sided")$p.value else 1.0
    rd_pp_raw <- (met_only - prim_only) / max(1, n_p) * 100.0
    rd_pp <- round(rd_pp_raw, 2)
    res[[m]] <- list(n_eval = n_p, met_only = met_only, prim_only = prim_only, rd_pp = rd_pp, rd_pp_raw = rd_pp_raw, mcnemar_exact_p = pv, bh_q_5mod = NULL)
    if (m %in% mods5) p5[[m]] <- pv
  }
  q5 <- p.adjust(p5, method = "BH")
  for (m in mods5) res[[m]]$bh_q_5mod <- as.numeric(q5[[m]])
  drvs <- c("KRAS_G12C", "BRAF_V600E", "ERBB2", "MET", "FGFR2_3", "RET", "ALK")
  dconc <- list()
  for (d in drvs) {
    cp <- paste0("drv_", d, "_prim")
    cm <- paste0("drv_", d, "_met")
    sp <- pdf[pdf[[cp]] == 1, ]
    sm <- pdf[pdf[[cm]] == 1, ]
    dconc[[d]] <- list(
      prim_pos = nrow(sp),
      met_given_prim_k = sum(sp[[cm]] == 1),
      p_met_given_prim_pct = if (nrow(sp) > 0) round(100.0 * sum(sp[[cm]] == 1) / nrow(sp), 1) else NA,
      p_met_given_prim_pct_raw = if (nrow(sp) > 0) 100.0 * sum(sp[[cm]] == 1) / nrow(sp) else NA,
      met_pos = nrow(sm),
      prim_given_met_k = sum(sm[[cp]] == 1),
      p_prim_given_met_pct = if (nrow(sm) > 0) round(100.0 * sum(sm[[cp]] == 1) / nrow(sm), 1) else NA
    )
  }
  list(n_pairs = nrow(pdf), by_modifier = res, driver_concordance = dconc)
}

cat("[R 1/5] Cross-verifying Callable Same-Lineage 1:1 Primary-vs-Metastasis Paired Analysis...\n")
p11 <- read.csv(file.path(rin_dir, "msk50k_paired_1to1.csv"), stringsAsFactors = FALSE)
paired_all_r <- eval_paired_r(p11)
paired_uniq_r <- eval_paired_r(p11[p11$is_strict_unique_1to1 == 1, ])
paired_samep_r <- eval_paired_r(p11[p11$is_same_panel == 1, ])

cat("[R 2/5] Fitting Mixed-Effects GLMM (tmb_z + pur_z + age_z + is_male + (1 | lineage))...\n")
m50_df <- read.csv(file.path(rin_dir, "msk50k_met_glmm.csv"), stringsAsFactors = FALSE)
m50_drv <- m50_df[m50_df$any_driver == 1, ]
glmm_msk_drv <- list()
for (m in c("TP53", "STK11", "KEAP1", "CDKN2A", "MDM2", "WGD")) {
  glmm_msk_drv[[m]] <- fit_met_glmm(m50_drv, paste0("mod_", m))
}
ori_df <- read.csv(file.path(rin_dir, "origimed_met_glmm.csv"), stringsAsFactors = FALSE)
glmm_ori_all <- list()
for (m in c("TP53", "STK11", "KEAP1", "CDKN2A", "MDM2")) {
  glmm_ori_all[[m]] <- fit_met_glmm(ori_df, paste0("mod_", m))
}

cat("[R 3/5] Cross-verifying MSK-CHORD Left-Truncated OS + Prevalent vs New-User Time-Varying Cox...\n")
drv_df <- read.csv(file.path(rin_dir, "msk_chord_drv_surv.csv"), stringsAsFactors = FALSE)
drv_df$lineage <- factor(drv_df$lineage)
drv_df$primary_driver <- factor(drv_df$primary_driver)

fit_5m_lt <- coxph(Surv(entry_mo, exit_diag_mo, os_ev) ~ mod_TP53 + mod_STK11 + mod_KEAP1 + mod_CDKN2A + mod_MDM2 + is_male + is_met_clean + lineage + primary_driver, data = drv_df)
fit_tier_lt <- coxph(Surv(entry_mo, exit_diag_mo, os_ev) ~ mod_1 + mod_2p + is_male + is_met_clean + lineage + primary_driver, data = drv_df)
fit_tier_seq <- coxph(Surv(os_mo, os_ev) ~ mod_1 + mod_2p + is_male + is_met_clean + lineage + primary_driver, data = drv_df)

drv_wgd <- drv_df[!is.na(drv_df$mod_WGD), ]
fit_6m_lt <- coxph(Surv(entry_mo, exit_diag_mo, os_ev) ~ mod_TP53 + mod_STK11 + mod_KEAP1 + mod_CDKN2A + mod_MDM2 + mod_WGD + is_male + is_met_clean + lineage + primary_driver, data = drv_wgd)

nsclc_df <- drv_df[drv_df$lineage == "NSCLC" & !is.na(drv_df$is_smoker), ]
fit_nsclc_smk <- coxph(Surv(entry_mo, exit_diag_mo, os_ev) ~ mod_1 + mod_2p + is_smoker + is_male + is_met_clean + primary_driver, data = nsclc_df)

agedx_df <- drv_df[!is.na(drv_df$age_at_dx_m50), ]
fit_agedx_lt <- coxph(Surv(entry_mo, exit_diag_mo, os_ev) ~ mod_1 + mod_2p + age_at_dx_m50 + is_male + is_met_clean + lineage + primary_driver, data = agedx_df)

conf_mss_df <- drv_df[!is.na(drv_df$is_confirmed_mss) & drv_df$is_confirmed_mss == 1, ]
fit_conf_mss_lt <- coxph(Surv(entry_mo, exit_diag_mo, os_ev) ~ mod_1 + mod_2p + is_male + is_met_clean + lineage + primary_driver, data = conf_mss_df)

zph_tier <- tryCatch({
  z <- cox.zph(fit_tier_lt)
  list(mod_1_p = as.numeric(z$table["mod_1", "p"]), mod_2p_p = as.numeric(z$table["mod_2p", "p"]), global_p = as.numeric(z$table["GLOBAL", "p"]))
}, error = function(e) list(mod_1_p = NA, mod_2p_p = NA, global_p = NA))

tv_df <- read.csv(file.path(rin_dir, "msk_chord_tv_tgt.csv"), stringsAsFactors = FALSE)
tv_df$lineage <- factor(tv_df$lineage)
tv_df$primary_driver <- factor(tv_df$primary_driver)
fit_tv_lt <- coxph(Surv(tstart_d, tstop_d, event) ~ mod_1 + mod_2p + tx_tv + tx_x_mod1 + tx_x_mod2p + is_male + is_met_clean + lineage + primary_driver, data = tv_df)

# v3.2 Prevalent vs New-User Time-Varying Cox models
fit_tv_5m_pn <- coxph(Surv(tstart_d, tstop_d, event) ~ mod_TP53 + mod_STK11 + mod_KEAP1 + mod_CDKN2A + mod_MDM2 + tx_prev + tx_new + is_male + is_met_clean + lineage + primary_driver, data = tv_df)
fit_tv_tier_pn <- coxph(Surv(tstart_d, tstop_d, event) ~ mod_1 + mod_2p + tx_prev + tx_new + prev_x_mod1 + prev_x_mod2p + new_x_mod1 + new_x_mod2p + is_male + is_met_clean + lineage + primary_driver, data = tv_df)

tv_nu <- tv_df[tv_df$tx_user_type != "Prevalent_User", ]
fit_tv_nu_5m <- coxph(Surv(tstart_d, tstop_d, event) ~ mod_TP53 + mod_STK11 + mod_KEAP1 + mod_CDKN2A + mod_MDM2 + tx_new + is_male + is_met_clean + lineage + primary_driver, data = tv_nu)
fit_tv_nu_ti <- coxph(Surv(tstart_d, tstop_d, event) ~ mod_1 + mod_2p + tx_new + new_x_mod1 + new_x_mod2p + is_male + is_met_clean + lineage + primary_driver, data = tv_nu)

tv_met_nu <- tv_nu[tv_nu$is_met_clean == 1, ]
fit_tv_met_nu <- coxph(Surv(tstart_d, tstop_d, event) ~ mod_1 + mod_2p + tx_new + new_x_mod1 + new_x_mod2p + is_male + strata(lineage, primary_driver), data = tv_met_nu)

# Subgroup Diag-LT OS by user type (New_User anchored strictly at treatment start to eliminate immortal time!)
nu_sub <- drv_df[drv_df$tx_user_type == "New_User", ]
nu_sub$entry_tx_mo <- nu_sub$entry_mo + pmax(0, nu_sub$tgt_start_day) / 30.4375
nu_sub <- nu_sub[nu_sub$exit_diag_mo > nu_sub$entry_tx_mo + 0.01, ]
fit_os_nu <- coxph(Surv(entry_tx_mo, exit_diag_mo, os_ev) ~ mod_1 + mod_2p + is_male + is_met_clean + strata(lineage, primary_driver), data = nu_sub)
fit_os_pu <- coxph(Surv(entry_mo, exit_diag_mo, os_ev) ~ mod_1 + mod_2p + is_male + is_met_clean + strata(lineage, primary_driver), data = drv_df[drv_df$tx_user_type == "Prevalent_User", ])

# Piecewise PH verification (<=24m vs >24m)
pw_df <- read.csv(file.path(rin_dir, "msk_chord_piecewise_ph.csv"), stringsAsFactors = FALSE)
pw_df$lineage <- factor(pw_df$lineage)
pw_df$primary_driver <- factor(pw_df$primary_driver)
fit_pw_early <- coxph(Surv(tstart, tstop, event) ~ mod_1 + mod_2p + is_male + is_met_clean + lineage + primary_driver, data = pw_df[pw_df$period == "0_24m", ])
fit_pw_late <- coxph(Surv(tstart, tstop, event) ~ mod_1 + mod_2p + is_male + is_met_clean + lineage + primary_driver, data = pw_df[pw_df$period == "gt24m", ])

# Driver-specific KRAS G12C & BRAF V600E new-user interaction
kb_df <- read.csv(file.path(rin_dir, "msk_chord_kras_braf_newuser.csv"), stringsAsFactors = FALSE)
kb_df$lineage <- factor(kb_df$lineage)
fit_kras_nu <- coxph(Surv(tstart_d, tstop_d, event) ~ any_mod_5 + tx_new + tx_x_anymod + is_male + is_met_clean + strata(lineage), data = kb_df[kb_df$driver == "KRAS_G12C", ])
fit_braf_nu <- coxph(Surv(tstart_d, tstop_d, event) ~ any_mod_5 + tx_new + tx_x_anymod + is_male + is_met_clean + strata(lineage), data = kb_df[kb_df$driver == "BRAF_V600E", ])

cat("[R 4/5] Cross-verifying Prevalent vs Strict New-User Matched Targeted TTD + 36m OW ΔRMST...\n")
ttd_df <- read.csv(file.path(rin_dir, "msk_chord_tgt_ttd.csv"), stringsAsFactors = FALSE)
ttd_df$lineage <- factor(ttd_df$lineage)
ttd_df$primary_driver <- factor(ttd_df$primary_driver)
sf0 <- survfit(Surv(tgt_dur_mo, ttd_event) ~ 1, data = ttd_df[ttd_df$mod_tier_5 == "0_WT", ])
sf2 <- survfit(Surv(tgt_dur_mo, ttd_event) ~ 1, data = ttd_df[ttd_df$mod_tier_5 == "2plus_Mod", ])
fit_ttd <- coxph(Surv(tgt_dur_mo, ttd_event) ~ mod_1 + mod_2p + is_male + is_met_clean + lineage + primary_driver, data = ttd_df)

ttd_met <- ttd_df[ttd_df$is_met_clean == 1, ]
fit_ttd_met <- coxph(Surv(tgt_dur_mo, ttd_event) ~ mod_1 + mod_2p + is_male + lineage + primary_driver, data = ttd_met)

ttd_nu <- ttd_df[ttd_df$tx_user_type == "New_User", ]
ttd_nu_met <- ttd_nu[ttd_nu$is_met_clean == 1, ]
ttd_pu <- ttd_df[ttd_df$tx_user_type == "Prevalent_User", ]
fit_ttd_nu <- coxph(Surv(tgt_dur_mo, ttd_event) ~ mod_1 + mod_2p + is_male + is_met_clean + strata(lineage, primary_driver), data = ttd_nu)
fit_ttd_nu_met <- coxph(Surv(tgt_dur_mo, ttd_event) ~ mod_1 + mod_2p + is_male + strata(lineage, primary_driver), data = ttd_nu_met)
fit_ttd_nu_met_fc60 <- coxph(Surv(fc60_dur_mo, fc60_event) ~ mod_1 + mod_2p + is_male + strata(lineage, primary_driver), data = ttd_nu_met)
fit_ttd_pu <- coxph(Surv(tgt_dur_mo, ttd_event) ~ mod_1 + mod_2p + is_male + is_met_clean + strata(lineage, primary_driver), data = ttd_pu)
sf_num0 <- survfit(Surv(tgt_dur_mo, ttd_event) ~ 1, data = ttd_nu_met[ttd_nu_met$mod_tier_5 == "0_WT", ])
sf_num2 <- survfit(Surv(tgt_dur_mo, ttd_event) ~ 1, data = ttd_nu_met[ttd_nu_met$mod_tier_5 == "2plus_Mod", ])
sf_fc60_0 <- survfit(Surv(fc60_dur_mo, fc60_event) ~ 1, data = ttd_nu_met[ttd_nu_met$mod_tier_5 == "0_WT", ])
sf_fc60_2 <- survfit(Surv(fc60_dur_mo, fc60_event) ~ 1, data = ttd_nu_met[ttd_nu_met$mod_tier_5 == "2plus_Mod", ])

rm_df <- read.csv(file.path(rin_dir, "msk_chord_rmst_mod2.csv"), stringsAsFactors = FALSE)
rm_df$lineage <- factor(rm_df$lineage)
rm_df$primary_driver <- factor(rm_df$primary_driver)
ps_m <- glm(mod_2p ~ is_male + is_met_clean + lineage + primary_driver, data = rm_df, family = binomial())
ps <- pmin(pmax(predict(ps_m, type = "response"), 0.02), 0.98)
rm_df$ow <- ifelse(rm_df$mod_2p == 1, 1 - ps, ps)
sf_r1 <- survfit(Surv(time_mo, event) ~ 1, data = rm_df[rm_df$mod_2p == 1, ], weights = ow)
sf_r0 <- survfit(Surv(time_mo, event) ~ 1, data = rm_df[rm_df$mod_2p == 0, ], weights = ow)
r1_36 <- as.numeric(summary(sf_r1, rmean = 36)$table["rmean"])
r0_36 <- as.numeric(summary(sf_r0, rmean = 36)$table["rmean"])

cat("[R 4b/5] Cross-verifying Metastatic Initiator Competing Risks (Cause-Specific Cox + Fine-Gray cmprsk::crr)...\n")
cr_df <- read.csv(file.path(rin_dir, "msk_chord_met_nu_cr.csv"), stringsAsFactors = FALSE)
cr_df$lineage <- factor(cr_df$lineage)
cr_df$primary_driver <- factor(cr_df$primary_driver)
fit_cs_disc <- coxph(Surv(fc60_dur_mo, cr_status == 1) ~ mod_1 + mod_2p + is_male + strata(lineage, primary_driver), data = cr_df)
fit_cs_death <- coxph(Surv(fc60_dur_mo, cr_status == 2) ~ mod_1 + mod_2p + is_male + strata(lineage, primary_driver), data = cr_df)

# Fine-Gray subdistribution hazard model (adjusted for mod_1, mod_2p, is_male, primary_driver; collapse sparse lineages <15)
lin_tab <- table(cr_df$lineage)
cr_df$lin_fg <- factor(ifelse(as.character(cr_df$lineage) %in% names(lin_tab)[lin_tab >= 15], as.character(cr_df$lineage), "Other"))
X_fg <- model.matrix(~ mod_1 + mod_2p + is_male + lin_fg + primary_driver, data = cr_df)[, -1, drop = FALSE]
# Drop any collinear / zero-variance columns
keep_fg <- apply(X_fg, 2, function(z) sd(z) > 1e-8)
X_fg <- X_fg[, keep_fg, drop = FALSE]
ext_crr <- function(fit_crr, term) {
  sm <- summary(fit_crr)$coef
  ci <- summary(fit_crr)$conf.int
  if (!(term %in% rownames(sm))) return(NULL)
  list(
    shr = round(as.numeric(ci[term, "exp(coef)"]), 4),
    shr_raw = as.numeric(ci[term, "exp(coef)"]),
    ci_lo = round(as.numeric(ci[term, "2.5%"]), 4),
    ci_hi = round(as.numeric(ci[term, "97.5%"]), 4),
    p = as.numeric(sm[term, "p-value"])
  )
}
crr_disc <- crr(ftime = cr_df$fc60_dur_mo, fstatus = cr_df$cr_status, cov1 = X_fg, failcode = 1, cencode = 0)
crr_death <- crr(ftime = cr_df$fc60_dur_mo, fstatus = cr_df$cr_status, cov1 = X_fg, failcode = 2, cencode = 0)
# Also unadjusted / tier-only Fine-Gray (mod_1 + mod_2p + is_male) for stability
X_fg_min <- model.matrix(~ mod_1 + mod_2p + is_male, data = cr_df)[, -1, drop = FALSE]
crr_disc_min <- crr(ftime = cr_df$fc60_dur_mo, fstatus = cr_df$cr_status, cov1 = X_fg_min, failcode = 1, cencode = 0)
crr_death_min <- crr(ftime = cr_df$fc60_dur_mo, fstatus = cr_df$cr_status, cov1 = X_fg_min, failcode = 2, cencode = 0)

cat("[R 5/5] Cross-verifying Cohort-Stratified & Within-Lineage External Non-MSK Calibration...\n")
ext_df <- read.csv(file.path(rin_dir, "ext_nonmsk_drv_os.csv"), stringsAsFactors = FALSE)
ext_df$lineage <- factor(ext_df$lineage)
ext_df$lineage_clean <- factor(ext_df$lineage_clean)
ext_df$COHORT <- factor(ext_df$COHORT)
fit_ext_tier <- coxph(Surv(os_mo, os_ev) ~ mod_1 + mod_2p + age + is_male + lineage_clean + strata(COHORT), data = ext_df)
fit_ext_cal <- coxph(Surv(os_mo, os_ev) ~ risk_lp + strata(COHORT), data = ext_df)
fit_ext_cal_lin <- coxph(Surv(os_mo, os_ev) ~ risk_lp + strata(COHORT, lineage), data = ext_df)
cal_sm <- summary(fit_ext_cal)$coefficients
cal_lin_sm <- summary(fit_ext_cal_lin)$coefficients

out_r <- list(
  r_version = R.version.string,
  paired_1to1_r = list(
    all_callable = paired_all_r,
    strict_unique = paired_uniq_r,
    same_panel = paired_samep_r
  ),
  glmm_met_msk50k_driver = glmm_msk_drv,
  glmm_met_origimed_all = glmm_ori_all,
  msk_chord_cox = list(
    cox_5mod_lt = list(
      mod_TP53 = ext_cox(fit_5m_lt, "mod_TP53"),
      mod_STK11 = ext_cox(fit_5m_lt, "mod_STK11"),
      mod_KEAP1 = ext_cox(fit_5m_lt, "mod_KEAP1"),
      mod_CDKN2A = ext_cox(fit_5m_lt, "mod_CDKN2A"),
      mod_MDM2 = ext_cox(fit_5m_lt, "mod_MDM2")
    ),
    cox_6mod_wgd_lt = list(
      mod_TP53 = ext_cox(fit_6m_lt, "mod_TP53"),
      mod_STK11 = ext_cox(fit_6m_lt, "mod_STK11"),
      mod_KEAP1 = ext_cox(fit_6m_lt, "mod_KEAP1"),
      mod_CDKN2A = ext_cox(fit_6m_lt, "mod_CDKN2A"),
      mod_MDM2 = ext_cox(fit_6m_lt, "mod_MDM2"),
      mod_WGD = ext_cox(fit_6m_lt, "mod_WGD")
    ),
    cox_tier_lt = list(mod_1 = ext_cox(fit_tier_lt, "mod_1"), mod_2p = ext_cox(fit_tier_lt, "mod_2p"), zph = zph_tier),
    cox_tier_seq = list(mod_1 = ext_cox(fit_tier_seq, "mod_1"), mod_2p = ext_cox(fit_tier_seq, "mod_2p")),
    cox_nsclc_smk = list(mod_1 = ext_cox(fit_nsclc_smk, "mod_1"), mod_2p = ext_cox(fit_nsclc_smk, "mod_2p")),
    cox_agedx_overlap = list(n = nrow(agedx_df), mod_2p = ext_cox(fit_agedx_lt, "mod_2p")),
    cox_confirmed_mss = list(n = nrow(conf_mss_df), events = sum(conf_mss_df$os_ev), mod_1 = ext_cox(fit_conf_mss_lt, "mod_1"), mod_2p = ext_cox(fit_conf_mss_lt, "mod_2p")),
    cox_tv_lt = list(mod_2p = ext_cox(fit_tv_lt, "mod_2p"), tx_tv = ext_cox(fit_tv_lt, "tx_tv"), tx_x_mod2p = ext_cox(fit_tv_lt, "tx_x_mod2p")),
    cox_tv_5mod_pn = list(
      mod_TP53 = ext_cox(fit_tv_5m_pn, "mod_TP53"), mod_STK11 = ext_cox(fit_tv_5m_pn, "mod_STK11"),
      mod_KEAP1 = ext_cox(fit_tv_5m_pn, "mod_KEAP1"), mod_CDKN2A = ext_cox(fit_tv_5m_pn, "mod_CDKN2A"),
      mod_MDM2 = ext_cox(fit_tv_5m_pn, "mod_MDM2"), tx_prev = ext_cox(fit_tv_5m_pn, "tx_prev"), tx_new = ext_cox(fit_tv_5m_pn, "tx_new")
    ),
    cox_tv_tier_pn = list(
      mod_2p = ext_cox(fit_tv_tier_pn, "mod_2p"), tx_prev = ext_cox(fit_tv_tier_pn, "tx_prev"),
      tx_new = ext_cox(fit_tv_tier_pn, "tx_new"), prev_x_mod2p = ext_cox(fit_tv_tier_pn, "prev_x_mod2p"),
      new_x_mod2p = ext_cox(fit_tv_tier_pn, "new_x_mod2p")
    ),
    cox_tv_nu_5mod = list(
      mod_TP53 = ext_cox(fit_tv_nu_5m, "mod_TP53"), mod_STK11 = ext_cox(fit_tv_nu_5m, "mod_STK11"),
      mod_KEAP1 = ext_cox(fit_tv_nu_5m, "mod_KEAP1"), mod_CDKN2A = ext_cox(fit_tv_nu_5m, "mod_CDKN2A"),
      mod_MDM2 = ext_cox(fit_tv_nu_5m, "mod_MDM2"), tx_new = ext_cox(fit_tv_nu_5m, "tx_new")
    ),
    cox_tv_nu_tier = list(
      mod_1 = ext_cox(fit_tv_nu_ti, "mod_1"), mod_2p = ext_cox(fit_tv_nu_ti, "mod_2p"),
      tx_new = ext_cox(fit_tv_nu_ti, "tx_new"), new_x_mod2p = ext_cox(fit_tv_nu_ti, "new_x_mod2p")
    ),
    cox_tv_met_nu = list(
      mod_2p = ext_cox(fit_tv_met_nu, "mod_2p"), tx_new = ext_cox(fit_tv_met_nu, "tx_new"),
      new_x_mod2p = ext_cox(fit_tv_met_nu, "new_x_mod2p")
    ),
    subgroup_os_nu = list(mod_2p = ext_cox(fit_os_nu, "mod_2p")),
    subgroup_os_pu = list(mod_2p = ext_cox(fit_os_pu, "mod_2p")),
    pw_ph_early_0_24m = list(mod_2p = ext_cox(fit_pw_early, "mod_2p")),
    pw_ph_late_gt24m = list(mod_2p = ext_cox(fit_pw_late, "mod_2p")),
    kras_nu = list(any_mod_5 = ext_cox(fit_kras_nu, "any_mod_5"), tx_x_anymod = ext_cox(fit_kras_nu, "tx_x_anymod")),
    braf_nu = list(any_mod_5 = ext_cox(fit_braf_nu, "any_mod_5"), tx_x_anymod = ext_cox(fit_braf_nu, "tx_x_anymod"))
  ),
  matched_tgt_ttd_r = list(
    n = nrow(ttd_df),
    km_med_0wt = round(as.numeric(summary(sf0)$table["median"]), 2),
    km_med_2plus = round(as.numeric(summary(sf2)$table["median"]), 2),
    cox_ttd_mod2p = ext_cox(fit_ttd, "mod_2p"),
    met_cox_ttd_mod2p = ext_cox(fit_ttd_met, "mod_2p"),
    nu_cox_ttd_mod2p = ext_cox(fit_ttd_nu, "mod_2p"),
    nu_met_km_0wt = round(as.numeric(summary(sf_num0)$table["median"]), 2),
    nu_met_km_0wt_raw = as.numeric(summary(sf_num0)$table["median"]),
    nu_met_km_2plus = round(as.numeric(summary(sf_num2)$table["median"]), 2),
    nu_met_km_2plus_raw = as.numeric(summary(sf_num2)$table["median"]),
    nu_met_cox_ttd_mod2p = ext_cox(fit_ttd_nu_met, "mod_2p"),
    nu_met_fc60_km_0wt = round(as.numeric(summary(sf_fc60_0)$table["median"]), 2),
    nu_met_fc60_km_0wt_raw = as.numeric(summary(sf_fc60_0)$table["median"]),
    nu_met_fc60_km_2plus = round(as.numeric(summary(sf_fc60_2)$table["median"]), 2),
    nu_met_fc60_km_2plus_raw = as.numeric(summary(sf_fc60_2)$table["median"]),
    nu_met_fc60_cox_mod2p = ext_cox(fit_ttd_nu_met_fc60, "mod_2p"),
    pu_cox_ttd_mod2p = ext_cox(fit_ttd_pu, "mod_2p"),
    competing_risks_fc60 = list(
      n = nrow(cr_df),
      n_ongoing_cens = sum(cr_df$cr_status == 0),
      n_disc_alive = sum(cr_df$cr_status == 1),
      n_death_ontx_30d = sum(cr_df$cr_status == 2),
      cs_cox_disc_alive_mod2p = ext_cox(fit_cs_disc, "mod_2p"),
      cs_cox_death_ontx_mod2p = ext_cox(fit_cs_death, "mod_2p"),
      fg_crr_disc_alive_adj = list(mod_1 = ext_crr(crr_disc, "mod_1"), mod_2p = ext_crr(crr_disc, "mod_2p")),
      fg_crr_death_ontx_adj = list(mod_1 = ext_crr(crr_death, "mod_1"), mod_2p = ext_crr(crr_death, "mod_2p")),
      fg_crr_disc_alive_min = list(mod_1 = ext_crr(crr_disc_min, "mod_1"), mod_2p = ext_crr(crr_disc_min, "mod_2p")),
      fg_crr_death_ontx_min = list(mod_1 = ext_crr(crr_death_min, "mod_1"), mod_2p = ext_crr(crr_death_min, "mod_2p"))
    )
  ),
  rmst_mod2_vs_0_36m_r = list(rmst_mod2 = round(r1_36, 2), rmst_0wt = round(r0_36, 2), delta_rmst = round(r1_36 - r0_36, 2), delta_rmst_raw = as.numeric(r1_36 - r0_36)),
  ext_nonmsk_pooled_r = list(
    n = nrow(ext_df),
    events = sum(ext_df$os_ev),
    mod_1 = ext_cox(fit_ext_tier, "mod_1"),
    mod_2p = ext_cox(fit_ext_tier, "mod_2p"),
    cal_slope = round(as.numeric(cal_sm["risk_lp", "coef"]), 4),
    cal_slope_raw = as.numeric(cal_sm["risk_lp", "coef"]),
    cal_slope_p = as.numeric(cal_sm["risk_lp", "Pr(>|z|)"]),
    within_lineage_slope = round(as.numeric(cal_lin_sm["risk_lp", "coef"]), 4),
    within_lineage_slope_raw = as.numeric(cal_lin_sm["risk_lp", "coef"]),
    within_lineage_p = as.numeric(cal_lin_sm["risk_lp", "Pr(>|z|)"])
  )
)

write_json(out_r, file.path(res_dir, "r_verification.json"), auto_unbox = TRUE, pretty = TRUE, digits = 12)
cat("[R DONE] Verified all final models including Fine-Gray competing risks and confirmed MSS!\n")
