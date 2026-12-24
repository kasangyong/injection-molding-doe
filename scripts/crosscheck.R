# Independent cross-check of the Python models in R (stand-in for the Minitab comparison).
#
# Inputs:  reports/minitab/minitab_g_batches.csv, minitab_all_batches.csv (written by run_minitab.py)
# Output:  reports/crosscheck/r_results.csv  (section, response, term, stat, value)
# Run:     Rscript scripts/crosscheck.R   (needs the car package)
#
# Nothing here reads Python results. Two settings come from the Python fit: the terms kept in the reduced weight
# model and the logistic C (reports/crosscheck/*.txt). The comparison is done afterwards by run_crosscheck.py.

suppressPackageStartupMessages(library(car))

g <- read.csv("reports/minitab/minitab_g_batches.csv")
allb <- read.csv("reports/minitab/minitab_all_batches.csv")
factors <- c("Tinj", "tinj", "Pinj", "Ph", "Bp", "th")
ranges <- list(Tinj = c(180, 240), tinj = c(0.5, 2.0), Pinj = c(5, 35), Ph = c(5, 35), Bp = c(15, 30), th = c(4, 6))
quad <- c("Tinj", "tinj", "Pinj", "Ph")
rows <- list()
add <- function(section, response, term, stat, value) {
  rows[[length(rows) + 1]] <<- data.frame(section = section, response = response, term = term, stat = stat,
                                          value = as.numeric(value))
}

code <- function(d) {
  out <- d
  for (f in factors) {
    lo <- ranges[[f]][1]; hi <- ranges[[f]][2]
    out[[f]] <- (d[[f]] - (lo + hi) / 2) / ((hi - lo) / 2)
  }
  out
}

# RSM term names in the Python convention: "Tinj^2", "Tinj:tinj"
rsm_terms <- c(factors, paste0(quad, "^2"))
for (i in 1:5) for (j in (i + 1):6) rsm_terms <- c(rsm_terms, paste0(factors[i], ":", factors[j]))
term_formula <- function(t) {
  if (grepl("\\^2$", t)) return(paste0("I(", sub("\\^2$", "", t), "^2)"))
  t
}

for (resp in c("w_mean", "ln_s", "energy_clean")) {
  d <- g[!is.na(g[[resp]]), ]

  # 1. general full factorial, main effects + all 2-way interactions, factors as categories
  df_f <- d
  for (f in factors) df_f[[f]] <- factor(df_f[[f]])
  form <- as.formula(paste(resp, "~ (", paste(factors, collapse = " + "), ")^2"))

  m2 <- lm(form, data = df_f)
  a2 <- Anova(m2, type = 2)
  for (t in rownames(a2)) {
    add("anova_type2", resp, t, "SS", a2[t, "Sum Sq"])
    add("anova_type2", resp, t, "DF", a2[t, "Df"])
    if (!is.na(a2[t, "F value"])) add("anova_type2", resp, t, "F", a2[t, "F value"])
  }

  m3 <- lm(form, data = df_f, contrasts = setNames(rep(list("contr.sum"), 6), factors))
  a3 <- Anova(m3, type = 3)
  for (t in rownames(a3)) {
    add("anova_type3", resp, t, "SS", a3[t, "Sum Sq"])
    if (!is.na(a3[t, "F value"])) add("anova_type3", resp, t, "F", a3[t, "F value"])
  }

  # 2. full RSM in coded units
  dc <- code(d)
  rhs <- paste(sapply(rsm_terms, term_formula), collapse = " + ")
  mr <- lm(as.formula(paste(resp, "~", rhs)), data = dc)
  cf <- coef(mr)
  names(cf) <- c("const", rsm_terms)
  for (t in names(cf)) add("rsm_full_coef", resp, t, "coef", cf[[t]])
  s <- summary(mr)
  press <- sum((residuals(mr) / (1 - hatvalues(mr)))^2)
  sst <- sum((dc[[resp]] - mean(dc[[resp]]))^2)
  add("rsm_full_summary", resp, "model", "S", s$sigma)
  add("rsm_full_summary", resp, "model", "R2", s$r.squared)
  add("rsm_full_summary", resp, "model", "R2_adj", s$adj.r.squared)
  add("rsm_full_summary", resp, "model", "R2_pred", 1 - press / sst)
}

# 3. reduced weight model with the terms Python kept: coefficients, SE, t
kept <- readLines("reports/crosscheck/reduced_terms_w_mean.txt")
dc <- code(g[!is.na(g$w_mean), ])
mk <- lm(as.formula(paste("w_mean ~", paste(sapply(kept, term_formula), collapse = " + "))), data = dc)
sm <- coef(summary(mk))
rownames(sm) <- c("const", kept)
for (t in rownames(sm)) {
  add("rsm_reduced", "w_mean", t, "coef", sm[t, 1])
  add("rsm_reduced", "w_mean", t, "se", sm[t, 2])
  add("rsm_reduced", "w_mean", t, "t", sm[t, 3])
}

# 4. moldability: L2-penalized logistic regression on all 768 analysis batches, full RSM features.
#    Same objective as scikit-learn's LogisticRegression(C): 0.5 * ||w||^2 + C * sum(log loss), intercept not
#    penalized. Minimized here with optim (BFGS, analytic gradient), an implementation independent of scikit-learn.
C <- as.numeric(readLines("reports/crosscheck/logit_C.txt"))
ac <- code(allb)
Xl <- model.matrix(as.formula(paste("~", paste(sapply(rsm_terms, term_formula), collapse = " + "))), data = ac)
y <- allb$is_G
obj <- function(b) {
  eta <- drop(Xl %*% b)
  0.5 * sum(b[-1]^2) + C * sum(log1p(exp(-abs(eta))) + pmax(eta, 0) - y * eta)
}
grad <- function(b) {
  p <- plogis(drop(Xl %*% b))
  gr <- C * drop(crossprod(Xl, p - y))
  gr[-1] <- gr[-1] + b[-1]
  gr
}
opt <- optim(rep(0, ncol(Xl)), obj, grad, method = "BFGS", control = list(maxit = 10000, reltol = 1e-14))
p <- plogis(drop(Xl %*% opt$par))
for (i in seq_along(p)) add("logit_fitted", "is_G", as.character(allb$batch[i]), "p", p[i])
add("logit_info", "is_G", "model", "converged", as.numeric(opt$convergence == 0))
add("logit_info", "is_G", "model", "C", C)

dir.create("reports/crosscheck", showWarnings = FALSE)
out <- do.call(rbind, rows)
write.csv(out, "reports/crosscheck/r_results.csv", row.names = FALSE)
cat(paste0("R ", R.version$major, ".", R.version$minor), "car", as.character(packageVersion("car")), "rows", nrow(out), "\n")
