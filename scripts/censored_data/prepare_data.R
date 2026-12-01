# Export PBC and MGUS2 as competing-risks CSVs (time in years, cause 0 = censored)
# and Aalen-Johansen cumulative incidence functions on a grid, for comparison.
library(survival)

pbc_cr <- data.frame(time = pbc$time / 365.25, cause = pbc$status)
etime <- with(mgus2, ifelse(pstat == 0, futime, ptime))
event <- with(mgus2, ifelse(pstat == 0, 2 * death, 1))
mgus_cr <- data.frame(time = etime / 12, cause = event)

report <- function(name, d) {
  cat("\n==", name, "==  n =", nrow(d), "\n")
  print(table(cause = d$cause))
  cat("censored fraction:", round(mean(d$cause == 0), 3), "\n")
  cat("zero times:", sum(d$time <= 0), "  tied times:", sum(duplicated(d$time)),
      "  range:", signif(range(d$time), 3), "years\n")
}
report("PBC", pbc_cr); report("MGUS2", mgus_cr)

eps <- 1 / 365.25 / 2                     # half a day, in years
for (nm in c("pbc_cr", "mgus_cr")) {
  d <- get(nm); d$time[d$time <= 0] <- eps; assign(nm, d)
}
write.csv(pbc_cr, "pbc_cr.csv", row.names = FALSE)
write.csv(mgus_cr, "mgus2_cr.csv", row.names = FALSE)

aj <- function(d, grid, file) {
  f <- survfit(Surv(time, factor(cause)) ~ 1, data = d)
  s <- summary(f, times = grid, extend = TRUE)
  out <- data.frame(time = s$time, s$pstate[, -1, drop = FALSE])
  names(out) <- c("time", paste0("cif", seq_len(ncol(out) - 1)))
  write.csv(out, file, row.names = FALSE)
}
aj(pbc_cr, seq(0, 13, by = 0.05), "pbc_aj.csv")
aj(mgus_cr, seq(0, 36, by = 0.1), "mgus2_aj.csv")
cat("\nwrote pbc_cr.csv, mgus2_cr.csv, pbc_aj.csv, mgus2_aj.csv\n")
