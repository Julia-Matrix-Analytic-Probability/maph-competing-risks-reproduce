# Fitted CIFs of each model family's AIC-best fit against Aalen-Johansen.
# usage: Rscript plot_cif.R
setwd(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))

cols <- c(separate = "#D55E00", frontend = "#0072B2", coxian = "#009E73",
          acyclic = "#CC79A7", dense = "#000000")
labs <- c(separate = "separate", frontend = "shared front end", coxian = "Coxian",
          acyclic = "acyclic", dense = "dense")

panel <- function(aj, cf, k, main, xlab) {
  y <- aj[[paste0("cif", k)]]
  plot(aj$time, y, type = "s", lwd = 2, col = "grey55", main = main, xlab = xlab,
       ylab = "cumulative incidence", ylim = c(0, max(y, cf[[paste0("cif", k)]]) * 1.05))
  for (mod in names(cols)) {
    s <- cf[cf$model == mod, ]
    if (nrow(s)) lines(s$time, s[[paste0("cif", k)]], col = cols[mod], lwd = 1.6,
                       lty = if (mod == "separate") 2 else 1)
  }
}

for (d in list(list("pbc_cr", "pbc_aj.csv", c("transplant (rare)", "death"), "years"),
               list("mgus2_cr", "mgus2_aj.csv", c("PCM (rare)", "death"), "years"))) {
  f <- file.path("results", paste0("cif_", d[[1]], ".csv"))
  if (!file.exists(f)) next
  aj <- read.csv(d[[2]]); cf <- read.csv(f)
  pdf(file.path("results", paste0("cif_", d[[1]], ".pdf")), width = 10, height = 4.4)
  par(mfrow = c(1, 2), mar = c(4, 4, 2.5, 1))
  for (k in 1:2) panel(aj, cf, k, paste(toupper(sub("_cr", "", d[[1]])), "-", d[[3]][k]), d[[4]])
  present <- intersect(names(cols), unique(cf$model))
  ord <- sapply(present, function(m) unique(cf$m[cf$model == m])[1])
  legend("bottomright", c("Aalen-Johansen", paste0(labs[present], " (m=", ord, ")")),
         col = c("grey55", cols[present]), lwd = c(2, rep(1.6, length(present))),
         lty = c(1, ifelse(present == "separate", 2, 1)), bty = "n", cex = 0.8)
  dev.off()
  cat("wrote", file.path("results", paste0("cif_", d[[1]], ".pdf")), "\n")
}
