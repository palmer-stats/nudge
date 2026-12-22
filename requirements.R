# R dependencies: Matrix >= 1.6.0, lme4 and reformulas.
# Install with: Rscript requirements.R
user_library <- Sys.getenv("R_LIBS_USER")
dir.create(user_library, recursive = TRUE, showWarnings = FALSE)
.libPaths(user_library)
install.packages(c("Matrix", "lme4", "reformulas"), repos = "https://cloud.r-project.org")
