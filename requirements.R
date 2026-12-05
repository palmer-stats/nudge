# R dependencies: Matrix >= 1.6.0 and lme4.
# Install with: Rscript requirements.R
user_library <- Sys.getenv("R_LIBS_USER")
dir.create(user_library, recursive = TRUE, showWarnings = FALSE)
.libPaths(user_library)
install.packages(c("Matrix", "lme4"), repos = "https://cloud.r-project.org")
