# FS-Final-Project
Files for my BIOM5350 final project - Francesca Serraino
This repository contains a README file and the code for my project that outputs a display item of merit. It also contains a history of my usage of Claude for this project, which includes the workflow that I developed with it and the code that it created.
T2D data is sourced from the DIAGRAM consortium
CAD data is sourced from the CARDIoGRAMplusC4D consortium + UK Biobank
Display item of merit is output in my final project data folder on Cocalc
Use the following code to run t2d_cad_overlap.py in cocalc:

output <- system2(
  "python3",
  args = c(
    "t2d_cad_overlap.py",
    "--t2d", "T2D_META.zip",
    "--cad", "CAD_META.gz",
    "--out", "t2d_cad_overlap.png"
  ),
  stdout = TRUE,
  stderr = TRUE
)
status <- attr(output, "status")
if (is.null(status)) status <- 0L
cat(output, sep = "\n")
if (status != 0L) stop("Python analysis failed with exit status ", status)
