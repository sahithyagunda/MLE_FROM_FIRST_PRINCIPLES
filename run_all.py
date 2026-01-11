import subprocess
import sys

modules = [
    "plot_comparisions.compare_gaussian_laplace",
    "plot_comparisions.likelihood_surface",
    "plot_comparisions.mu_effect",
    "plot_comparisions.sigma_effect",
    "plot_comparisions.likelihood_surface_outlier_comparision",
]

for m in modules:
    print(f"\n=== Running {m} ===")
    subprocess.run([sys.executable, "-m", m], check=True)
