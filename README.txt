-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Introduction
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

This code is a python3 Jupyter Notebook designed to run the QR Matrix Decomposition Algorithm using hardware acceleration via PyTorch, built as a personal project to investigate simulating coupled harmonic oscillators and matrix decomposition, and comparing analytical and numerical solutions all on GPUs via PyTorch.

QR Algorithm:

The QR algorithm is a method used to decompose a Matrix M into two components (designated Q and R) that when multiplied together, result in the original matrix M. Q is a matrix with orthogonal columns to the original and R is an upper triangular matrix. The algorithm works by using the Gram-Schmidt process to find the Q and R components of a matrix. The Gram-Schmidt process is a mathematical method for finding sets of orthogonal vectors.

So when a matrix is factorised using the QR algorithm, the matrix is factorised into two sub-matrices, Q and R. When matrix multiplication is performed on Q and R (QR) the product is the original matrix M. But when the matrices are multiplied in the opposite order (RQ) a new product is returned, called A. Matrix A can then be fed back into the QR algorithm to be decomposed again, yielding new values of Q and R - Q_1 and R_1. These can be multiplied together again in the opposite order (R_1*Q_1) to yield A_2. This cycle can be repeated as many times as required until the product A_n converges to a diagonalised eigenvalue matrix, where the eigenvalues lie in order on the diagonal of the matrix.

Coupled Harmonic Oscillators:

The QR Algorithm can be used to simulate a coupled harmonic oscillator, if a coupled harmonic oscillator system is modelled as a 2x2 matrix. A coupled harmonic oscillator consists of two immovable walls, two masses and three springs. Spring 1 is connected between the first wall and mass 1, spring 2 is connected between mass 1 and mass 2 and finally spring 3 is connected between mass 2 and the second wall. This system is turned into a matrix in the code using the following formula:

[[a, b], = [[-(k1+k2)/m1, k2/m1], 
[c, d]]    [k2/m2, -(k2+k3)/m2]]

Where a, b, c and d are the matrix elements, k1, k2 and k3 are the spring constants (N/m), m1 and m2 are the masses in kg.

The most interesting part of a coupled harmonic oscillator are its two frequency oscillation modes of which can be found once the eigenvalues of the matrix [abcd] above are found. There are two methods of finding the eigenvlaues in the code:

1) Numerical method: Running iterations of the QR algorithm on the matrix representation of the coupled harmonic oscillator until a well converged matrix A_n is obtained, where the eigenvalues lie on the diagonal of the matrix.

2) Analytical method: Solving the characteristic equation and extracting the eigenvalues by solving a quadratic equation for the eigenvalues.

The oscillation frequency modes are extracted then using the formula:

w_n = sqrt(-1 * eigenvalue_n)

There are two real eigenvalues of a 2x2 matrix, which yields the two oscillation frequency modes.

Both of these methods are implemented using hardware acceleration in pytorch, and they are compared in two ways:

1) Plotting the frequencies obtained analytically and numerically against mass. Mass 1 is on the primary (bottom) x axis, mass 2 is the on the secondary (top) x axis. The analytical and numerical frequency modes are plotted on the same figure, to show a direct comparison. 

2) Computing residual frequencies. The residual frequencies are computed using the formula:

residual_frequency = analytical_frequency - numerical_frequency

The QR algorithm is a numerical algorithm, and thus can never find exact solutions, it will only find approximate solutions, though these approximate solutions can be extremely precise, especially if a high number of iterations is ran on FP64 capable hardware.

The formula above generates a residual, which in this code is a tensor containing the residuals for every mass configuration tested for that particular run. This can be plotted against the same masses as the frequency modes, and since there are two pairs of analytical and numerical frequencies (two oscillation frequency modes) there are two residual tensors, one for each mode. Each of these is plotted with respect to mass, so the mass configuration with the largest residuals (largest errors) can be seen. If the median of each of these tensors is taken, we get the overall median error for each frequency mode for that particular run. 

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Tested Scenarios
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

A total of 25 different scenarios are tested, where the masses, spring constants, iterations and number of configurations tested per run are all changed. Each of the following scenarios has a corresponding configuration file for the code.

## Mass Configuration Scenarios ##

# Scenario 1: Equal masses throughout all the points being plotted.

# Scenario 2 - Unequal and diverging masses in the run.

# Scenario 3: Unequal and converging masses in the run.

# Scenario 4: Unequal starting masses, but a constant mass difference throughout the run.

# Scenario 5: Keeping one mass constant but changing the other.

# Scenario 6: Shrinking Masses with constant mass difference.

# Scenario 7: Starting at constant masses but increasing one mass and shrinking the other, whilst keeping the total mass constant.

# Scenario 8: Starting at constant masses but increasing one mass and shrinking the other, whilst increasing the total mass.

# Scenario 9: Starting at constant masses but increasing one mass and shrinking the other, whilst increasing the total mass.

## Spring Constant Configuration Scenarios ##

# Scenario 10: Equal masses as before, but spring constant is 10x bigger for all 3 springs.

# Scenario 11: 1st spring is 10x bigger than the others.

# Scenario 12: 2nd spring (middle) is 10x bigger than the others.

# Scenario 13: 3rd spring is 10x bigger than the others.

# Scenario 14: 1st, 2nd and 3rd springs increase in stiffness by 10x each relative to each other.

# Scenario 15: 3rd spring constant is the stiffness of the other two summed together.

## Changing number of QR Iterations Scenarios ##

# Scenario 16: 5 iterations.

# Scenario 17: 50 iterations.

# Scenario 19: 5000 iterations.

# Scenario 20: 50000 iterations.

## Changing number of systems tested per run Scenarios ##

# Scenario 21: 5 systems.

# Scenario 22: 50 systems.

# Scenario 23: 500 systems.

# Scenario 24: 5000 systems.

# Scenario 25: 50000 systems.

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Running the code
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

To run the code, please install Jupyter Notebook inside your python or conda environment.

Method 1: Use anaconda / miniconda, open the .ipynb file using Jupyter Notebook (Coupled_Harmonic_Oscillator_GPU.ipynb) and then run from the GUI: Kernel > Restart and run all cells.

Method 2: Alternatively, if you don't want to use anaconda / miniconda, use these commands to start jupyter and open the notebook:

cd /path/to/folder/containing/Coupled_Harmonic_Oscillator_GPU.ipynb
jupyter notebook Coupled_Harmonic_Oscillator_GPU.ipynb

Then run from the GUI: Kernel > Restart and run all cells.

Method 3: If you just want to run the notebook from the terminal without the GUI:

cd /path/to/folder/containing/Coupled_Harmonic_Oscillator_GPU.ipynb
jupyter execute --kernel_name=python3 Coupled_Harmonic_Oscillator_GPU.ipynb

NOTE: When the simulations have finished running, the plots of frequency modes and residuals are saved in the same directory the notebook and its parameter files are stored in.

I have included a pdf file of the fully executed notebook in the GitHub repo since leaving a executed .ipynb notebook file there means it is too big to view on the GitHub website.

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Operating Systems and CPU architecture dependencies and requirements
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Any version of Windows, macOS or Linux capable of running python3 will work. This code has been tested on x86 Windows, x86 Linux and ARM Apple Silicon CPU architectures. I haven't yet been able to test it on ARM Windows or ARM Linux, but if the python install is natively compiled for your CPU & GPU architectures and operating system there is a very good chance it will work just fine.

WARNING: It is not recommended to run this code through a python install that is running through an emulation or real-time translation layer such as Parallels, Apple Rosetta 2 or Wine since this will cause performance slowdowns or even numerical errors. The pytorch implementation for running the QR algorithm is demanding, especially on runs with high amounts of systems / matrices tested, high numbers of iterations per matrix or both combined. Please run through a python install that is natively compiled for your CPU architecture, GPU architecture and operating system.

The sole exception to this rule is running it under WSL2 in Windows since this uses a genuine Linux image designed for the host CPU architecture (x86 and ARM supported).

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Python module dependencies (Minimum versions)
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

python >= 3.12.0 (required, 3.12.16 recommended)

For python 3.12 and above:

PyTorch >= 2.7.0 (critical for apple silicon GPUs, since linalg.det is only supported in 2.7.0 and above for apple gpus, for all platforms 2.14.1 is recommended)
NumPy >= 1.26.0
matplotlib >= 3.8.0
Jupyter Notebook >= 7.0.0 (or JupyterLab >= 4.0.0)

The math and os modules are part of python's standard library, so they do not need to be installed.

Anaconda or miniconda are highly recommended, since these tools allow you to install jupyter notebook easily, and they are free.

NOTE: python >= 3.12.0 is required because the plotting function uses f-strings that older versions of python cannot read. On python <= 3.11 the notebook stops with a SyntaxError.

WARNING: All the .txt parameter files downloaded from GitHub must be present in the same directory / folder as the notebook for the code to work correctly. The code is designed to throw errors and stop running if it detects that any of the parameter files are missing.

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
GPU dependencies and requirements
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

The code automatically detects NVIDIA, AMD, Apple Silicon and Intel GPUs. If no supported GPU is found, it falls back to running on the CPU.

NVIDIA GPUs (Windows and Linux): PyTorch >= 2.7.0 built with CUDA, with an up-to-date NVIDIA driver. GTX 16-series, RTX 20-series and newer GPUs work with the newest version of PyTorch. RTX 50-series GPUs need a CUDA version >= 12.8.

WARNING: On Windows, pip install torch installs a CPU-only version of PyTorch. To use an NVIDIA GPU on Windows, please install PyTorch from PyTorch's own package index instead, for example:

pip install torch --index-url https://download.pytorch.org/whl/cu132

On Linux, pip install torch already includes NVIDIA GPU support.

NOTE: GTX 900-series and GTX 10-series GPUs (and Volta GPUs such as the Titan V and V100) are not supported by PyTorch >= 2.15.0. On these GPUs, please use a CUDA 12.6 version of 2.7.0 <= PyTorch < 2.15.0 instead (on both Windows and Linux):

pip install "torch<2.15" --index-url https://download.pytorch.org/whl/cu126

AMD dedicated GPUs (Linux): PyTorch >= 2.7.0 built with ROCm, on a Radeon RX 6800 / 6800 XT / 6900 XT / 6950 XT, RX 7000 series, RX 9000 series or Radeon PRO GPU, for example:

pip install torch --index-url https://download.pytorch.org/whl/rocm7.14

AMD only officially supports Radeon GPUs on Ubuntu 24.04 / 22.04 and RHEL 10.1 / 9.7.

AMD dedicated GPUs (Windows 11): AMD's PyTorch on Windows package, on a Radeon RX 7000 or RX 9000 series GPU that AMD lists as supported.

AMD integrated GPUs (Linux): PyTorch >= 2.10.0 built with ROCm for the Radeon 890M / 880M / 860M (Ryzen AI 300 and 400 series) and Radeon 8060S / 8050S / 8040S (Ryzen AI Max series), and PyTorch >= 2.13.0 for the Radeon 780M / 760M / 740M (for example Ryzen 7040, 8040 and 200 series).

AMD integrated GPUs (Windows 11): AMD's PyTorch on Windows package, on a Ryzen AI 300, Ryzen AI 400 or Ryzen AI Max processor that AMD lists as supported.

NOTE: Older AMD GPUs are not supported. This includes the Radeon RX 6700 XT and smaller RX 6000 series GPUs, the RX 5000 series and older, and older integrated GPUs such as the Radeon 680M / 660M and the Vega-based graphics in earlier Ryzen processors. On Linux, the RX 6700 XT and smaller RX 6000 series GPUs can sometimes be made to work unofficially by setting the environment variable HSA_OVERRIDE_GFX_VERSION=10.3.0 before importing torch.

Apple Silicon GPUs (macOS): PyTorch >= 2.7.0 on macOS >= 14.0, installed with pip install torch. On macOS 13, please use 2.7.0 <= PyTorch < 2.9.0, since PyTorch >= 2.9.0 only uses the GPU on macOS >= 14.0. On macOS <= 12 the code runs on the CPU. Macs with Intel processors are not supported, since the newest version of PyTorch available for them (2.2.2) is older than 2.7.0.

Intel GPUs (Windows 11, Linux and WSL2): PyTorch >= 2.7.0 from PyTorch's own xpu package index, with an up-to-date Intel graphics driver. The newest version of PyTorch is recommended, since support for newer Intel GPUs is added over time. For example:

pip install torch --index-url https://download.pytorch.org/whl/xpu

Dedicated GPUs: Intel Arc A-series (Alchemist) and Intel Arc B-series (Battlemage).
Integrated GPUs: Intel Core Ultra processors with Intel Arc Graphics (Meteor Lake-H, Arrow Lake-H, Lunar Lake and Panther Lake). Older Intel integrated graphics such as Iris Xe and UHD Graphics are not on PyTorch's list of supported GPUs.

Data centre GPUs (Linux): If you have access to one, NVIDIA data centre GPUs work in the same way as the NVIDIA GPUs above. AMD Instinct MI100, MI200 and MI300 series GPUs need PyTorch >= 2.7.0 built with ROCm, and MI350 series GPUs need PyTorch >= 2.10.0. The Intel Data Center GPU Max series needs PyTorch >= 2.7.0 from the xpu package index.

Qualcomm Snapdragon X laptops (Windows on ARM): PyTorch cannot use the Adreno GPU, so the code runs on the CPU. pip install torch does not have a version for Windows on ARM, so please install PyTorch from PyTorch's own CPU package index instead:

pip install torch --index-url https://download.pytorch.org/whl/cpu

NOTE: NVIDIA, AMD and most Intel GPUs support FP64 (double precision), so the code runs in FP64 on them. Apple Silicon GPUs and Intel Arc A-series GPUs do not have FP64 hardware, so on these GPUs the code automatically runs in FP32 instead. FP32 results are accurate to roughly 7 significant figures rather than the 15 to 16 of FP64, so the errors shown in the residual plots will be larger.