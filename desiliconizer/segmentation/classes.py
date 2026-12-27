"""The four kinds of silicon surface in a p-well CMOS process with metal gates."""
import numpy as np

NF, PF, PD, ND = 0, 1, 2, 3   # n-substrate field, p-well field, p+ diffusion, n+ diffusion
CLASSES = ("NF", "PF", "PD", "ND")
WELL = np.array([0, 1, 0, 1])
DIFF = np.array([0, 0, 1, 1])
