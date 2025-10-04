import os
import numpy as np
from scipy.stats import loguniform
import matplotlib.pyplot as plt
import bilby 
from tqdm import tqdm 
import sys, subprocess


base_dir = "SG_injections"
os.makedirs(base_dir, exist_ok=True) 

Q = 100
f = 235 

tau = Q/(2*np.pi*f)

num_of_samples = 100
offset = 0

A_samples = loguniform.rvs(a=1e-22, b=1e-20, size=num_of_samples)

#A_samples = np.random.uniform(low=5e-23, high=500e-23, size=num_of_samples)
tau_samples = [tau for  i in range(num_of_samples)]
f_samples = [f for i in range(num_of_samples)]

prior = bilby.core.prior.dict.PriorDict()
prior['dec'] = bilby.prior.analytical.Cosine(name='dec')
prior['ra'] = bilby.prior.analytical.Uniform(name='ra', minimum=0, maximum=2 * np.pi, boundary='periodic')
prior['theta_jn'] = bilby.prior.analytical.Sine(name='theta_jn')
prior['psi'] = bilby.prior.analytical.Uniform(name='psi', minimum=0, maximum=np.pi, boundary='periodic')

other_param_samples = prior.sample(num_of_samples)

#print(other_param_samples['dec'][99])
for i in tqdm(range(offset, num_of_samples)):
    dir_name = os.path.join(base_dir, f"SG_injection_{i}")
    cmd = "python inject_sine_gaussian.py"
    cmd = cmd + " --ra {} --dec {} --pol {}".format(other_param_samples['ra'][i], other_param_samples['dec'][i], other_param_samples['psi'][i])
    cmd = cmd + " --amp {} --inc {} --tau {}".format(A_samples[i], other_param_samples['theta_jn'][i], tau_samples[i])
    cmd = cmd + " --freq {}".format(f_samples[i])
    cmd = cmd + " --dir_name {}".format(dir_name)
    cmd = cmd + " --Q {}".format(Q)
    ret = subprocess.run(cmd.split())
    ret.check_returncode()

print("All SG injections are complete!")
