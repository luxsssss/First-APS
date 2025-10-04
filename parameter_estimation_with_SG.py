#!/usr/bin/env python

"""

https://gwpy.github.io/docs/stable/timeseries/remote-access.html
"""
import bilby
from gwpy.timeseries import TimeSeries
from bilby.core.prior.analytical import Sine, Cosine, Uniform, PowerLaw
from bilby.gw.prior import PriorDict, Constraint
import numpy as np
import pandas as pd 
import argparse 


parser = argparse.ArgumentParser()
parser.add_argument('--outdir',type=str,required=True)
parser.add_argument('--label',type=str,required=True)
parser.add_argument('--trigger_time',type=float,required=True)
parser.add_argument('--trigger_rank',type=int,required=True)
parser.add_argument('--detector',type=str,required=True)
parser.add_argument('--frame_file',type=str,required=True)
parser.add_argument('--channel',type=str,required=True)
args = parser.parse_args()


detector = args.detector 
outdir = args.outdir
label = args.label 

def time_domain_damped_sinusoid(time, amplitude, damping_time, frequency, phase, t0):

    plus = (
        amplitude
        * np.exp(-(time - t0)**2 / damping_time**2)
        * np.sin(2 * np.pi * frequency * (time - t0) + phase)
    )
    cross = np.zeros(len(plus))

    return {"plus": plus, "cross": cross}



trigger_time = args.trigger_time 
minimum_frequency = 11
reference_frequency = 11 
roll_off = 0.8  # Roll off duration of tukey window in seconds, default is 0.4s
duration = 8  # Analysis segment duration
post_trigger_duration = 4  # Time between trigger time and end of segment
end_time = trigger_time + post_trigger_duration
start_time = end_time - duration

psd_duration = 10 * duration
psd_start_time = start_time - psd_duration
psd_end_time = start_time

waveform = bilby.gw.waveform_generator.WaveformGenerator(
    duration=duration,
    sampling_frequency=4096.0,
    time_domain_source_model=time_domain_damped_sinusoid,
    start_time=trigger_time - 0.5*duration,
)
# We now use gwpy to obtain analysis and psd data and create the ifo_list
ifo_list = bilby.gw.detector.InterferometerList([])

ifo = bilby.gw.detector.get_empty_interferometer(detector)
data = TimeSeries.read(args.frame_file,channel=args.channel,start=int(trigger_time)-6,end=int(trigger_time)+6)
ifo.strain_data.set_from_gwpy_timeseries(data)
psd_data = TimeSeries.read(args.frame_file,channel=args.channel,start=int(psd_start_time)-1,end=int(psd_end_time)-1)
psd_alpha = 2 * roll_off / duration
psd = psd_data.psd(
        fftlength=duration, overlap=4, window=("tukey", psd_alpha), method="median"
    )
ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
        frequency_array=psd.frequencies.value, psd_array=psd.value
    )
ifo.minimum_frequency = minimum_frequency
ifo_list.append(ifo)

#logger.info("Saving data plots to {}".format(outdir))
bilby.core.utils.check_directory_exists_and_if_not_mkdir(outdir)
ifo_list.plot_data(outdir=outdir, label=label)

# We now define the prior.
# We have defined our prior distribution in a local file, GW150914.prior
# The prior is printed to the terminal at run-time.
# You can overwrite this using the syntax below in the file,
# or choose a fixed value by just providing a float value as the prior.
priors = {}
priors["t0"] = bilby.core.prior.Uniform(trigger_time-1,trigger_time+1,"t0")
priors["ra"] = bilby.core.prior.Uniform(0,2*np.pi,"ra")
priors["dec"] = Cosine(-np.pi/2,np.pi/2,"dec")
priors["amplitude"] = bilby.core.prior.LogUniform(5e-23, 500e-23, r"$h_0$")
priors["damping_time"] = bilby.core.prior.Uniform(0.01, 1, r"damping time", unit="$s$")
priors["frequency"] = bilby.core.prior.Uniform(170, 300, r"frequency", unit="Hz")
priors["phase"] = bilby.core.prior.Uniform(-np.pi / 2, np.pi / 2, r"$\phi$")
priors["psi"] = bilby.core.prior.Uniform(0,np.pi,"psi")
# In this step, we define the likelihood. Here we use the standard likelihood
# function, passing it the data and the waveform generator.
# Note, phase_marginalization is formally invalid with a precessing waveform such as IMRPhenomPv2
likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
    ifo_list,
    waveform,
    priors=priors,
    time_marginalization=True,
    phase_marginalization=True,
)

# Finally, we run the sampler. This function takes the likelihood and prior
# along with some options for how to do the sampling and how to save the data
result = bilby.run_sampler(
    likelihood,
    priors,
    sampler="dynesty",
    outdir=outdir,
    label=label,
    nlive=500,
    check_point_delta_t=600,
    check_point_plot=True,
    dlogz = 1, 
    npool=1,
)
result.plot_corner()
