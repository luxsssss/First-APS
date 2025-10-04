import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import configparser
import os
from pycbc.psd.read import from_txt
from pycbc.noise import noise_from_psd
from pycbc.detector import Detector
from pycbc.types import TimeSeries
from pycbc.frame.frame import write_frame
import shutil


parser = argparse.ArgumentParser(description='inject sine-gaussians into noise and save it in frame files.')
parser.add_argument('--ra', type=float, required=True, help='Right Ascension')
parser.add_argument('--dec', type=float, required=True, help='Declination')
parser.add_argument('--pol', type=float, required=True, help='Polarisation')
parser.add_argument('--inc', type=float, required=True, help="Inclination")
parser.add_argument('--amp', type=float, required=True, help='Amplitude')
parser.add_argument('--tau', type=float, required=True, help='Tau')
parser.add_argument('--freq', type=float, required=True, help='Frequency')
parser.add_argument('--dir_name', type=str, required=True, help='Directory name')
parser.add_argument('--Q', type=str, required=True, help="Q")

args = parser.parse_args()

def sine_gaussian_pulse(t,t0,tau,i,A,f):
    sine = np.sin(2*np.pi*f*(t-t0))
    cosine = np.cos(2*np.pi*f*(t-t0))
    gaussian = np.exp(-0.5*((t-t0)/(tau))**2)
    hplus = A*0.5*(1+np.cos(i)**2)*gaussian*cosine
    hcross = A*np.cos(i)*gaussian*sine
    return hplus, hcross


detectors = ["H1","L1"]

psds = {
    "H1": from_txt(filename="aligo_O3actual_H1.txt", length=19961, delta_f=0.25, low_freq_cutoff=10, is_asd_file=True),
    "L1": from_txt(filename="aligo_O3actual_L1.txt", length=19961, delta_f=0.25, low_freq_cutoff=10, is_asd_file=True)
}


data_duration = 200
t0 = 1242442967.0
delta_t = 1/4096.0
times = np.arange(start=t0-0.5*data_duration,
                  stop=t0+0.5*data_duration,step=delta_t)


ra = args.ra
dec = args.dec
pol = args.pol

A = args.amp
tau = args.tau
f = args.freq
Q = args.Q
inc = args.inc

signal_type = "Q{}f{}".format(int(Q),int(f))

dir_name = args.dir_name

if not(os.path.isdir(dir_name)):
    os.mkdir(dir_name)

det_ref = Detector("H1")

exact_injection_times = {}

for ifo in detectors:
    d = Detector(ifo)
    dt = d.time_delay_from_detector(det_ref, ra, dec, t0)
    exact_injection_times[ifo] = t0 + dt
    print("Signal arrives at {} at {} relative to H1".format(ifo,dt))


for detector in detectors:
    d = Detector(detector)
    psd = psds[detector]
    noise = noise_from_psd(length=int(data_duration/delta_t), delta_t=delta_t, psd=psd)
    noise.start_time = t0 - 0.5*data_duration
    fp, fc = d.antenna_pattern(ra, dec, pol, t0)
    print(fp,fc)
    hp,hc = sine_gaussian_pulse(t=noise.sample_times,t0=exact_injection_times[detector],tau=tau,i=inc,A=A,f=f)
    hp = TimeSeries(hp, delta_t=delta_t, epoch=t0-0.5*data_duration)
    hc = TimeSeries(hc, delta_t=delta_t, epoch=t0-0.5*data_duration)
    h = fp*hp + fc*hc 
    data = noise + h

    plt.figure()
    plt.plot(h.sample_times,h,color="blue")
    plt.xlim(t0-1,t0+1)
    plt.grid()
    plt.xlabel("time")
    plt.ylabel("strain")
    plt.title("{}:Waveform".format(detector))
    plt.savefig("./{}/{}_waveform.png".format(dir_name,detector))
    #plt.show()

    plt.figure()
    plt.plot(data.sample_times,data,color="pink",label="data")
    plt.plot(h.sample_times,h,color="blue",label="waveform")
    plt.xlim(t0-10,t0+10)
    plt.grid()
    plt.xlabel("time")
    plt.ylabel("strain")
    plt.title("{}:Full data and waveform".format(detector))
    plt.legend()
    plt.savefig("./{}/{}_data_and_waveform.png".format(dir_name,detector))
    #plt.show()


    

    # # The following is for checking whether the signal is really injected or not 
    # X = data - noise 
    # plt.figure()
    # plt.grid()
    # plt.plot(X.sample_times,X)
    # plt.xlim(t0-0.5,t0+0.5)
    # plt.show()

    write_frame("./{}/{}.gwf".format(dir_name,detector), "{}:INJ".format(detector), data)



file_open = open("./{}/injected_parameters.txt".format(dir_name), "w")
file_open.write("RA = {}. \nDEC = {}. \nINC = {}. \nPOL = {}. \nAMP = {}. \nTAU = {}. \nFREQ = {}".format(ra,dec,inc,pol,A,tau,f))
file_open.close()



    

