#!/usr/bin/env python3
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from pycbc.frame import read_frame
from pycbc.filter import highpass, resample_to_delta_t
from gwpy.timeseries import TimeSeries

gwf_file = "L1.gwf"
channel   = "L1:INJ"
gps       = 1242443046.35254


print("Reading and preprocessing strain...")
strain = read_frame(gwf_file, channel)
strain = highpass(strain, 20.0)
strain = resample_to_delta_t(strain, 1.0/1024)

hdata = TimeSeries(strain.numpy(), sample_rate=strain.sample_rate, epoch=strain.start_time)
print("Converted to GWPy TimeSeries.")


#print("Computing zoomed Q-transform...")
plt.figure()
hq_zoom = hdata.q_transform(frange=(100, 400), qrange=(80, 110), outseg=(gps-3, gps+1))
plot = hq_zoom.plot()
plot.colorbar(label="Normalised energy")
ax = plot.gca()
ax.set_epoch(gps)
ax.set_yscale("log")
plt.title("Q-transform around GPS {:.1f}".format(gps))
plt.show()
#print("All Q-transform plots completed.")
print("Done.")

