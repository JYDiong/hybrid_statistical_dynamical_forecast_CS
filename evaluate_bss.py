# -*- coding: utf-8 -*-
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dask.distributed import Client
import xarray as xr

def main():
    # Start Dask client
    client = Client()
    print(client)

if __name__ == "__main__":
    # 1️⃣ Start Dask distributed client
    client = Client(n_workers=12, threads_per_worker=2, memory_limit="10GB")
    print(client)  # Shows dashboard info

# 1. load the training
ds_obs = xr.open_dataset('p95_precip_historical_events_new.nc')
# Clean the variable name for easier use
obs_events = ds_obs['__xarray_dataarray_variable__'].values 
clim_rate = obs_events.mean() # This is our baseline (e.g., 0.13)

# 2. Load the hybrid forecast 
hybrid_probs = np.load('part2_hybrid_probs_daily_new.npy')

# 3. GENERATE THE SIMULATED FORECAST USING GEFS Precipitation
# We must use the same 95th percentile logic to define 'events' in the model
print('start reading file....')
ds_gefs_pr = xr.open_mfdataset('../Storage/tigge_precip/*.grib', engine='cfgrib', combine='nested', concat_dim='init_time', chunks={"init_time":-1, "number":-1,"latitude":200, "longitude":200})

from shapely.geometry import Polygon, Point

# --- PM polygon ---
peninsula_polygon = Polygon([
    (103, 1.5),
    (102, 2),   # muar
    (100.5, 4),  # Selangor
    (99.5, 7),  #northwest
    (102, 7), # northeast
    (104, 5),  #pahang
    (103.5, 3), #Eastcoast johore
    (104.5, 1.5), 
    (103, 1.5)
])

lon2d, lat2d = np.meshgrid(
    ds_gefs_pr.longitude.values,
    ds_gefs_pr.latitude.values
)

mask = np.zeros_like(lon2d)

for i in range(lat2d.shape[0]):
    for j in range(lon2d.shape[1]):
        point = Point(lon2d[i, j], lat2d[i, j])
        if peninsula_polygon.contains(point):
            mask[i, j] = 1

peninsula_mask = xr.DataArray(
    mask,
    coords={
        "latitude": ds_gefs_pr.latitude,
        "longitude": ds_gefs_pr.longitude
    },
    dims=["latitude", "longitude"]
)

masked_precip = ds_gefs_pr.where(peninsula_mask == 1)

#ds_gefs_pr_masked=masked_precip.copy()

ds_gefs_pr_masked=masked_precip.sel(latitude=slice(7,1),longitude=slice(99,105))

ds_gefs_pr_masked=ds_gefs_pr_masked.chunk({"init_time":-1,"number":-1})

# Calculate the 95th percentile of GEFS across the ensemble and time
# This accounts for model intensity bias 
print('calculate threshold')
thresh_95_gefs = ds_gefs_pr_masked['tp'].quantile(0.95, dim=['init_time', 'number'])
#thresh_95_gefs = tp.quantile(0.95, dim=['init_time', 'number'])

# Identify 'Simulated Events' using the Model's own threshold
try:
    # This identifies land based on where the threshold map has data
    land_mask_gefs = thresh_95.notnull().compute()
except Exception:
    # Fallback: identify land from the GEFS rainfall data itself
    land_mask_gefs = ds_gefs_pr['tp'].isel(init_time=0, number=0, step=0).notnull().compute()

total_land_pixels_gefs = int(land_mask_gefs.sum())
sim_exceedance = (ds_gefs_pr_masked['tp'] > thresh_95_gefs).sum(dim=['latitude', 'longitude'])
regional_coverage = sim_exceedance / total_land_pixels_gefs 

# Define the event (5% coverage as per our criteria)
sim_events = (regional_coverage >= 0.05).astype(int)

# Probabilistic forecast: Ensemble Mean
simulated_probs = sim_events.mean(dim='number')

from dask.diagnostics import ProgressBar
print('Calculate simulated_probs')

with ProgressBar():
   simulated_probs=simulated_probs.compute()

simulated_probs=simulated_probs.values

print('Valid time...')

with ProgressBar():
    valid_times = (ds_gefs_pr['init_time'] + ds_gefs_pr['valid_time']).compute()

# SETUP DIMENSIONS AND BASICS
# n_leads is the number of lead-time steps (e.g., 6 days) [cite: 123, 402]
n_leads = hybrid_probs.shape[1]
n_days = hybrid_probs.shape[0]

# pi_1 is the prior (climatological) probability of a heavy rain event 
# Derived from the fraction of days an event occurs in the training record
pi_1 = clim_rate 

# DEFINE THE OBS_MATRIX
# This aligns observed events with forecast valid times [cite: 393, 409]
obs_matrix = np.full(((n_days, n_leads)),np.nan)

obs_date_map = {pd.Timestamp(date).floor('D'): idx for idx, date in enumerate(ds_obs.time.values)}

n_leads = min(hybrid_probs.shape[1], simulated_probs.shape[1], obs_matrix.shape[1])

# Ensure valid_times is accessed correctly based on its dimensions

for d in range(n_days):
    for l in range(n_leads):
        try:
            # Try 2D indexing first [d, l]. If valid_times has an ensemble dim, use [d, 0, l]
            if valid_times.ndim == 3:
                t_val = valid_times[d, 0, l].values
            else:
                t_val = valid_times[d, l].values
                
            target_date = pd.Timestamp(t_val).floor('D')
            print(target_date)
            
            # Match forecast day to the IMERG event indicator
            obs_matrix[d, l] = ds_obs['__xarray_dataarray_variable__'].sel(time=target_date).item()
        except (KeyError, IndexError):
            obs_matrix[d, l] = np.nan
print('calculating bss...')
def get_bss(forecast, obs, clim):
    """
    Calculates Brier Skill Score relative to climatology.
    """

    # 
    forecast = np.asarray(forecast)
    obs = np.asarray(obs)

    # Remove NaN values where observations might be missing
    mask = ~np.isnan(obs)

    if mask.sum()== 0:
        return np.nan

    f, o = forecast[mask], obs[mask]
    
    # Brier Score: Mean squared error of probabilities
    bs = np.mean((f - o)**2)
    # Climatology Brier Score 
    bs_clim = np.mean((clim - o)**2)
    
    if bs_clim > 0:
        return float(1-(bs/bs_clim))
    else:
        return np.nan
    #return 1 - (bs / bs_clim) if bs_clim > 0 else 0

print('Generating skill scres per lead time ...')
# Generate Skill Scores per Lead Time
hybrid_bss = [get_bss(hybrid_probs[:, l], obs_matrix[:, l], pi_1) for l in range(n_leads)]
simulated_bss = [get_bss(simulated_probs[:, l], obs_matrix[:, l], pi_1) for l in range(n_leads)]


print('Plotting ....')
# Plotting 
hybrid_bss=np.array(hybrid_bss)
simulated_bss=np.array(simulated_bss)

plt.figure(figsize=(8, 5))
print('Plot hybrid')
plt.plot(range(1, n_leads+1), hybrid_bss, 'k-o', label='Hybrid (Cold Surge)')
print('Plot simulated bss')
plt.plot(range(1, n_leads+1), simulated_bss, 'b-o', label='Simulated (GEFS Raw)')
plt.axhline(0, color='gray', linestyle='--')
plt.ylabel('Brier Skill Score (BSS)')
plt.xlabel('Lead Time (days)')
plt.title('Hybrid vs Simulated Forecast Skill')
plt.legend()
plt.savefig('bss_new.png', dpi=300)

