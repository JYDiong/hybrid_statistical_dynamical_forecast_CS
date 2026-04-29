# -*- coding: utf-8 -*-
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs

dsv=xr.open_mfdataset('../Storage/data/v925_*.nc')

ds_gpm=xr.open_mfdataset('../Storage/GPM_daily/*nc4')

#with this we assign ND to the next year 
season_year = xr.where(ds_gpm.time.dt.month >= 11,ds_gpm.time.dt.year + 1,ds_gpm.time.dt.year)

# seasonal rainfall NDJFM
ndjfm=[11,12,1,2,3]
ds_gpm_NDJFM=ds_gpm.where(((ds_gpm['time'].dt.month.isin(ndjfm))),drop=True)

#Seasonal total rainfall (NDJFM)
ds_gpm_ndjfm = ds_gpm_NDJFM.assign_coords(season_year=season_year.sel(time=ds_gpm_NDJFM.time))

seasonal_total = (ds_gpm_ndjfm.groupby('season_year').sum(dim='time'))

# 4. FILTER SEASON for wind
v_era5_ndjfm = dsv.sel(time=dsv.time.dt.month.isin(ndjfm))
v_era5_ndjfm = v_era5_ndjfm.assign_coords(season_year=season_year.sel(time=v_era5_ndjfm.time))

# Extracting meridional wind for surge index
v_msi = v_era5_ndjfm.sel(lon=slice(110, 117.5)).sel(lat=15, method='nearest').mean(dim='lon')

from dask.diagnostics import ProgressBar

with ProgressBar():
    v1_msi=v_msi.compute()

surge=v1_msi.where(v1_msi['v']<-8, drop=True)

surge_date=surge['time']

gpm_surge=ds_gpm_ndjfm.where(((ds_gpm_ndjfm['time'].isin(surge_date))),drop=True)

surge_total = (gpm_surge.groupby('season_year').sum(dim='time'))

surge_mean = surge_total.precipitation.mean(dim='season_year')

#seasonal mean
seasonal_mean = seasonal_total.precipitation.mean(dim='season_year')
surge_mean = surge_total.precipitation.mean(dim='season_year')

### Intensity
### Get the length of the day
ndjfm_days=(ds_gpm_ndjfm.time.groupby('season_year').count().mean().item())
surge_days=(surge.time.groupby('season_year').count().mean().item())
seasonal_mean_mmday=seasonal_mean/ndjfm_days
surge_mean_mmday=surge_mean/surge_days

## maskout seasonal mean rainfall than is near zero or zero. So we only take precip>1mm
seasonal_mean_masked=seasonal_mean.where(seasonal_mean>1)
seasonal_mean_mmday_masked=seasonal_mean_mmday.where(seasonal_mean_mmday>1)

fraction_precip=(surge_mean/seasonal_mean_masked)

fraction_intensity=(surge_mean_mmday/seasonal_mean_mmday_masked)

from dask.diagnostics import ProgressBar

with ProgressBar():
    seasonal_mean_comp=seasonal_mean.compute()

from dask.diagnostics import ProgressBar

with ProgressBar():
    surge_mean_comp=surge_mean.compute()

from dask.diagnostics import ProgressBar

with ProgressBar():
    fraction_precip_comp=fraction_precip.compute()

print('start plotting ...')
import matplotlib.colors as mcolors

map_projection=ccrs.PlateCarree()

fig,ax=plt.subplots(1,3, subplot_kw={'projection': map_projection})

# Create a white-to-blue colormap
white_to_blue = mcolors.LinearSegmentedColormap.from_list(
    "white_blue", ["white", "blue"]
)

ax[0].set_extent([95,120,0,15])
lon=surge_mean_comp.lon
lat=surge_mean_comp.lat
sea_precipT=seasonal_mean_comp.T
#sea_precipT=sea_precip.T/151

searain=ax[0].contourf(lon,lat, sea_precipT, cmap=white_to_blue, extend='max',transform=map_projection)
ax[0].coastlines(linewidth=0.5)
ax[0].set_title("(a) NDJFM", fontsize=6, loc="center")
# Add colorbar
cbar = plt.colorbar(searain, ax=ax[0], orientation='horizontal', shrink=0.8, pad=0.05)
cbar.set_label("mm",fontsize=6)
cbar.ax.tick_params(labelsize=4)

ax[1].set_extent([95,120,0,15])
lon=surge_mean_comp.lon
lat=surge_mean_comp.lat
surge_precipT=surge_mean_comp.T
#surge_precipT=surge_precip.T/151

surgerain=ax[1].contourf(lon,lat, surge_precipT, cmap=white_to_blue, extend='max', transform=map_projection)
ax[1].coastlines(linewidth=0.5)
ax[1].set_title("(b) Cold Surge", fontsize=6, loc="center")
# Add colorbar
cbar = plt.colorbar(surgerain, ax=ax[1], orientation='horizontal', shrink=0.8, pad=0.05)
cbar.set_label("mm", fontsize=6)
cbar.ax.tick_params(labelsize=4)

ax[2].set_extent([95,120,0,15])
lon=surge_mean_comp.lon
lat=surge_mean_comp.lat
precip=fraction_precip_comp
precipT=precip.T*100

rain = ax[2].contourf(lon, lat, precipT, cmap='gist_rainbow', transform=map_projection)
ax[2].coastlines(linewidth=0.5)
ax[2].set_title("(c) Fraction", fontsize=6, loc="center")
# Add colorbar
cbar = plt.colorbar(rain, ax=ax[2], orientation='horizontal', shrink=0.8, pad=0.05)
cbar.set_label("Fraction (%)", fontsize=6)
cbar.ax.tick_params(labelsize=4)

# Add gridlines with labels
gl_1 = ax[0].gridlines(draw_labels=True, crs=ccrs.PlateCarree(),
                  linewidth=0.5, color='gray', alpha=0.7, linestyle='--')

gl_1.top_labels = False   # no labels on top
gl_1.right_labels = False # no labels on right
gl_1.xlabel_style = {'size': 5, 'color': 'black'}
gl_1.ylabel_style = {'size': 5, 'color': 'black'}

# Add gridlines with labels
gl_2 = ax[1].gridlines(draw_labels=True, crs=ccrs.PlateCarree(),
                  linewidth=0.5, color='gray', alpha=0.7, linestyle='--')

gl_2.top_labels = False   # no labels on top
gl_2.right_labels = False # no labels on right
gl_2.left_labels= False
gl_2.xlabel_style = {'size': 5, 'color': 'black'}

# Add gridlines with labels
gl_3 = ax[2].gridlines(draw_labels=True, crs=ccrs.PlateCarree(),
                  linewidth=0.5, color='gray', alpha=0.7, linestyle='--')

gl_3.top_labels = False   # no labels on top
gl_3.right_labels = False # no labels on right
gl_3.left_labels= False
gl_3.xlabel_style = {'size': 5, 'color': 'black'}

plt.savefig('sea_climo_cold_surge_fraction.png', dpi=300, bbox_inches="tight")
print('Done plotting cold surge fraction')

from dask.diagnostics import ProgressBar

with ProgressBar():
    seasonal_mean_mmday_comp=seasonal_mean_mmday.compute()

from dask.diagnostics import ProgressBar

with ProgressBar():
    surge_mean_mmday_comp=surge_mean_mmday.compute()

from dask.diagnostics import ProgressBar

with ProgressBar():
    fraction_intensity_comp=fraction_intensity.compute()

print('start plotting...')
import matplotlib.colors as mcolors

map_projection=ccrs.PlateCarree()

fig,ax=plt.subplots(1,3, subplot_kw={'projection': map_projection})

# Create a white-to-blue colormap
white_to_blue = mcolors.LinearSegmentedColormap.from_list(
    "white_blue", ["white", "blue"]
)

ax[0].set_extent([95,120,0,15])
lon=surge_mean_comp.lon
lat=surge_mean_comp.lat
sea_precipT=seasonal_mean_mmday_comp.T
#sea_precipT=sea_precip.T/151

searain=ax[0].contourf(lon,lat, sea_precipT, cmap=white_to_blue, extend='max',transform=map_projection)
ax[0].coastlines(linewidth=0.5)
ax[0].set_title("(a) NDJFM", fontsize=6, loc="center")
# Add colorbar
cbar = plt.colorbar(searain, ax=ax[0], orientation='horizontal', shrink=0.8, pad=0.05)
cbar.set_label("mm/day",fontsize=6)
cbar.ax.tick_params(labelsize=4)

ax[1].set_extent([95,120,0,15])
lon=surge_mean.lon
lat=surge_mean.lat
surge_precipT=surge_mean_mmday_comp.T
#surge_precipT=surge_precip.T/151

surgerain=ax[1].contourf(lon,lat, surge_precipT, cmap=white_to_blue, extend='max', transform=map_projection)
ax[1].coastlines(linewidth=0.5)
ax[1].set_title("(b) Cold Surge", fontsize=6, loc="center")
# Add colorbar
cbar = plt.colorbar(surgerain, ax=ax[1], orientation='horizontal', shrink=0.8, pad=0.05)
cbar.set_label("mm/day", fontsize=6)
cbar.ax.tick_params(labelsize=4)

ax[2].set_extent([95,120,0,15])
lon=surge_mean.lon
lat=surge_mean.lat
precip=fraction_intensity_comp
precipT=precip.T*100

rain = ax[2].contourf(lon, lat, precipT, cmap='gist_rainbow', transform=map_projection)
ax[2].coastlines(linewidth=0.5)
ax[2].set_title("(c) Intensity Ratio", fontsize=6, loc="center")
# Add colorbar
cbar = plt.colorbar(rain, ax=ax[2], orientation='horizontal', shrink=0.8, pad=0.05)
cbar.set_label("Ratio (%)", fontsize=6)
cbar.ax.tick_params(labelsize=4)

# Add gridlines with labels
gl_1 = ax[0].gridlines(draw_labels=True, crs=ccrs.PlateCarree(),
                  linewidth=0.5, color='gray', alpha=0.7, linestyle='--')

gl_1.top_labels = False   # no labels on top
gl_1.right_labels = False # no labels on right
gl_1.xlabel_style = {'size': 5, 'color': 'black'}
gl_1.ylabel_style = {'size': 5, 'color': 'black'}

# Add gridlines with labels
gl_2 = ax[1].gridlines(draw_labels=True, crs=ccrs.PlateCarree(),
                  linewidth=0.5, color='gray', alpha=0.7, linestyle='--')

gl_2.top_labels = False   # no labels on top
gl_2.right_labels = False # no labels on right
gl_2.left_labels= False
gl_2.xlabel_style = {'size': 5, 'color': 'black'}

# Add gridlines with labels
gl_3 = ax[2].gridlines(draw_labels=True, crs=ccrs.PlateCarree(),
                  linewidth=0.5, color='gray', alpha=0.7, linestyle='--')

gl_3.top_labels = False   # no labels on top
gl_3.right_labels = False # no labels on right
gl_3.left_labels= False
gl_3.xlabel_style = {'size': 5, 'color': 'black'}

plt.savefig('sea_climo_cold_surge_fraction_intensity.png', dpi=300, bbox_inches="tight")
print('Done plotting cold surge fraction intensity')


from dask.diagnostics import ProgressBar

ds_gpm_ndjfm = ds_gpm_ndjfm.chunk(dict(time=-1))

# 95th percentile rainfall per grid
p95 = ds_gpm_ndjfm.precipitation.quantile(
    0.95,
    dim='time'
)

with ProgressBar():
    p95_comp = p95.compute()

# Extreme rainfall mask
extreme = ds_gpm_ndjfm.precipitation > p95

# Total extreme rainfall
extreme_total = (
    ds_gpm_ndjfm.precipitation
    .where(extreme)
    .groupby('season_year')
    .sum(dim='time')
)

# Extreme rainfall during cold surge
extreme_surge = (
    ds_gpm_ndjfm.precipitation
    .where(extreme)
    .where(ds_gpm_ndjfm['time'].isin(surge_date))
)

extreme_surge_total = (
    extreme_surge
    .groupby('season_year')
    .sum(dim='time')
)

extreme_mean = extreme_total.mean(dim='season_year')

extreme_surge_mean = extreme_surge_total.mean(dim='season_year')

# Mask small rainfall
extreme_mean_masked = extreme_mean.where(extreme_mean > 1)

fraction_extreme = (
    extreme_surge_mean /
    extreme_mean_masked
)

with ProgressBar():
    extreme_mean_comp = extreme_mean.compute()

with ProgressBar():
    extreme_surge_mean_comp = extreme_surge_mean.compute()

with ProgressBar():
    fraction_extreme_comp = fraction_extreme.compute()

import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import matplotlib.pyplot as plt

map_projection = ccrs.PlateCarree()

fig, ax = plt.subplots(
    1,
    3,
    subplot_kw={'projection': map_projection}
)

# White to blue colormap
white_to_blue = mcolors.LinearSegmentedColormap.from_list(
    "white_blue",
    ["white", "blue"]
)

#######################################
# (a) Extreme rainfall (All NDJFM)
#######################################

ax[0].set_extent([95,120,0,15])

lon = extreme_mean_comp.lon
lat = extreme_mean_comp.lat

precipT = extreme_mean_comp.T

rain1 = ax[0].contourf(
    lon,
    lat,
    precipT,
    cmap=white_to_blue,
    extend='max',
    transform=map_projection
)

ax[0].coastlines(linewidth=0.5)

ax[0].set_title(
    "(a) Extreme Rainfall (NDJFM)",
    fontsize=6,
    loc="center"
)

cbar = plt.colorbar(
    rain1,
    ax=ax[0],
    orientation='horizontal',
    shrink=0.8,
    pad=0.05
)

cbar.set_label(
    "mm",
    fontsize=6
)

cbar.ax.tick_params(labelsize=4)

#######################################
# (b) Extreme rainfall during surge
#######################################

ax[1].set_extent([95,120,0,15])

precipT = extreme_surge_mean_comp.T

rain2 = ax[1].contourf(
    lon,
    lat,
    precipT,
    cmap=white_to_blue,
    extend='max',
    transform=map_projection
)

ax[1].coastlines(linewidth=0.5)

ax[1].set_title(
    "(b) Cold Surge Extreme",
    fontsize=6,
    loc="center"
)

cbar = plt.colorbar(
    rain2,
    ax=ax[1],
    orientation='horizontal',
    shrink=0.8,
    pad=0.05
)

cbar.set_label(
    "mm",
    fontsize=6
)

cbar.ax.tick_params(labelsize=4)

#######################################
# (c) Fraction of extreme rainfall
#######################################

ax[2].set_extent([95,120,0,15])

precip = fraction_extreme_comp

precipT = precip.T * 100

rain3 = ax[2].contourf(
    lon,
    lat,
    precipT,
    cmap='gist_rainbow',
    transform=map_projection
)

ax[2].coastlines(linewidth=0.5)

ax[2].set_title(
    "(c) Fraction of Extreme",
    fontsize=6,
    loc="center"
)

cbar = plt.colorbar(
    rain3,
    ax=ax[2],
    orientation='horizontal',
    shrink=0.8,
    pad=0.05
)

cbar.set_label(
    "Fraction (%)",
    fontsize=6
)

cbar.ax.tick_params(labelsize=4)

#######################################
# Gridlines (same as your style)
#######################################

gl_1 = ax[0].gridlines(
    draw_labels=True,
    crs=ccrs.PlateCarree(),
    linewidth=0.5,
    color='gray',
    alpha=0.7,
    linestyle='--'
)

gl_1.top_labels = False
gl_1.right_labels = False

gl_1.xlabel_style = {'size': 5}
gl_1.ylabel_style = {'size': 5}

gl_2 = ax[1].gridlines(
    draw_labels=True,
    crs=ccrs.PlateCarree(),
    linewidth=0.5,
    color='gray',
    alpha=0.7,
    linestyle='--'
)

gl_2.top_labels = False
gl_2.right_labels = False
gl_2.left_labels = False

gl_2.xlabel_style = {'size': 5}

gl_3 = ax[2].gridlines(
    draw_labels=True,
    crs=ccrs.PlateCarree(),
    linewidth=0.5,
    color='gray',
    alpha=0.7,
    linestyle='--'
)

gl_3.top_labels = False
gl_3.right_labels = False
gl_3.left_labels = False

gl_3.xlabel_style = {'size': 5}

#######################################
# Save
#######################################

plt.savefig(
    'sea_extreme_cold_surge_fraction.png',
    dpi=300,
    bbox_inches="tight"
)



