import rasterio
import matplotlib.pyplot as plt
import numpy as np

# Update these paths to match your system
b02_path = r"A:\Main Project\Satellite_SR\data\City1_T43PGQ\S2B_MSIL2A_20251213T051119_N0511_R019_T43PGQ_20251213T071206\S2B_MSIL2A_20251213T051119_N0511_R019_T43PGQ_20251213T071206.SAFE\GRANULE\L2A_T43PGQ_A045805_20251213T052354\IMG_DATA\R10m\T43PGQ_20251213T051119_B02_10m.jp2"
b03_path = r"A:\Main Project\Satellite_SR\data\City1_T43PGQ\S2B_MSIL2A_20251213T051119_N0511_R019_T43PGQ_20251213T071206\S2B_MSIL2A_20251213T051119_N0511_R019_T43PGQ_20251213T071206.SAFE\GRANULE\L2A_T43PGQ_A045805_20251213T052354\IMG_DATA\R10m\T43PGQ_20251213T051119_B03_10m.jp2"
b04_path = r"A:\Main Project\Satellite_SR\data\City1_T43PGQ\S2B_MSIL2A_20251213T051119_N0511_R019_T43PGQ_20251213T071206\S2B_MSIL2A_20251213T051119_N0511_R019_T43PGQ_20251213T071206.SAFE\GRANULE\L2A_T43PGQ_A045805_20251213T052354\IMG_DATA\R10m\T43PGQ_20251213T051119_B04_10m.jp2"

# Read bands
with rasterio.open(b02_path) as src:
    b02 = src.read(1)

with rasterio.open(b03_path) as src:
    b03 = src.read(1)

with rasterio.open(b04_path) as src:
    b04 = src.read(1)

# Print shape info
print("B02 shape:", b02.shape)
print("B03 shape:", b03.shape)
print("B04 shape:", b04.shape)

# Verify alignment
assert b02.shape == b03.shape == b04.shape, "Band shapes do not match!"

print("✅ All RGB bands are aligned and have identical dimensions")

# Quick visualization (normalized for display only)
def normalize_for_display(band):
    p2, p98 = np.percentile(band, (2, 98))
    return np.clip((band - p2) / (p98 - p2), 0, 1)

def downsample(band, factor=10):
    return band[::factor, ::factor]


plt.figure(figsize=(15, 4))

plt.subplot(1, 3, 1)
plt.imshow(normalize_for_display(downsample(b02)), cmap="gray")
plt.title("B02 (Blue)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(normalize_for_display(downsample(b03)), cmap="gray")
plt.title("B03 (Green)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(normalize_for_display(downsample(b04)), cmap="gray")
plt.title("B04 (Red)")
plt.axis("off")

plt.show()
