from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
dest=root/'kitakyushu'
with zipfile.ZipFile(root.parent/'kitakyushu_reproduction_bundle.zip') as z:
    for item in z.namelist():
        if item.startswith('frozen_2022_test_once/'):
            continue  # Generate forecasts from the 2021 settings instead of loading summary files.
        if (dest/item).exists():
            continue
        z.extract(item,dest)
print('Prepared',dest)
