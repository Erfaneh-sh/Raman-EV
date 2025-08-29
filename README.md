# Raman-EV
import matplotlib.pyplot as plt
import numpy as np
import os
import re
from renishawWiRE import WDFReader

import ramanspy as rp
from ramanspy.preprocessing import (
    Pipeline   as RSPipeline,
    protocols,
    despike,
    denoise,
    baseline,
    normalise,
    misc
)

# ————————————————————————————————————————————————————————————————————————
def find_saturated_spot(data_path):
    match = re.search(r'spot (\d+)', data_path)
    spot_number = match.group(1) if match else None
    pattern = r"saturate\s*=\s*([\d,\s]+)"
    match = re.search(pattern, data_path)
    if match:
        saturate_spots = match.group(1).replace(')', '').split(',')
        saturate_spots = [num.strip() for num in saturate_spots]
    return saturate_spots

def wdf_reader(file_path, class_label, saturated_spots=None):
    reader = WDFReader(file_path)
    wavenumber = reader.xdata 
    spectra = reader.spectra
    spectra = spectra.reshape(-1, spectra.shape[-1])
    if saturated_spots:
        if len(spectra) > int(saturated_spots[-1])-1:
            for i, spot in enumerate(saturated_spots):
                # print(f"Deleting saturated spot = {spot}")
                # print(spectra.shape)
                spectra = np.delete(spectra, int(spot) - 1 - i, axis=0)
    sample = {}
    sample['spectra'] = spectra
    sample['label'] = class_label   
    sample['wave_number'] = wavenumber
    sample['container'] = rp.SpectralContainer(np.array(spectra), wavenumber)

    return sample

def load_data(dataset_path):
    data = []
    for class_label in ['plain silver', 'Random nano island', 'Rectangular nano grating']:
        class_path = os.path.join(dataset_path, class_label)
        for file in os.listdir(class_path):
            file_path = os.path.join(class_path, file)
            if file_path.endswith(".wdf"):
                if "saturate" in file_path:
                    saturate_spots = find_saturated_spot(file_path)
                    data.append(wdf_reader(file_path, class_label, saturate_spots))
                else:
                    data.append(wdf_reader(file_path, class_label))
    return data

# ————————————————————————————————————————————————————————————————————————
def preprocess_data(data, raman_pipeline):
    lengths = [s['container'].spectral_data.shape[-1] for s in data]
    common_len = min(lengths)
    adjusted = []
    for s in data:
        intens = s['container'].spectral_data
        axis   = s['container'].spectral_axis
        if intens.shape[-1] > common_len:
            i2 = intens[:, :common_len]
            a2 = axis[:common_len]
        elif intens.shape[-1] < common_len:
            pad = common_len - intens.shape[-1]
            i2 = np.pad(intens, ((0,0),(0,pad)), mode='constant')
            a2 = axis
        else:
            i2, a2 = intens, axis
        adjusted.append(rp.SpectralContainer(i2, a2))

    preprocessed = raman_pipeline.apply(adjusted)
    post_lengths = [c.spectral_data.shape[-1] for c in preprocessed]
    post_common = min(post_lengths)
    final      = []
    for cont in preprocessed:
        d = cont.spectral_data
        x = cont.spectral_axis
        if d.shape[-1] > post_common:
            d2, x2 = d[:, :post_common], x[:post_common]
        elif d.shape[-1] < post_common:
            pad = post_common - d.shape[-1]
            d2 = np.pad(d, ((0,0),(0,pad)), mode='constant')
            x2 = x
        else:
            d2, x2 = d, x
        final.append(rp.SpectralContainer(d2, x2))

    processed = []
    for orig, cont in zip(data, final):
        processed.append({
            'spectra':     cont.spectral_data,
            'wave_number': cont.spectral_axis,
            'label':       orig['label'],
            'container':   cont
        })
    return processed

# ————————————————————————————————————————————————————————————————————————
def plot_first_spectra(data, dataset_name, pipeline_name, save=True):
    """
    Plot the first spectrum for all samples from dataset_name after it has 
    been preprocessed using pipeline_name.
    """

    for i, sample in enumerate(data):
        plt.figure()  # Create a new figure for each sample
        plt.plot(sample['wave_number'], sample['spectra'][0]) # Plot the first spectrum

        plt.xlabel('Wavenumber (cm⁻¹)')
        plt.ylabel('Intensity')
        plt.title(f"{dataset_name} | {pipeline_name}: First Spectrum for {sample['label']} - (Sample {i+1})")
        plt.gca().invert_xaxis()  # Invert x-axis for Raman spectra

        if save:
            safe_dataset_name = dataset_name.replace("-", "_")
            plots_dir = os.path.join(base_dir, "..", "outputs", "plots", "first_spectra", safe_dataset_name, pipeline_name)
            os.makedirs(plots_dir, exist_ok=True)
            file_path = os.path.join(plots_dir, f"{safe_dataset_name}_{pipeline_name}_sample_{i+1}_first_spectrum.png")
            plt.savefig(file_path, bbox_inches='tight')
            print(f"Saved spectrum plot to {file_path}")
            plt.close()
        else:
            plt.show()

# ————————————————————————————————————————————————————————————————————————
def plot_mean_spectra(data, dataset_name, pipeline_name, save=True):
    """
    Plot the mean spectrum for all samples from dataset_name after it has 
    been preprocessed using pipeline_name.
    """

    for i, sample in enumerate(data):
        plt.figure()  # Create a new figure for each sample
    
        # Compute the mean spectrum across all spectra in the sample
        mean_spectrum = np.mean(sample['spectra'], axis=0)
        
        plt.plot(sample['wave_number'], mean_spectrum)  # Plot the mean spectrum
        
        plt.xlabel('Wavenumber (cm⁻¹)')
        plt.ylabel('Intensity')
        plt.title(f"{dataset_name} | {pipeline_name}: Mean Spectrum for {sample['label']} - (Sample {i+1})")
        plt.gca().invert_xaxis()  # Invert x-axis for Raman spectra

        if save:
            safe_dataset_name = dataset_name.replace("-", "_")
            plots_dir = os.path.join(base_dir, "..", "outputs", "plots", "mean_spectra", safe_dataset_name, pipeline_name)
            os.makedirs(plots_dir, exist_ok=True)
            file_path = os.path.join(plots_dir, f"{safe_dataset_name}_{pipeline_name}_sample_{i+1}_mean_spectrum.png")
            plt.savefig(file_path, bbox_inches='tight')
            print(f"Saved spectrum plot to {file_path}")
            plt.close()
        else:
            plt.show()

# ————————————————————————————————————————————————————————————————————————
# Define preprocessing pipelines
pipelines = {
    # 'raw':     RSPipeline([
    # ]),
    # 'protocol_georgiev2023_P1': protocols.georgiev2023_P1(),
    # 'protocol_georgiev2023_P1_noCrop': protocols.georgiev2023_P1(fingerprint = False),
    # 'protocol_georgiev2023_P3': protocols.georgiev2023_P3(),
    # 'protocol_bergholt2016':     protocols.bergholt2016(),
    # 'optimizedP_532':     RSPipeline([
    #     misc.Cropper(region=[350, 3500]),  # focus on fingerprint region
    #     despike.WhitakerHayes(kernel_size=5),
    #     denoise.Gaussian(sigma=1.5, order=0),
    #     baseline.ASLS(lam=1e5, p=0.01, diff_order=3),
    #     normalise.MinMax(a=0, b=1)
    #  ]),
    #  'optimizedP_785':     RSPipeline([
    #      misc.Cropper(region=[350, 3500]),  # focus on fingerprint region
    #      despike.WhitakerHayes(kernel_size=5),
    #      denoise.Gaussian(sigma=1.0, order=0),
    #      baseline.ASLS(lam=1e5, p=0.1, diff_order=2),
    #      normalise.AUC()
    #  ]),
    # 'custom_1': RSPipeline([
    #   misc.Cropper(region=[600, 1800]),
    #   despike.WhitakerHayes(kernel_size=5),
    #   denoise.Gaussian(sigma=1.5, order=0),
    #   baseline.ASLS(lam=1e5, p=0.01, diff_order=3),
    #   normalise.MinMax(a=0, b=1)
    # ]),
    # 'custum_2': RSPipeline([
    #     misc.Cropper(region=[600, 1800]),  # focus on fingerprint region
    #     despike.WhitakerHayes(kernel_size=5),
    #     denoise.Gaussian(sigma=1.0, order=0),
    #     baseline.ASLS(lam=1e5, p=0.1, diff_order=2),
    #     normalise.AUC()
    # ]),
# 633 nm – medium fluorescence → moderate baseline, mild smoothing
    'p633_fingerprint': RSPipeline([
        misc.Cropper(region=[550, 1800]),
        despike.WhitakerHayes(kernel_size=5),
        denoise.Gaussian(sigma=1.2, order=0),
        baseline.ASLS(lam=1e5, p=0.03, diff_order=2),
        normalise.AUC()
    ]),
    'p633_CH': RSPipeline([
        misc.Cropper(region=[2800, 3100]),
        despike.WhitakerHayes(kernel_size=5),
        denoise.Gaussian(sigma=1.0, order=0),
        baseline.ASLS(lam=1e5, p=0.04, diff_order=2),
        normalise.MinMax(a=0, b=1)
    ]),

}
# ————————————————————————————————————————————————————————————————————————

# def new_func(__file__):
#     base_dir = os.path.dirname(os.path.abspath(__file__))

# new_func(__file__)
base_dir = r"D:\Prof. Kherani-DESKTOP-EGR2P5F-DESKTOP-EGR2P5F-DESKTOP-EGR2P5F\1-Group articles and presentations\Erfaneh\ev\scripts"

data_path = os.path.join(base_dir, "..", "data")
dataset_0_path = os.path.join(data_path, "532")
dataset_1_path = os.path.join(data_path, "633")
dataset_2_path = os.path.join(data_path, "785")

paths = [dataset_0_path, dataset_1_path]

for dataset_path in paths:
    # Get the dataset name from the path
    dataset_name = os.path.basename(dataset_path)

    for pipeline_name in pipelines:

        # Load the data
        raw_data = load_data(dataset_path)
        
        print(f"Preprocessing: Dataset={dataset_name}, Pipeline={pipeline_name}")

        # Preprocess the data
        prepped_data = preprocess_data(raw_data, pipelines[pipeline_name])

        # Plot mean spectra
        print(f"Plotting: Dataset={dataset_name}, Pipeline={pipeline_name}")
        plot_first_spectra(prepped_data, dataset_name, pipeline_name)



######### Code to try one preprocessing pipeline ########
# for dataset_path in paths:
#     # Get the dataset name from the path
#     dataset_name = os.path.basename(dataset_path)

#      # Pick pipeline
#     pipeline_name = 'EDIT'

#      # Load the data
#     raw_data = load_data(dataset_path)
    
#     print(f"Preprocessing: Dataset={dataset_name}, Pipeline={pipeline_name}")

#      # Preprocess the data
#     prepped_data = preprocess_data(raw_data, pipelines[pipeline_name])

#      # Plot mean spectra
#     print(f"Plotting: Dataset={dataset_name}, Pipeline={pipeline_name}")
#     plot_first_spectra(prepped_data, dataset_name, pipeline_name)

