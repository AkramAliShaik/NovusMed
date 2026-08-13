import numpy as np

def apply_vote_mi(tumor_prediction_volume, isolated_ct, pathology_labels=[2]):
    """
    VOTE-MI algorithm to find the slice with the maximum density of pathological nodes.
    
    Args:
        tumor_prediction_volume: 3D numpy array of GNN predictions (mapped to supervoxels).
        isolated_ct: 3D numpy array of the raw CT/MRI volume (cropped/masked).
        pathology_labels: List of label ints that represent pathology (e.g., [2] for tumor, [2, 3] for tumor/cyst).
        
    Returns:
        best_z_slice (int): Z-index of the optimal slice.
        vlm_ct_input (numpy.ndarray): 2D raw slice.
        vlm_path_mask (numpy.ndarray): 2D prediction mask.
    """
    print("Executing VOTE-MI: Intelligent Slice Selection...")
    
    # Recreate a blank 3D volume for the targeted pathology
    pathology_vol = np.zeros_like(tumor_prediction_volume)
    
    for label in pathology_labels:
        pathology_vol[tumor_prediction_volume == label] = label

    # Scan Z-Axis for highest density of abnormalities
    pathology_area_per_slice = []
    for z in range(pathology_vol.shape[0]):
        # Count non-zero pixels (any pathology)
        area = np.sum(pathology_vol[z, :, :] > 0)
        pathology_area_per_slice.append(area)

    # VOTE-MI logic: Select the Z-index with the highest amount of predicted pathology tissue
    best_z_slice = np.argmax(pathology_area_per_slice)
    max_area = pathology_area_per_slice[best_z_slice]

    if max_area == 0:
        print("VOTE-MI Warning: No pathology predictions found in the entire volume.")
        # Fallback to middle slice
        best_z_slice = pathology_vol.shape[0] // 2

    print(f"✅ VOTE-MI Selected Slice #{best_z_slice} (Contains {max_area} pathological pixels).")

    # Extract the 2D slice for Vision-Language Model (VLM)
    vlm_ct_input = isolated_ct[best_z_slice, :, :]
    vlm_path_mask = pathology_vol[best_z_slice, :, :]
    
    return best_z_slice, vlm_ct_input, vlm_path_mask
