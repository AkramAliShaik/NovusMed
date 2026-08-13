import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig
import nibabel as nib
import nrrd
import numpy as np
from skimage.segmentation import slic
import time

from shared_utils.graph_utils import build_rag_graph, generate_explanation_graph
from shared_utils.slice_selection import apply_vote_mi

class LiverTumorGNN(torch.nn.Module):
    def __init__(self, num_node_features=4, num_classes=4):
        super(LiverTumorGNN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 32)
        self.conv2 = GCNConv(32, 64)
        self.conv3 = GCNConv(64, num_classes)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)

def process_scan_to_graph(ct_path, mask_path):
    print("🥩 [Liver] Isolating Liver and Building Graph...")
    ct_data = nib.load(ct_path).get_fdata().astype(np.float32)
    mask_data, _ = nrrd.read(mask_path)
    
    LIVER_ID = 5
    liver_mask = (mask_data == LIVER_ID)

    # Find bounding box
    z, y, x = np.where(liver_mask)
    if len(z) == 0:
        raise ValueError("No liver (Label 5) found in the provided mask.")
        
    z_min, z_max = z.min(), z.max()
    y_min, y_max = y.min(), y.max()
    x_min, x_max = x.min(), x.max()

    ct_cropped = ct_data[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
    mask_cropped = liver_mask[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]

    # Apply liver windowing (-100 to 250 HU)
    ct_cropped = np.clip(ct_cropped, -100, 250)
    isolated_ct = ct_cropped * mask_cropped

    # 3D SLIC
    segments_3d = slic(isolated_ct, n_segments=1500, compactness=0.1,
                       spacing=(2.5, 0.78, 0.78), channel_axis=None, mask=mask_cropped)

    graph_data, node_mapping = build_rag_graph(
        segments_3d=segments_3d, 
        isolated_ct=isolated_ct, 
        gt_cropped=None, 
        is_healthy=False,
        include_size=False # Liver uses 4 features
    )
    
    # We return the original ct_data to map back to global space if needed, 
    # but the VOTE-MI logic is easier on the cropped space.
    # Return bounding box to map global coords later if needed.
    bbox = (z_min, z_max, y_min, y_max, x_min, x_max)
    
    return graph_data, isolated_ct, segments_3d, node_mapping, bbox

def execute_pipeline(ct_path, mask_path, model, device):
    """
    Executes the full pipeline for Liver.
    """
    graph_data, isolated_ct, segments_3d, node_mapping, bbox = process_scan_to_graph(ct_path, mask_path)
    
    print("🥩 [Liver] Running GNN model for segmentation...")
    with torch.no_grad():
        model.eval()
        graph_data = graph_data.to(device)
        out = model(graph_data.x, graph_data.edge_index)
        predictions = out.argmax(dim=1)
        
    # --- VOTE-MI Slice Selection ---
    tumor_pred_vol = np.zeros_like(segments_3d)
    for seg_id, py_idx in node_mapping.items():
        pred_class = predictions[py_idx].item()
        if pred_class == 2: # Liver tumor class
            tumor_pred_vol[segments_3d == seg_id] = pred_class
            
    best_z_slice, vlm_ct_input, vlm_path_mask = apply_vote_mi(
        tumor_pred_vol, 
        isolated_ct, 
        pathology_labels=[2]
    )

    # Normalize slice for VLM
    ct_normalized = (vlm_ct_input - (-100)) / (250 - (-100))
    ct_normalized = np.clip(ct_normalized, 0, 1)
    
    slice_uint8 = (ct_normalized * 255).astype(np.uint8)
    slice_rotated = np.rot90(slice_uint8)
    
    # Base RGB Image
    base_rgb = np.stack([slice_rotated] * 3, axis=-1).astype(np.float32)
    
    # Color mapping for Liver: 2: Red (Tumor)
    LABEL_COLORS = {
        2: (211, 47, 47) # Red
    }
    alpha = 0.5
    overlay = base_rgb.copy()
    
    vlm_path_mask_rotated = np.rot90(vlm_path_mask)
    for label, color in LABEL_COLORS.items():
        mask = vlm_path_mask_rotated == label
        if mask.any():
            r, g, b = color
            overlay[mask, 0] = overlay[mask, 0] * (1 - alpha) + r * alpha
            overlay[mask, 1] = overlay[mask, 1] * (1 - alpha) + g * alpha
            overlay[mask, 2] = overlay[mask, 2] * (1 - alpha) + b * alpha
            
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    
    # --- GNN Explainer ---
    print("🥩 [Liver] Running GNN Explainer...")
    explanations = []
    tumor_nodes_idx = torch.where(predictions == 2)[0]
    
    class_map = {0: 'Background', 1: 'Healthy Liver', 2: 'Liver Tumor', 3: 'Unused'}
    color_map_dict = {0: '#A0A0A0', 1: '#4CAF50', 2: '#D32F2F', 3: '#2196F3'}

    if tumor_nodes_idx.numel() > 0:
        # GNNExplainer doesn't strictly need a wrapper if it doesn't have Batchnorm, 
        # but we use the exact model structure.
        gnnexplainer_algorithm = GNNExplainer(epochs=50, lr=0.01, edge_mask_type="object")
        model_config = ModelConfig(mode="multiclass_classification", task_level="node", return_type="log_probs")
        
        explainer = Explainer(
            model=model,
            algorithm=gnnexplainer_algorithm,
            explanation_type="model",
            model_config=model_config,
            edge_mask_type="object",
            node_mask_type="attributes"
        )
        
        # Attach labels to graph_data for plotting
        graph_data.y = predictions
        
        for node_idx in tumor_nodes_idx[:3]:
            try:
                explanation = explainer(graph_data.x, graph_data.edge_index, index=node_idx.item())
                
                label_int = predictions[node_idx].item()
                node_type_name = class_map.get(label_int, f"Class {label_int}")
                
                graph_fig = generate_explanation_graph(
                    explanation, graph_data, node_idx.item(), node_type_name, color_map_dict, class_map, threshold=0.1
                )
                
                explanations.append({
                    'node_idx': node_idx.item(),
                    'prediction': label_int,
                    'edge_mask': explanation.edge_mask,
                    'explanation': explanation,
                    'graph_fig': graph_fig
                })
            except Exception as e:
                print(f"Could not explain node {node_idx}: {e}")
                continue

    # --- Classification Summary ---
    node_counts = predictions.cpu().unique(return_counts=True)
    summary_lines = ["**GNN Classification Summary (by Supervoxel Count):**"]
    tumor_nodes = 0
    total_nodes = graph_data.num_nodes

    for label, count in zip(node_counts[0], node_counts[1]):
        label_int = label.item()
        count_int = count.item()
        class_name = class_map.get(label_int, f'Class {label_int}')
        percentage = (count_int / total_nodes) * 100
        summary_line = f"- {class_name:<20}: {count_int} nodes ({percentage:.2f}%)"
        summary_lines.append(summary_line)
        if label_int == 2:
            tumor_nodes += count_int
            
    summary_lines.append("---")
    summary_lines.append(f"**Total Tumor Nodes: {tumor_nodes} ({ (tumor_nodes / total_nodes) * 100:.2f}%)**")
    text_summary = "\n".join(summary_lines)

    return text_summary, overlay, explanations, tumor_nodes > 0
