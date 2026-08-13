import torch
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from skimage.measure import regionprops
from skimage import graph
from scipy import stats
import time
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, to_networkx
import matplotlib.patches as mpatches

def build_rag_graph(segments_3d, isolated_ct, gt_cropped, is_healthy=False, include_size=False):
    """
    Universal RAG building for SLIC supervoxels.
    Extracts mean intensity and normalized 3D coordinates as features.
    Can optionally include 'size' as a feature for the Brain model.
    
    Returns:
        graph_data (Data): PyTorch Geometric Data object.
        node_mapping (dict): Maps SLIC segment ID to PyTorch node index.
    """
    print("Building Regional Adjacency Graph (RAG)...")
    rag = graph.rag_mean_color(isolated_ct, segments_3d)
    
    node_features = []
    node_labels = []
    node_mapping = {}

    props = regionprops(segments_3d, intensity_image=isolated_ct)
    
    for idx, prop in enumerate(props):
        segment_id = prop.label
        node_mapping[segment_id] = idx
        
        # Features: [Mean Intensity, Z, Y, X] (and optionally size)
        mean_intensity = prop.intensity_mean
        z, y, x = prop.centroid
        
        # Normalize coordinates
        norm_z = z / isolated_ct.shape[0] if isolated_ct.shape[0] > 0 else 0
        norm_y = y / isolated_ct.shape[1] if isolated_ct.shape[1] > 0 else 0
        norm_x = x / isolated_ct.shape[2] if isolated_ct.shape[2] > 0 else 0
        
        if include_size:
            size = float(prop.area)
            node_features.append([mean_intensity, size, z, y, x]) # Brain used raw coordinates and size
        else:
            node_features.append([mean_intensity, norm_z, norm_y, norm_x])

        if not is_healthy and gt_cropped is not None:
            # Ground Truth Label Assignment
            gt_voxels = gt_cropped[segments_3d == segment_id]
            if len(gt_voxels) > 0:
                mode_label = stats.mode(gt_voxels, keepdims=False).mode
                # Fallback for scalar mode
                if isinstance(mode_label, (list, np.ndarray)):
                    mode_label = mode_label[0]
                node_labels.append(int(mode_label))
            else:
                node_labels.append(0)
        else:
            node_labels.append(0)

    x_tensor = torch.tensor(node_features, dtype=torch.float)
    y_tensor = torch.tensor(node_labels, dtype=torch.long) if gt_cropped is not None else None

    # Edge creation
    edge_list = []
    for u, v in rag.edges():
        if u in node_mapping and v in node_mapping:
            idx_u = node_mapping[u]
            idx_v = node_mapping[v]
            edge_list.append([idx_u, idx_v])
            edge_list.append([idx_v, idx_u])  # Undirected

    if len(edge_list) > 0:
        edge_index_tensor = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    else:
        edge_index_tensor = torch.empty((2, 0), dtype=torch.long)

    graph_data = Data(x=x_tensor, edge_index=edge_index_tensor)
    if y_tensor is not None:
        graph_data.y = y_tensor

    return graph_data, node_mapping

def generate_explanation_graph(explanation, graph_data, target_node, node_type_name, color_map_dict, legend_info, threshold=0.1, num_hops=2):
    """
    Renders NetworkX subgraph visualization from GNNExplainer outputs.
    
    Args:
        explanation: GNNExplainer explanation object.
        graph_data: The full PyTorch Geometric Data object.
        target_node: The node index being explained.
        node_type_name: String name of the target node's class.
        color_map_dict: Dict mapping label integers to hex colors.
        legend_info: Dict mapping label integers to human-readable string names for the legend.
        threshold: Edge mask threshold for visibility.
        num_hops: Number of hops for the subgraph extraction.
    
    Returns:
        fig: Matplotlib Figure object.
    """
    try:
        # Extract 2-Hop Computational Subgraph
        subset, sub_edge_index, mapping, _ = k_hop_subgraph(
            node_idx=target_node,
            num_hops=num_hops,
            edge_index=graph_data.edge_index,
            relabel_nodes=True
        )

        sub_data = Data(x=graph_data.x[subset], edge_index=sub_edge_index)
        G = to_networkx(sub_data, to_undirected=False)

        # Get true/predicted labels for the nodes in subgraph
        # If ground truth 'y' doesn't exist, we might need predictions instead, 
        # but typically we visualize 'y' or predicted labels. 
        # Assuming graph_data.y has the labels we want to color by.
        if hasattr(graph_data, 'y') and graph_data.y is not None:
            sub_labels = graph_data.y[subset].cpu().numpy()
        else:
            # Fallback if no y exists
            sub_labels = np.zeros(len(subset), dtype=int)

        # Default fallback color if label missing in map
        node_colors = [color_map_dict.get(label, '#A0A0A0') for label in sub_labels]

        # Map edges to their explainability importance
        explainer_edges = explanation.edge_index.t().cpu().numpy()
        explainer_masks = explanation.edge_mask.cpu().numpy()
        edge_importance_map = {(u, v): score for (u, v), score in zip(explainer_edges, explainer_masks)}

        edges_to_draw = []
        edge_widths = []

        for u, v in G.edges():
            orig_u, orig_v = subset[u].item(), subset[v].item()
            importance = edge_importance_map.get((orig_u, orig_v), 0)

            if importance >= threshold:
                edges_to_draw.append((u, v))
                edge_widths.append(importance * 5.0)

        fig = plt.figure(figsize=(9, 9))
        pos = nx.spring_layout(G, seed=42)

        nx.draw_networkx_nodes(
            G, pos,
            node_color=node_colors,
            node_size=300,
            edgecolors='black',
            linewidths=0.5
        )
        
        # Highlight target node
        if mapping[0].item() in pos:
            target_pos = mapping[0].item()
            target_color = color_map_dict.get(sub_labels[target_pos], '#A0A0A0')
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=[target_pos],
                node_color=target_color,
                node_size=450,
                edgecolors='gold',
                linewidths=3.0
            )

        if len(edges_to_draw) > 0:
            nx.draw_networkx_edges(
                G, pos,
                edgelist=edges_to_draw,
                width=edge_widths,
                arrows=True,
                arrowstyle='-|>',
                arrowsize=15,
                edge_color='black',
                connectionstyle='arc3,rad=0.1'
            )

        legend_handles = [
            mpatches.Patch(color=color, label=f'{name} (Label {lbl})')
            for lbl, color in color_map_dict.items()
            if lbl in legend_info and color is not None
            for name in [legend_info[lbl]]
        ]
        plt.legend(handles=legend_handles, title="Node Labels", loc='upper right', fontsize=10)

        plt.title(f"GNNExplainer - Node {target_node} [{node_type_name}]\n(Threshold: {threshold})", fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        
        return fig
    except Exception as e:
        print(f"Error generating explanation graph: {e}")
        return None
