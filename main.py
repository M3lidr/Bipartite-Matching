"""
Computer Vision Assignment 2: Bipartite Object Matching on VIRAT Dataset
Author: Muhammad Ali Aldribi
NetID: ma7752
Date: 3rd of November 2025

This script implements bipartite matching using the Hungarian algorithm to track
objects across consecutive video frames from the VIRAT surveillance dataset.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import os
import glob
import random
import re


def parse_annotations(txt_file, frame_number):
    """
    Parse annotation file and extract objects for a specific frame.
    
    The annotation file contains multiple frames of data. Each line represents
    one object at one frame with the following format:
    [obj_id, duration, frame_num, x, y, width, height, obj_type]
    
    Args:
        txt_file (str): Path to annotation text file
        frame_number (int): Specific frame number to extract objects from
        
    Returns:
        list: List of dictionaries, each containing object bbox, type, and centroid
    """
    objects = []
    
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            
            # Column 3 (index 2) contains the frame number
            current_frame = int(parts[2])
            
            # Only process objects from the specified frame
            if current_frame == frame_number:
                obj = {
                    'bbox': [float(parts[3]), float(parts[4]), 
                            float(parts[5]), float(parts[6])],  # x, y, width, height
                    'type': int(parts[7]),  # Object type (1=person, 2=car, etc.)
                    'centroid': (float(parts[3]) + float(parts[5])/2,  # center x
                               float(parts[4]) + float(parts[6])/2)   # center y
                }
                objects.append(obj)
    
    return objects


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    IoU measures the overlap between two boxes. Higher IoU indicates
    better spatial alignment between objects.
    
    Args:
        box1 (list): [x, y, width, height] of first box
        box2 (list): [x, y, width, height] of second box
        
    Returns:
        float: IoU value between 0 and 1
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Calculate intersection rectangle coordinates
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    # Calculate intersection area
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    intersection = inter_width * inter_height
    
    # Calculate union area
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection
    
    # Return IoU, avoiding division by zero
    return intersection / union if union > 0 else 0


def build_cost_matrix(objs1, objs2):
    """
    Build cost matrix for Hungarian algorithm using IoU and centroid distance.
    
    The cost function combines:
    1. IoU cost: (1 - IoU) so that higher overlap = lower cost
    2. Centroid distance: Normalized Euclidean distance between centers
    3. Class penalty: Large penalty for mismatched object types
    
    Args:
        objs1 (list): Objects from frame 1
        objs2 (list): Objects from frame 2
        
    Returns:
        numpy.ndarray: Cost matrix of shape (len(objs1), len(objs2))
    """
    n, m = len(objs1), len(objs2)
    cost_matrix = np.zeros((n, m))
    
    for i in range(n):
        for j in range(m):
            # Component 1: IoU cost
            iou = calculate_iou(objs1[i]['bbox'], objs2[j]['bbox'])
            iou_cost = 1 - iou
            
            # Component 2: Centroid distance cost
            c1 = objs1[i]['centroid']
            c2 = objs2[j]['centroid']
            distance = np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
            normalized_distance = distance / 1000.0  # Normalize by typical image dimension
            
            # Combined cost
            cost = iou_cost + normalized_distance
            
            # Component 3: Class mismatch penalty
            # Add large penalty if object types don't match
            if objs1[i]['type'] != objs2[j]['type']:
                cost += 10
            
            cost_matrix[i, j] = cost
    
    return cost_matrix


def match_and_visualize(img1_path, img2_path, ann1_path, ann2_path, output_prefix=None):
    """
    Main function to match objects between two frames and visualize results.
    
    Process:
    1. Extract frame numbers from image filenames
    2. Parse annotations for specific frames
    3. Build cost matrix
    4. Apply Hungarian algorithm for optimal matching
    5. Filter out poor matches using threshold
    6. Draw matching objects with same colors on both frames
    
    Args:
        img1_path (str): Path to first frame image
        img2_path (str): Path to second frame image
        ann1_path (str): Path to first frame annotation
        ann2_path (str): Path to second frame annotation
        output_prefix (str, optional): Prefix for output filenames
        
    Returns:
        tuple: (annotated_img1, annotated_img2)
    """
    
    # Auto-generate output prefix from folder name if not provided
    if output_prefix is None:
        folder_name = os.path.basename(os.path.dirname(img1_path))
        output_prefix = folder_name
    
    # Extract frame numbers from filenames using regex
    img1_name = os.path.basename(img1_path)
    img2_name = os.path.basename(img2_path)
    
    match1 = re.search(r'_(\d+)(?:\.BoundingBox)?\.(?:png|jpg)', img1_name)
    match2 = re.search(r'_(\d+)(?:\.BoundingBox)?\.(?:png|jpg)', img2_name)
    
    if not (match1 and match2):
        print(f"Error: Could not extract frame numbers from {img1_name} and {img2_name}")
        return None, None
    
    frame1_num = int(match1.group(1))
    frame2_num = int(match2.group(1))
    
    # Load images
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    
    # Parse annotations for specific frames
    objs1 = parse_annotations(ann1_path, frame1_num)
    objs2 = parse_annotations(ann2_path, frame2_num)
    
    # Handle edge case: no objects in one or both frames
    if len(objs1) == 0 or len(objs2) == 0:
        cv2.imwrite(f"{output_prefix}_frame1.jpg", img1)
        cv2.imwrite(f"{output_prefix}_frame2.jpg", img2)
        return img1, img2
    
    # Build cost matrix
    cost_matrix = build_cost_matrix(objs1, objs2)
    
    # Apply Hungarian algorithm to find optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Filter out poor matches using cost threshold
    threshold = 5.0
    filtered_matches = []
    
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] < threshold:
            filtered_matches.append((i, j))
    
    # Generate random colors for each match
    colors = []
    for _ in range(len(filtered_matches)):
        color = (int(np.random.randint(50, 255)),
                int(np.random.randint(50, 255)),
                int(np.random.randint(50, 255)))
        colors.append(color)
    
    # Draw bounding boxes on both frames
    for idx, (i, j) in enumerate(filtered_matches):
        color = colors[idx]
        
        # Draw box on frame 1
        x1, y1, w1, h1 = [int(v) for v in objs1[i]['bbox']]
        cv2.rectangle(img1, (x1, y1), (x1+w1, y1+h1), color, 3)
        
        # Draw box on frame 2 with same color
        x2, y2, w2, h2 = [int(v) for v in objs2[j]['bbox']]
        cv2.rectangle(img2, (x2, y2), (x2+w2, y2+h2), color, 3)
        
        # Add text labels
        type_name = "person" if objs1[i]['type'] == 1 else "car" if objs1[i]['type'] == 2 else "obj"
        label = f"#{idx+1} {type_name}"
        
        cv2.putText(img1, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img2, label, (x2, y2-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Save annotated images
    cv2.imwrite(f"{output_prefix}_frame1.jpg", img1)
    cv2.imwrite(f"{output_prefix}_frame2.jpg", img2)
    
    return img1, img2


if __name__ == "__main__":
    """
    Main execution block: Process 5 random pairs from the dataset.
    """
    
    # Base directory containing all frame pairs
    base_dir = "/mnt/c/Users/muham/OneDrive/Desktop/ComputerVision/cv_data_hw2/data"
    
    # Find all pair folders
    pair_folders = sorted(glob.glob(os.path.join(base_dir, "Pair_*")))
    
    # Select 5 random pairs for processing
    random.seed(42)  # Set seed for reproducibility
    selected_pairs = random.sample(pair_folders, 5)
    
    print(f"\nProcessing 5 random pairs from {len(pair_folders)} total pairs...\n")
    
    successful = 0
    
    # Process each selected pair
    for idx, pair_folder in enumerate(selected_pairs, 1):
        print(f"[{idx}/5] Processing: {os.path.basename(pair_folder)}")
        
        # Find image and annotation files
        all_png_files = sorted(glob.glob(os.path.join(pair_folder, "*.png")))
        
        # Exclude pre-annotated BoundingBox.png files
        png_files = [f for f in all_png_files if "BoundingBox" not in f]
        txt_files = sorted(glob.glob(os.path.join(pair_folder, "*.txt")))
        
        # Verify sufficient files exist
        if len(png_files) < 2 or len(txt_files) < 2:
            print(f"  Skipping - insufficient files\n")
            continue
        
        try:
            # Process the pair
            match_and_visualize(
                png_files[0],
                png_files[1],
                txt_files[0],
                txt_files[1]
            )
            successful += 1
            print(f"  Success\n")
            
        except Exception as e:
            print(f"  Error: {e}\n")
    
    print(f"Completed: {successful}/5 pairs processed successfully")