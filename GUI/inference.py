import numpy as np
import torch

# Prediction function for image
def predict_image(model, image_array, scaler, idx_to_label, device='cpu', 
                  chunk_size=1000, batch_size=10000, log_func=None):
    """
    Memory-efficient prediction for large multispectral images using chunked processing
    
    Args:
        model: Trained PyTorch model
        image_array: numpy array of shape (height, width, bands) or (bands, height, width)
        scaler: Fitted StandardScaler
        idx_to_label: Dictionary mapping model indices back to original class labels
        device: 'cpu' or 'cuda'
        chunk_size: Number of rows to process at once (reduce if still getting memory errors)
        batch_size: Batch size for model inference
    
    Returns:
        classified_image: 2D array of predicted classes (original labels)
    """
    model.eval()
    model.to(device)
    
    if log_func:
        log_func("Processing image in memory-efficient chunks...")
    
    # Handle different array shapes
    if image_array.shape[0] == 21 or image_array.shape[0] == 22:
        # Shape is (bands, height, width)
        bands, height, width = image_array.shape
        # Take first 21 bands if 22 are present
        image_array = image_array[:21, :, :]
        image_array = np.transpose(image_array, (1, 2, 0))  # Convert to (height, width, bands)
    else:
        # Assume shape is (height, width, bands)
        height, width, bands = image_array.shape
        image_array = image_array[:, :, :21]  # Take first 21 bands if more present
    
    if log_func:
        log_func(f"Image shape: {height}x{width} with {21} bands")
        log_func(f"Total pixels: {height * width:,}")
    
    # Pre-allocate output array
    classified_image = np.zeros((height, width), dtype=np.int32)
    
    # Process image in chunks (row-wise)
    num_chunks = int(np.ceil(height / chunk_size))
    
    for chunk_idx in range(num_chunks):
        start_row = chunk_idx * chunk_size
        end_row = min((chunk_idx + 1) * chunk_size, height)
        
        # Extract chunk
        chunk = image_array[start_row:end_row, :, :]  # Shape: (chunk_rows, width, 21)
        chunk_height = end_row - start_row
        
        # Reshape to 2D: (chunk_rows * width, 21)
        pixels = chunk.reshape(-1, 21)
        
        # Normalize chunk
        pixels_normalized = scaler.transform(pixels)
        
        # Predict in batches
        chunk_predictions = []
        
        with torch.no_grad():
            for i in range(0, len(pixels_normalized), batch_size):
                batch = pixels_normalized[i:i+batch_size]
                batch_tensor = torch.FloatTensor(batch).to(device)
                outputs = model(batch_tensor)
                _, predicted = torch.max(outputs.data, 1)
                chunk_predictions.extend(predicted.cpu().numpy())
        
        # Map predictions back to original labels
        chunk_predictions_original = np.array([idx_to_label[idx] for idx in chunk_predictions])
        
        # Reshape and assign to output
        classified_image[start_row:end_row, :] = chunk_predictions_original.reshape(chunk_height, width)
        
        # Progress update
        if (chunk_idx + 1) % max(1, num_chunks // 10) == 0 or chunk_idx == num_chunks - 1:
            progress = 100 * (chunk_idx + 1) / num_chunks
            if log_func:
                log_func(f"Progress: {progress:.1f}% ({chunk_idx + 1}/{num_chunks} chunks)")
    
    if log_func:
        log_func("Classification complete!")
    return classified_image