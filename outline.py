import cv2
import numpy as np
from scipy.interpolate import splprep, splev

def create_lineart(image_path, output_path, display=False):

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Pre-smooth heavily to suppress skin texture and fine noise
    # Adjust (7, 7) up to (11, 11) for higher-resolution photos
    pre_blurred = cv2.GaussianBlur(gray, (1, 1), 1.5)
    
    # 2. Difference of Gaussians (DoG) with wider kernel spreads
    g1 = cv2.GaussianBlur(pre_blurred, (1, 1), 1.0)
    g2 = cv2.GaussianBlur(pre_blurred, (3, 3), 4.0)  # Larger g2 kernel = thicker, more continuous lines
    
    dog = g1.astype(np.float32) - g2.astype(np.float32)
    dog = np.clip(dog, 0, 255).astype(np.uint8)
    
    # 3. Increase threshold (change 20 to 30 if still too spotty)
    _, binary_lines = cv2.threshold(dog, 3, 255, cv2.THRESH_BINARY_INV)
    
    # 4. Morphological Closing: Bridges small gaps and eliminates isolated spotty pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1, 1))
    # Invert to work on black lines, close gaps, then invert back
    lines_inv = cv2.bitwise_not(binary_lines)
    closed_lines = cv2.morphologyEx(lines_inv, cv2.MORPH_CLOSE, kernel)
    final_art = cv2.bitwise_not(closed_lines)

    # Display the images if requested
    if display:
        cv2.imshow("Original", img)
        cv2.imshow("Blurred", pre_blurred)
        cv2.imshow("Line Art", final_art)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else: 
        cv2.imwrite(output_path, final_art)
    

def smooth_and_connect_lines(binary_image_path, output_path, smoothness=50.0):
    # 1. Load the thresholded line art (binary black & white)
    img = cv2.imread(binary_image_path, cv2.IMREAD_GRAYSCALE)
    
    # Invert so lines are white (255) on a black background for contour processing
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 2. Extract contour paths
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    
    # Create a clean white canvas for rendering the smoothed result
    smooth_canvas = np.ones_like(img) * 255
    
    for cnt in contours:
        # Ignore tiny dot noise (contours with fewer than 100 points)
        if len(cnt) < 10:
            continue
            
        # Reshape contour points to 2D coordinates (x, y)
        pts = cnt.reshape(-1, 2)
        x, y = pts[:, 0], pts[:, 1]
        
        try:
            # 3. Fit a Parametric B-Spline to smooth out pixel stepping
            # 's' controls smoothness (higher = smoother, lower = closer to original pixels)
            tck, u = splprep([x, y], s=smoothness, k=3)
            
            # Generate new high-density points along the smooth spline curve
            u_fine = np.linspace(0, 1, num=len(x) * 3)
            x_smooth, y_smooth = splev(u_fine, tck)
            
            # Convert smooth points back to integer drawing coordinates
            smooth_pts = np.int32(np.column_stack((x_smooth, y_smooth)))
            
            # Draw the smooth line path onto the canvas
            cv2.polylines(smooth_canvas, [smooth_pts], isClosed=False, color=0, thickness=2, lineType=cv2.LINE_AA)
        
        except Exception:
            # Fallback if a path is too degenerate to fit a spline curve
            cv2.polylines(smooth_canvas, [cnt], isClosed=False, color=0, thickness=2, lineType=cv2.LINE_AA)

    # Save output

    
    cv2.imwrite(output_path, smooth_canvas)

    cv2.imshow("Input Art", binary_image_path)
    cv2.imshow("Smoothed Line Art", smooth_canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()




create_lineart("input/img2.png", "output/lineart.png", display=False)
smooth_and_connect_lines('output/lineart.png', 'output/smoothed_lineart.png', smoothness=5.0)

