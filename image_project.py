"""
PhotoRefine: Interactive Blob Removal System
Using Classical Image Processing with Manual Control
FIXED UI VERSION
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.cluster.hierarchy import fclusterdata
from scipy.ndimage import distance_transform_edt
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import os
import threading

class BlobRemovalProcessor:
    """Core image processing engine for blob/glare removal"""
    
    def __init__(self):
        self.original_image = None
        self.processed_image = None
        self.debug_images = {}
        self.detected_mask = None
        self.current_mask = None
        
    def load_image(self, image_path):
        """Load and store the original image"""
        self.original_image = cv2.imread(image_path)
        self.original_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
        self.processed_image = self.original_image.copy()
        return self.original_image
    
    def create_color_mask_hsv(self, image, h_min, h_max, s_min, s_max, v_min, v_max):
        """Create mask based on HSV thresholds"""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lower_bound = np.array([h_min, s_min, v_min])
        upper_bound = np.array([h_max, s_max, v_max])
        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        self.debug_images['hsv_mask'] = mask
        return mask
    
    def create_brightness_mask(self, image, threshold):
        """Create mask for bright regions"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        self.debug_images['brightness_mask'] = mask
        return mask
    
    def create_saturation_mask(self, image, threshold):
        """Create mask based on saturation threshold"""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        _, s, _ = cv2.split(hsv)
        _, mask = cv2.threshold(s, threshold, 255, cv2.THRESH_BINARY)
        self.debug_images['saturation_mask'] = mask
        return mask
    
    def create_edge_based_mask(self, image, canny_low, canny_high):
        """Create mask using Canny edge detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, canny_low, canny_high)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges_dilated = cv2.dilate(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, contours, -1, 255, -1)
        self.debug_images['edge_mask'] = edges
        self.debug_images['edge_regions'] = mask
        return mask
    
    def create_adaptive_threshold_mask(self, image, block_size, c_value):
        """Create mask using adaptive thresholding"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if block_size % 2 == 0:
            block_size += 1
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block_size, c_value)
        self.debug_images['adaptive_mask'] = mask
        return mask
    
    def morphological_operations(self, mask, operation, kernel_size):
        """Apply morphological operations to mask"""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        if operation == 'open':
            result = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        elif operation == 'close':
            result = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        elif operation == 'dilate':
            result = cv2.dilate(mask, kernel)
        elif operation == 'erode':
            result = cv2.erode(mask, kernel)
        else:
            result = mask
        
        return result
    
    def filter_contours_by_area(self, mask, min_area, max_area):
        """Filter mask by contour area"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_mask = np.zeros_like(mask)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        
        self.debug_images['filtered_contours'] = filtered_mask
        return filtered_mask
    
    def cluster_based_segmentation(self, image, n_clusters):
        """Segment image using k-means clustering"""
        pixels = image.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixels, n_clusters, None, criteria, 10, 
                                        cv2.KMEANS_PP_CENTERS)
        
        centers = np.uint8(centers)
        segmented = centers[labels.flatten()]
        segmented_image = segmented.reshape(image.shape)
        
        self.debug_images['kmeans_segmented'] = segmented_image
        
        labels_image = labels.reshape((image.shape[0], image.shape[1]))
        brightness = np.mean(centers, axis=1)
        brightest_label = np.argmax(brightness)
        
        mask = (labels_image == brightest_label).astype(np.uint8) * 255
        return mask
    
    def detect_blobs_with_contours(self, mask):
        """Detect and analyze blobs using contour analysis"""
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, 
                                               cv2.CHAIN_APPROX_SIMPLE)
        
        blob_info = []
        debug_image = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area > 50:
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h if h > 0 else 0
                
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx, cy = 0, 0
                
                blob_info.append({
                    'contour': contour,
                    'area': area,
                    'circularity': circularity,
                    'aspect_ratio': aspect_ratio,
                    'center': (cx, cy)
                })
                
                cv2.drawContours(debug_image, [contour], -1, (0, 255, 0), 2)
                cv2.circle(debug_image, (cx, cy), 5, (255, 0, 0), -1)
        
        self.debug_images['contour_analysis'] = debug_image
        return blob_info
    
    def inpaint_regions(self, image, mask, inpaint_radius):
        """Inpaint masked regions"""
        mask_binary = (mask > 0).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask_dilated = cv2.dilate(mask_binary, kernel, iterations=1)
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(image_bgr, mask_dilated, inpaint_radius, 
                                    cv2.INPAINT_TELEA)
        result = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
        self.debug_images['inpainted'] = result
        return result
    
    def process_with_params(self, params):
        """Process image with given parameters"""
        if self.original_image is None:
            return None, None
        
        image = self.original_image.copy()
        method = params['detection_method']
        
        if method == 'hsv':
            mask = self.create_color_mask_hsv(image, params['h_min'], params['h_max'],
                                             params['s_min'], params['s_max'],
                                             params['v_min'], params['v_max'])
        elif method == 'brightness':
            mask = self.create_brightness_mask(image, params['brightness_threshold'])
        elif method == 'saturation':
            mask = self.create_saturation_mask(image, params['saturation_threshold'])
        elif method == 'edge':
            mask = self.create_edge_based_mask(image, params['canny_low'], params['canny_high'])
        elif method == 'adaptive':
            mask = self.create_adaptive_threshold_mask(image, params['block_size'], 
                                                       params['c_value'])
        elif method == 'kmeans':
            mask = self.cluster_based_segmentation(image, params['n_clusters'])
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        
        if params['morph_operation'] != 'none':
            mask = self.morphological_operations(mask, params['morph_operation'], 
                                                 params['kernel_size'])
        
        mask = self.filter_contours_by_area(mask, params['min_area'], params['max_area'])
        blob_info = self.detect_blobs_with_contours(mask)
        
        if params['enable_inpaint']:
            result = self.inpaint_regions(image, mask, params['inpaint_radius'])
        else:
            result = image
        
        self.current_mask = mask
        self.processed_image = result
        
        return result, mask


class PhotoRefineGUI:
    """Improved GUI with better layout and responsiveness"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("PhotoRefine - Interactive Blob Removal")
        self.root.geometry("1400x850")
        self.root.minsize(1200, 700)
        
        self.processor = BlobRemovalProcessor()
        self.current_image_path = None
        self.processing = False
        
        # Parameters
        self.params = {
            'detection_method': tk.StringVar(value='hsv'),
            'h_min': tk.IntVar(value=15),
            'h_max': tk.IntVar(value=45),
            's_min': tk.IntVar(value=80),
            's_max': tk.IntVar(value=255),
            'v_min': tk.IntVar(value=100),
            'v_max': tk.IntVar(value=255),
            'brightness_threshold': tk.IntVar(value=200),
            'saturation_threshold': tk.IntVar(value=100),
            'canny_low': tk.IntVar(value=50),
            'canny_high': tk.IntVar(value=150),
            'block_size': tk.IntVar(value=11),
            'c_value': tk.IntVar(value=2),
            'n_clusters': tk.IntVar(value=5),
            'morph_operation': tk.StringVar(value='close'),
            'kernel_size': tk.IntVar(value=5),
            'min_area': tk.IntVar(value=100),
            'max_area': tk.IntVar(value=50000),
            'inpaint_radius': tk.IntVar(value=5),
            'enable_inpaint': tk.BooleanVar(value=True)
        }
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # LEFT PANEL - Controls
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 5))
        
        # Scrollable control panel
        canvas = tk.Canvas(left_frame, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_frame, orient="vertical", command=canvas.yview)
        control_frame = ttk.Frame(canvas)
        
        control_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=control_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set, width=320)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Control panel contents
        self._build_controls(control_frame)
        
        # RIGHT PANEL - Image Display
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Image display area
        images_frame = ttk.LabelFrame(right_frame, text="Results", padding="5")
        images_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create grid for images
        grid_frame = ttk.Frame(images_frame)
        grid_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(grid_frame, text="Original", font=('Arial', 10, 'bold')).grid(
            row=0, column=0, padx=5, pady=5)
        ttk.Label(grid_frame, text="Mask", font=('Arial', 10, 'bold')).grid(
            row=0, column=1, padx=5, pady=5)
        ttk.Label(grid_frame, text="Result", font=('Arial', 10, 'bold')).grid(
            row=0, column=2, padx=5, pady=5)
        
        self.original_canvas = tk.Canvas(grid_frame, bg='#2b2b2b', cursor="hand2")
        self.original_canvas.grid(row=1, column=0, padx=5, pady=5, sticky=tk.NSEW)
        
        self.mask_canvas = tk.Canvas(grid_frame, bg='#2b2b2b', cursor="hand2")
        self.mask_canvas.grid(row=1, column=1, padx=5, pady=5, sticky=tk.NSEW)
        
        self.result_canvas = tk.Canvas(grid_frame, bg='#2b2b2b', cursor="hand2")
        self.result_canvas.grid(row=1, column=2, padx=5, pady=5, sticky=tk.NSEW)
        
        for i in range(3):
            grid_frame.columnconfigure(i, weight=1)
        grid_frame.rowconfigure(1, weight=1)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready - Load an image to begin")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor=tk.W, font=('Arial', 9))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=3)
    
    def _build_controls(self, parent):
        """Build control panel"""
        row = 0
        
        # Title
        ttk.Label(parent, text="PhotoRefine", font=('Arial', 14, 'bold')).grid(
            row=row, column=0, columnspan=2, pady=10)
        row += 1
        
        # File operations
        ttk.Button(parent, text="📁 Load Image", 
                  command=self.load_image).grid(row=row, column=0, columnspan=2, 
                                               sticky=tk.EW, padx=5, pady=3)
        row += 1
        
        ttk.Button(parent, text="💾 Save Result", 
                  command=self.save_image).grid(row=row, column=0, columnspan=2, 
                                               sticky=tk.EW, padx=5, pady=3)
        row += 1
        
        # Separator
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=2, 
                                                        sticky=tk.EW, pady=8, padx=5)
        row += 1
        
        # Detection method
        ttk.Label(parent, text="Detection Method", font=('Arial', 10, 'bold')).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)
        row += 1
        
        methods = [('HSV Color', 'hsv'), ('Brightness', 'brightness'), 
                   ('Saturation', 'saturation'), ('Edge', 'edge'), 
                   ('Adaptive', 'adaptive'), ('K-Means', 'kmeans')]
        
        for label, value in methods:
            ttk.Radiobutton(parent, text=label, variable=self.params['detection_method'], 
                           value=value, command=self.update_mask).grid(
                row=row, column=0, columnspan=2, sticky=tk.W, padx=20, pady=2)
            row += 1
        
        # Separator
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=2, 
                                                        sticky=tk.EW, pady=8, padx=5)
        row += 1
        
        # HSV Parameters
        ttk.Label(parent, text="HSV Thresholds", font=('Arial', 10, 'bold')).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)
        row += 1
        
        row = self._add_slider(parent, row, "Hue Min", self.params['h_min'], 0, 179)
        row = self._add_slider(parent, row, "Hue Max", self.params['h_max'], 0, 179)
        row = self._add_slider(parent, row, "Sat Min", self.params['s_min'], 0, 255)
        row = self._add_slider(parent, row, "Sat Max", self.params['s_max'], 0, 255)
        row = self._add_slider(parent, row, "Val Min", self.params['v_min'], 0, 255)
        row = self._add_slider(parent, row, "Val Max", self.params['v_max'], 0, 255)
        
        # Separator
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=2, 
                                                        sticky=tk.EW, pady=8, padx=5)
        row += 1
        
        # Other parameters
        ttk.Label(parent, text="Other Thresholds", font=('Arial', 10, 'bold')).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)
        row += 1
        
        row = self._add_slider(parent, row, "Brightness", self.params['brightness_threshold'], 0, 255)
        row = self._add_slider(parent, row, "Saturation", self.params['saturation_threshold'], 0, 255)
        row = self._add_slider(parent, row, "Canny Low", self.params['canny_low'], 0, 255)
        row = self._add_slider(parent, row, "Canny High", self.params['canny_high'], 0, 255)
        row = self._add_slider(parent, row, "Block Size", self.params['block_size'], 3, 51, step=2)
        row = self._add_slider(parent, row, "C Value", self.params['c_value'], -10, 10)
        row = self._add_slider(parent, row, "Clusters", self.params['n_clusters'], 2, 10)
        
        # Separator
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=2, 
                                                        sticky=tk.EW, pady=8, padx=5)
        row += 1
        
        # Morphological operations
        ttk.Label(parent, text="Morphology", font=('Arial', 10, 'bold')).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)
        row += 1
        
        morph_frame = ttk.Frame(parent)
        morph_frame.grid(row=row, column=0, columnspan=2, sticky=tk.EW, padx=5, pady=3)
        
        for i, (label, value) in enumerate([('None', 'none'), ('Open', 'open'), 
                                            ('Close', 'close'), ('Dilate', 'dilate')]):
            ttk.Radiobutton(morph_frame, text=label, variable=self.params['morph_operation'],
                           value=value, command=self.update_mask).pack(side=tk.LEFT, padx=3)
        row += 1
        
        row = self._add_slider(parent, row, "Kernel Size", self.params['kernel_size'], 1, 21, step=2)
        
        # Separator
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=2, 
                                                        sticky=tk.EW, pady=8, padx=5)
        row += 1
        
        # Area filtering
        ttk.Label(parent, text="Area Filtering", font=('Arial', 10, 'bold')).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)
        row += 1
        
        row = self._add_slider(parent, row, "Min Area", self.params['min_area'], 0, 5000)
        row = self._add_slider(parent, row, "Max Area", self.params['max_area'], 1000, 100000)
        
        # Separator
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=2, 
                                                        sticky=tk.EW, pady=8, padx=5)
        row += 1
        
        # Inpainting
        ttk.Label(parent, text="Inpainting", font=('Arial', 10, 'bold')).grid(
            row=row, column=0, columnspan=2, sticky=tk.W, padx=5, pady=5)
        row += 1
        
        ttk.Checkbutton(parent, text="Enable Inpainting", 
                       variable=self.params['enable_inpaint'],
                       command=self.update_mask).grid(row=row, column=0, columnspan=2, 
                                                      sticky=tk.W, padx=20, pady=3)
        row += 1
        
        row = self._add_slider(parent, row, "Radius", self.params['inpaint_radius'], 1, 15)
        
        # Separator
        ttk.Separator(parent, orient='horizontal').grid(row=row, column=0, columnspan=2, 
                                                        sticky=tk.EW, pady=8, padx=5)
        row += 1
        
        # Action buttons
        ttk.Button(parent, text="🔄 Update Mask", 
                  command=self.update_mask).grid(row=row, column=0, columnspan=2, 
                                                 sticky=tk.EW, padx=5, pady=5)
        row += 1
        
        ttk.Button(parent, text="✨ Process & Inpaint", 
                  command=self.process_image).grid(row=row, column=0, columnspan=2, 
                                                   sticky=tk.EW, padx=5, pady=5)
    
    def _add_slider(self, parent, row, label, variable, from_, to, step=1):
        """Add a labeled slider"""
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=0, columnspan=2, sticky=tk.EW, padx=5, pady=3)
        
        label_w = ttk.Label(frame, text=label, width=12)
        label_w.pack(side=tk.LEFT)
        
        value_label = ttk.Label(frame, text=str(variable.get()), width=5)
        value_label.pack(side=tk.RIGHT)
        
        def update_label(val):
            value_label.config(text=str(int(float(val))))
            if self.processor.original_image is not None and not self.processing:
                self.root.after(100, self.update_mask)
        
        slider = ttk.Scale(frame, from_=from_, to=to, orient=tk.HORIZONTAL, 
                          variable=variable, command=update_label)
        slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        return row + 1
    
    def load_image(self):
        """Load an image file"""
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All files", "*.*")]
        )
        
        if file_path:
            self.current_image_path = file_path
            image = self.processor.load_image(file_path)
            self.display_image(image, self.original_canvas)
            self.status_var.set(f"✓ Loaded: {os.path.basename(file_path)}")
            self.update_mask()
    
    def update_mask(self):
        """Update the mask display"""
        if self.processor.original_image is None or self.processing:
            return
        
        self.processing = True
        self.status_var.set("⏳ Updating mask...")
        self.root.update()
        
        def process():
            params = self.get_current_params()
            params_copy = params.copy()
            params_copy['enable_inpaint'] = False
            _, mask = self.processor.process_with_params(params_copy)
            
            self.root.after(0, lambda: self._display_mask(mask))
        
        thread = threading.Thread(target=process, daemon=True)
        thread.start()
    
    def _display_mask(self, mask):
        """Display mask (called from main thread)"""
        if mask is not None:
            mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            mask_colored[mask > 0] = [255, 200, 0]
            self.display_image(mask_colored, self.mask_canvas)
        self.status_var.set("✓ Ready")
        self.processing = False
    
    def process_image(self):
        """Process the image with inpainting"""
        if self.processor.original_image is None or self.processing:
            return
        
        self.processing = True
        self.status_var.set("⏳ Processing...")
        self.root.update()
        
        def process():
            params = self.get_current_params()
            result, mask = self.processor.process_with_params(params)
            
            self.root.after(0, lambda: self._display_result(result, mask))
        
        thread = threading.Thread(target=process, daemon=True)
        thread.start()
    
    def _display_result(self, result, mask):
        """Display result (called from main thread)"""
        if result is not None:
            self.display_image(result, self.result_canvas)
            if mask is not None:
                mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
                mask_colored[mask > 0] = [255, 200, 0]
                self.display_image(mask_colored, self.mask_canvas)
            self.status_var.set("✓ Processing complete!")
        else:
            self.status_var.set("✗ Processing failed!")
        self.processing = False
    
    def get_current_params(self):
        """Get current parameter values"""
        return {
            'detection_method': self.params['detection_method'].get(),
            'h_min': self.params['h_min'].get(),
            'h_max': self.params['h_max'].get(),
            's_min': self.params['s_min'].get(),
            's_max': self.params['s_max'].get(),
            'v_min': self.params['v_min'].get(),
            'v_max': self.params['v_max'].get(),
            'brightness_threshold': self.params['brightness_threshold'].get(),
            'saturation_threshold': self.params['saturation_threshold'].get(),
            'canny_low': self.params['canny_low'].get(),
            'canny_high': self.params['canny_high'].get(),
            'block_size': self.params['block_size'].get(),
            'c_value': self.params['c_value'].get(),
            'n_clusters': self.params['n_clusters'].get(),
            'morph_operation': self.params['morph_operation'].get(),
            'kernel_size': self.params['kernel_size'].get(),
            'min_area': self.params['min_area'].get(),
            'max_area': self.params['max_area'].get(),
            'inpaint_radius': self.params['inpaint_radius'].get(),
            'enable_inpaint': self.params['enable_inpaint'].get()
        }
    
    def display_image(self, image, canvas):
        """Display an image on a canvas"""
        height, width = image.shape[:2]
        max_size = 320
        
        if width > max_size or height > max_size:
            scale = max_size / max(width, height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        pil_image = Image.fromarray(image)
        photo = ImageTk.PhotoImage(pil_image)
        
        canvas.delete("all")
        canvas.create_image(canvas.winfo_width()//2, canvas.winfo_height()//2, image=photo)
        canvas.image = photo
    
    def save_image(self):
        """Save the processed image"""
        if self.processor.processed_image is None:
            messagebox.showwarning("No Image", "No processed image to save!")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        
        if file_path:
            image_bgr = cv2.cvtColor(self.processor.processed_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(file_path, image_bgr)
            self.status_var.set(f"✓ Saved: {os.path.basename(file_path)}")
            messagebox.showinfo("Success", "Image saved successfully!")


def main():
    """Main entry point"""
    root = tk.Tk()
    app = PhotoRefineGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()