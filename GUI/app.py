from torch import device
import torch
import torch

from GUI.utils_visual import log
import ctypes
import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext, messagebox
import threading

from sklearn.preprocessing import StandardScaler
import sys
import os
from pathlib import Path

from model import SpectralClassifier
from inference import predict_image
from utils import read_raster, write_raster
from preprocessing import preprocessing


def get_resource_path(relative_path):
    """
    Get absolute path to resource, works for dev and PyInstaller.
    When running as a PyInstaller bundle, resources are extracted to a temp folder.
    """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        # Running in development mode
        base_path = Path(__file__).resolve().parent
    
    return os.path.join(base_path, relative_path)

DEBUG_QUEUE = []

def debug_log(msg):
    """Log a debug message: if GUI exists, use it; else, queue it"""
    try:
        app.log_message(msg)  # use GUI log
    except NameError:
        DEBUG_QUEUE.append(msg)  # store until GUI is ready
        
        
        
# Get resource paths - works in both development and packaged modes
BASE_DIR = Path(__file__).resolve().parent
icon_path = get_resource_path("KSA.ico")
icon_photo = get_resource_path("KSA.png")
model_path = get_resource_path("spectral_classifier.pth")


# Debug: Print paths (helpful during testing)
if __debug__:
    debug_log(f"[DEBUG] Base directory: {BASE_DIR}")
    debug_log(f"[DEBUG] Icon path: {icon_path}")
    debug_log(f"[DEBUG] Icon photo: {icon_photo}")
    debug_log(f"[DEBUG] Model path: {model_path}")
    debug_log(f"[DEBUG] Icon exists: {os.path.exists(icon_path)}")
    debug_log(f"[DEBUG] Photo exists: {os.path.exists(icon_photo)}")
    debug_log(f"[DEBUG] Model exists: {os.path.exists(model_path)}")

myappid = 'spectralclassifier.app.v1.0'  # arbitrary string
ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)


class SpectralClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Spectral Image Classifier")
        self.root.geometry("600x800")  
        self.root.minsize(550, 700)  
        self.root.resizable(True, True)
        
        # Set icon with error handling
        try:
            if os.path.exists(icon_path):
                root.iconbitmap(icon_path)
            else:
                print(f"[WARN] Icon file not found: {icon_path}")
        except Exception as e:
            print(f"[WARN] Could not set window icon: {e}")
        
        try:
            if os.path.exists(icon_photo):
                icon = tk.PhotoImage(file=str(icon_photo))
                root.iconphoto(True, icon)
            else:
                print(f"[WARN] Photo icon not found: {icon_photo}")
        except Exception as e:
            print(f"[WARN] Could not set photo icon: {e}")
        
        # Color scheme
        self.colors = {
            'bg': '#f5f6fa',
            'primary': '#3498db',
            'primary_dark': '#2980b9',
            'success': '#27ae60',
            'danger': '#e74c3c',
            'text': '#2c3e50',
            'secondary': '#7f8c8d',
            'card_bg': '#ffffff',
            'border': '#dfe6e9'
        }

        self.model_path = model_path

        self.setup_styles()
        self.create_widgets()
        # Flush any queued debug messages
        for msg in DEBUG_QUEUE:
            self.log_message(msg)
        DEBUG_QUEUE.clear()
                


    def setup_styles(self):
        """Configure custom styles for ttk widgets"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure button style
        style.configure(
            'Primary.TButton',
            background=self.colors['primary'],
            foreground='white',
            borderwidth=0,
            focuscolor='none',
            padding=(20, 10),
            font=('Segoe UI', 10, 'bold')
        )
        style.map('Primary.TButton',
                  background=[('active', self.colors['primary_dark'])],
                  relief=[('pressed', 'flat'), ('!pressed', 'flat')])
        
        # Configure secondary button style
        style.configure(
            'Secondary.TButton',
            background=self.colors['card_bg'],
            foreground=self.colors['text'],
            borderwidth=1,
            relief='solid',
            focuscolor='none',
            padding=(15, 8),
            font=('Segoe UI', 9)
        )
        style.map('Secondary.TButton',
                  background=[('active', self.colors['bg'])],
                  bordercolor=[('active', self.colors['primary'])])
        
        # Configure radiobutton style
        style.configure(
            'Custom.TRadiobutton',
            background=self.colors['card_bg'],
            foreground=self.colors['text'],
            font=('Segoe UI', 9)
        )

    def create_widgets(self):
        # Set root background
        self.root.configure(bg=self.colors['bg'])
        
        # Main container with padding
        main_frame = tk.Frame(self.root, bg=self.colors['bg'])
        main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Configure row weights to control expansion
        main_frame.grid_rowconfigure(0, weight=0)  # Header - no expansion
        main_frame.grid_rowconfigure(1, weight=0)  # IO Card - no expansion
        main_frame.grid_rowconfigure(2, weight=0)  # Settings Card - no expansion
        main_frame.grid_rowconfigure(3, weight=0)  # Button - no expansion
        main_frame.grid_rowconfigure(4, weight=1)  # Log Card - EXPANDS
        main_frame.grid_columnconfigure(0, weight=1)
        
        # Header
        header_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        header_frame.grid(row=0, column=0, sticky='ew', pady=(0, 20))
        
        title_label = tk.Label(
            header_frame,
            text="Spectral Image Classifier",
            font=('Segoe UI', 20, 'bold'),
            bg=self.colors['bg'],
            fg=self.colors['text']
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            header_frame,
            text="Deep learning-based spectral classification tool",
            font=('Segoe UI', 10),
            bg=self.colors['bg'],
            fg=self.colors['secondary']
        )
        subtitle_label.pack()
        
        # Input/Output Card
        io_card = self.create_card(main_frame, "Input & Output Configuration")
        io_card.grid(row=1, column=0, sticky='ew', pady=(0, 15))
        
        # Input image row
        self.create_file_input(
            io_card,
            "Input Image",
            "Select the spectral image to classify",
            0
        )
        
        # Output image row
        self.create_file_output(
            io_card,
            "Output Image",
            "Choose location to save classified result",
            1
        )
        
        # Settings Card
        settings_card = self.create_card(main_frame, "Processing Settings")
        settings_card.grid(row=2, column=0, sticky='ew', pady=(0, 15))
        
        # Device selection
        device_frame = tk.Frame(settings_card, bg=self.colors['card_bg'])
        device_frame.pack(fill='x', padx=20, pady=15)
        
        device_label = tk.Label(
            device_frame,
            text="Compute Device:",
            font=('Segoe UI', 10, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text']
        )
        device_label.pack(side='left', padx=(0, 15))
        
        self.device_var = tk.StringVar(value="cpu")
        
        cpu_radio = ttk.Radiobutton(
            device_frame,
            text="CPU",
            variable=self.device_var,
            value="cpu",
            style='Custom.TRadiobutton'
        )
        cpu_radio.pack(side='left', padx=(0, 20))
        
        cuda_radio = ttk.Radiobutton(
            device_frame,
            text="CUDA (GPU)",
            variable=self.device_var,
            value="cuda",
            style='Custom.TRadiobutton'
        )
        cuda_radio.pack(side='left')
        
        # Action button
        button_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        button_frame.grid(row=3, column=0, sticky='ew', pady=(0, 15))
        
        self.classify_btn = ttk.Button(
            button_frame,
            text="Start Classification",
            command=self.start_classification,
            style='Primary.TButton'
        )
        self.classify_btn.pack(expand=True)
        
        # Log Card
        log_card = self.create_card(main_frame, "Processing Log")
        log_card.grid(row=4, column=0, sticky='nsew')
        
        # Log output with custom styling
        log_content_frame = tk.Frame(log_card, bg=self.colors['card_bg'])
        log_content_frame.pack(fill='both', expand=True, padx=20, pady=(10, 20))
        
        self.log = scrolledtext.ScrolledText(
            log_content_frame,
            height=15,
            state="disabled",
            wrap=tk.WORD,
            font=('Consolas', 9),
            bg='#2c3e50',
            fg='#ecf0f1',
            insertbackground='white',
            relief='flat',
            padx=10,
            pady=10
        )
        self.log.pack(fill='both', expand=True)
        
        # Configure log text tags for colored output
        self.log.tag_config('LOG', foreground='#3498db')
        self.log.tag_config('OK', foreground='#2ecc71')
        self.log.tag_config('ERR', foreground='#e74c3c')
        self.log.tag_config('WARN', foreground='#f39c12')
        self.log.tag_config('DEBUG', foreground='#95a5a6')
        
        # Initial log messages
        self.log_message("[LOG] Application initialized. Ready to classify images.")
        if os.path.exists(self.model_path):
            self.log_message(f"[OK ] Model found: {os.path.basename(self.model_path)}")
        else:
            self.log_message(f"[ERR] Model not found: {self.model_path}")
        self.log_message("[LOG] Select input and output files to begin.")

    def create_card(self, parent, title):
        """Create a styled card container"""
        card = tk.Frame(
            parent,
            bg=self.colors['card_bg'],
            relief='flat',
            highlightbackground=self.colors['border'],
            highlightthickness=1
        )
        
        # Card header
        header = tk.Frame(card, bg=self.colors['card_bg'])
        header.pack(fill='x', padx=20, pady=(15, 10))
        
        title_label = tk.Label(
            header,
            text=title,
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text']
        )
        title_label.pack(anchor='w')
        
        # Separator
        separator = tk.Frame(card, height=1, bg=self.colors['border'])
        separator.pack(fill='x', padx=20)
        
        return card

    def create_file_input(self, parent, label_text, description, row):
        """Create a file input row"""
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill='x', padx=20, pady=10)
        
        # Label and description
        label_frame = tk.Frame(container, bg=self.colors['card_bg'])
        label_frame.pack(fill='x', pady=(0, 5))
        
        label = tk.Label(
            label_frame,
            text=label_text,
            font=('Segoe UI', 9, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text']
        )
        label.pack(anchor='w')
        
        desc = tk.Label(
            label_frame,
            text=description,
            font=('Segoe UI', 8),
            bg=self.colors['card_bg'],
            fg=self.colors['secondary']
        )
        desc.pack(anchor='w')
        
        # Input frame
        input_frame = tk.Frame(container, bg=self.colors['card_bg'])
        input_frame.pack(fill='x')
        
        self.input_entry = tk.Entry(
            input_frame,
            font=('Segoe UI', 9),
            relief='solid',
            borderwidth=1,
            highlightthickness=0
        )
        self.input_entry.pack(side='left', fill='x', expand=True, ipady=6)
        
        browse_btn = ttk.Button(
            input_frame,
            text="📁 Browse",
            command=self.browse_input,
            style='Secondary.TButton',
            width=12
        )
        browse_btn.pack(side='left', padx=(10, 0))

    def create_file_output(self, parent, label_text, description, row):
        """Create a file output row"""
        container = tk.Frame(parent, bg=self.colors['card_bg'])
        container.pack(fill='x', padx=20, pady=10)
        
        # Label and description
        label_frame = tk.Frame(container, bg=self.colors['card_bg'])
        label_frame.pack(fill='x', pady=(0, 5))
        
        label = tk.Label(
            label_frame,
            text=label_text,
            font=('Segoe UI', 9, 'bold'),
            bg=self.colors['card_bg'],
            fg=self.colors['text']
        )
        label.pack(anchor='w')
        
        desc = tk.Label(
            label_frame,
            text=description,
            font=('Segoe UI', 8),
            bg=self.colors['card_bg'],
            fg=self.colors['secondary']
        )
        desc.pack(anchor='w')
        
        # Input frame
        input_frame = tk.Frame(container, bg=self.colors['card_bg'])
        input_frame.pack(fill='x')
        
        self.output_entry = tk.Entry(
            input_frame,
            font=('Segoe UI', 9),
            relief='solid',
            borderwidth=1,
            highlightthickness=0
        )
        self.output_entry.pack(side='left', fill='x', expand=True, ipady=6)
        
        browse_btn = ttk.Button(
            input_frame,
            text="💾 Save As",
            command=self.browse_output,
            style='Secondary.TButton',
            width=12
        )
        browse_btn.pack(side='left', padx=(10, 0))

    def log_message(self, msg):
        """Log message with color coding"""
        self.log.configure(state="normal")
        
        # Determine tag based on message prefix
        tag = None
        if '[LOG]' in msg or msg.startswith('LOG'):
            tag = 'LOG'
        elif '[OK' in msg or msg.startswith('OK'):
            tag = 'OK'
        elif '[ERR]' in msg or msg.startswith('ERR'):
            tag = 'ERR'
        elif '[WARN]' in msg or msg.startswith('WARN'):
            tag = 'WARN'
        elif '[DEBUG]' in msg or msg.startswith('DEBUG'):
            tag = 'DEBUG'    
        
        if tag:
            self.log.insert(tk.END, msg + "\n", tag)
        else:
            self.log.insert(tk.END, msg + "\n")
        
        self.log.see(tk.END)
        self.log.configure(state="disabled")

    def browse_input(self):
        path = filedialog.askopenfilename(
            title="Select Input Image",
            filetypes=[("GeoTIFF Files", "*.tif *.tiff"), ("All Files", "*.*")]
        )
        if path:
            self.input_entry.delete(0, tk.END)
            self.input_entry.insert(0, path)

    def browse_output(self):
        path = filedialog.asksaveasfilename(
            title="Save Classification Result",
            defaultextension=".tif",
            filetypes=[("GeoTIFF Files", "*.tif"), ("All Files", "*.*")]
        )
        if path:
            self.output_entry.delete(0, tk.END)
            self.output_entry.insert(0, path)

    def start_classification(self):
        threading.Thread(target=self.classify_image, daemon=True).start()

    def classify_image(self):
        import torch
        import numpy as np
        
        input_path = self.input_entry.get()
        output_path = self.output_entry.get()
        device = self.device_var.get()

        if not input_path or not output_path:
            messagebox.showerror("Error", "Please select input and output files.")
            return

        try:
            self.classify_btn.config(state="disabled")
            
            # 1. Verify model file exists
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            self.log_message(f"[LOG] Loading model from: {self.model_path}")
            
            # 2. Check CUDA availability
            if device == 'cuda' and not torch.cuda.is_available():
                self.log_message("[WARN] CUDA not available, using CPU instead")
                device = 'cpu'
                messagebox.showwarning("CUDA Unavailable", 
                    "CUDA is not available on this system. Using CPU instead.\n\n"
                    "For GPU support, ensure you have:\n"
                    "- NVIDIA GPU\n"
                    "- CUDA drivers installed\n"
                    "- PyTorch with CUDA support")

            # 3. Load checkpoint with validation
            checkpoint = torch.load(self.model_path, map_location=device, weights_only=False)
            
            # Validate checkpoint contents
            required_keys = ["model_state_dict", "num_classes", "scaler_mean", "scaler_scale", "idx_to_label"]
            missing_keys = [key for key in required_keys if key not in checkpoint]
            if missing_keys:
                raise ValueError(f"Checkpoint missing required keys: {missing_keys}")
            
            num_classes = checkpoint["num_classes"]
            self.log_message(f"[LOG] Model has {num_classes} classes")

            # 4. Initialize model
            # Recreate model exactly as in notebooktorch.device
            model = SpectralClassifier(
                input_size=21,
                num_classes=checkpoint['num_classes'],
                hidden_sizes=checkpoint['hidden_sizes'],
                dropout_rates=checkpoint['dropout_rates'],
                use_residual=checkpoint['use_residual']
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            model.to(device)
            
            self.log_message(f"[OK ] Model loaded successfully on {device.upper()}")



            # Recreate scaler from saved mean and scale
            scaler = StandardScaler()
            scaler.mean_ = checkpoint['scaler_mean']
            scaler.scale_ = checkpoint['scaler_scale']

            # Recreate label mapping
            idx_to_label = checkpoint['idx_to_label']

            # 6. Read and validate image
            self.log_message("[LOG] Reading image...")
            image_array, profile = read_raster(input_path, self.log_message)
            
            # Validate band count
            num_bands = image_array.shape[0] if len(image_array.shape) == 3 else image_array.shape[2]
            self.log_message(f"[LOG] Image has {num_bands} bands")
            
            if num_bands < 14:
                raise ValueError(
                    f"Image must have at least 14 spectral bands.\n"
                    f"Found: {num_bands} bands\n\n"
                    f"This classifier requires:\n"
                    f"- 14 original spectral bands\n"
                    f"- 7 calculated indices (NDVI, SARVI, etc.)\n"
                    f"- Total: 21 bands for classification"
                )
            
            # 7. Preprocess image
            self.log_message("[LOG] Preprocessing image (calculating indices)...")
            _, image_array = preprocessing(image_array, self.log_message)
            
            processed_bands = image_array.shape[0] if len(image_array.shape) == 3 else image_array.shape[2]
            self.log_message(f"[LOG] After preprocessing: {processed_bands} bands")
            
            if processed_bands < 21:
                raise ValueError(f"Preprocessing failed: expected 21 bands, got {processed_bands}")
            
            # 8. Run classification
            self.log_message(f"[LOG] Running classification on {device.upper()}...")
            self.log_message(f"[LOG] Image size: {image_array.shape}")
            


            # Predict
            classified = predict_image(
                model=model,
                image_array=image_array.astype(np.float32),
                scaler=scaler,
                idx_to_label=idx_to_label,
                device=device,
                chunk_size=500,
                batch_size=10000
            )


            self.log_message(f"[LOG] Classification complete. Output shape: {classified.shape}")

            # 9. Save output
            self.log_message("[LOG] Saving output...")
            write_raster(classified, output_path, reference_image_path=input_path)
            
            # Get output file size
            output_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
            self.log_message(f"[OK ] Output saved ({output_size:.2f} MB)")

            self.log_message("[OK ] Classification complete ✔")
            messagebox.showinfo("Success", 
                f"Classification completed successfully!\n\n"
                f"Output saved to:\n{output_path}\n\n"
                f"File size: {output_size:.2f} MB")

        except FileNotFoundError as e:
            self.log_message(f"[ERR] File not found: {str(e)}")
            messagebox.showerror("File Not Found", 
                f"A required file was not found:\n\n{str(e)}\n\n"
                f"Please ensure all files are in the correct location.")
        
        except ValueError as e:
            self.log_message(f"[ERR] Validation error: {str(e)}")
            messagebox.showerror("Validation Error", str(e))
        
        except RuntimeError as e:
            error_msg = str(e)
            self.log_message(f"[ERR] Runtime error: {error_msg}")
            
            # Provide specific guidance for common RuntimeErrors
            if "CUDA" in error_msg:
                messagebox.showerror("CUDA Error", 
                    f"CUDA error occurred:\n\n{error_msg}\n\n"
                    f"Try using CPU mode instead.")
            elif "size mismatch" in error_msg:
                messagebox.showerror("Model Error", 
                    f"Model architecture mismatch:\n\n{error_msg}\n\n"
                    f"The saved model may be incompatible with this version.")
            else:
                messagebox.showerror("Runtime Error", error_msg)
        
        except MemoryError:
            self.log_message("[ERR] Out of memory!")
            messagebox.showerror("Memory Error", 
                "Not enough memory to process this image.\n\n"
                "Try:\n"
                "- Closing other applications\n"
                "- Using a smaller image\n"
                "- Processing on a machine with more RAM")
        
        except Exception as e:
            self.log_message(f"[ERR] Unexpected error: {str(e)}")
            self.log_message(f"[ERR] Error type: {type(e).__name__}")
            
            # Log full traceback to help debug
            import traceback
            tb = traceback.format_exc()
            self.log_message(f"[ERR] Traceback:\n{tb}")
            
            messagebox.showerror("Error", 
                f"An unexpected error occurred:\n\n{str(e)}\n\n"
                f"Error type: {type(e).__name__}\n\n"
                f"Check the Processing Log for details.")

        finally:
            self.classify_btn.config(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    app = SpectralClassifierApp(root)
    root.mainloop()