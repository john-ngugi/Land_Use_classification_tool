# build_exe_optimized.py - Optimized PyInstaller build script (excludes TensorFlow)
import os
import sys
import subprocess
import shutil

def clean_build():
    """Remove old build artifacts"""
    print("🧹 Cleaning old build files...")
    dirs_to_remove = ['build', 'dist', '__pycache__']
    files_to_remove = ['SpectralClassifier.spec']
    
    for d in dirs_to_remove:
        if os.path.exists(d):
            shutil.rmtree(d)
            print(f"   Removed {d}/")
    
    for f in files_to_remove:
        if os.path.exists(f):
            os.remove(f)
            print(f"   Removed {f}")

def check_dependencies():
    """Verify all required packages are installed"""
    print("\n📦 Checking dependencies...")
    
    required = {
        'rasterio': 'rasterio',
        'torch': 'torch', 
        'sklearn': 'scikit-learn',
        'numpy': 'numpy',
        'tkinter': 'tkinter (built-in)'
    }
    
    missing = []
    for module, package in required.items():
        try:
            if module == 'tkinter':
                import tkinter
            else:
                __import__(module)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} - MISSING!")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Install with: pip install " + " ".join([p for p in missing if p != 'tkinter (built-in)']))
        sys.exit(1)

def install_pyinstaller():
    """Install PyInstaller if needed"""
    try:
        import PyInstaller
        print("\n✅ PyInstaller is installed")
    except ImportError:
        print("\n📥 Installing PyInstaller...")
        subprocess.run([sys.executable, "-m", "pip", "install", "pyinstaller"], check=True)
        print("✅ PyInstaller installed")

def check_for_bloat():
    """Check for packages that will bloat the executable"""
    print("\n🔍 Checking for bloat packages...")
    
    bloat_packages = {
        'tensorflow': 'TensorFlow (~500MB)',
        'keras': 'Keras',
        'matplotlib': 'Matplotlib',
        'pandas': 'Pandas',
        'IPython': 'IPython',
        'jupyter': 'Jupyter',
        'notebook': 'Notebook',
        'sphinx': 'Sphinx'
    }
    
    found_bloat = []
    for module, name in bloat_packages.items():
        try:
            __import__(module)
            found_bloat.append(name)
            print(f"   ⚠️  {name} is installed (will be excluded)")
        except ImportError:
            pass
    
    if found_bloat:
        print(f"\n💡 Found {len(found_bloat)} unnecessary package(s) in your venv")
        print("   These will be EXCLUDED from the build to reduce size")
    
    return found_bloat

def build_executable():
    """Build the executable using PyInstaller"""
    print("\n🔨 Building executable with PyInstaller...")
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "spectral_classifier.pth")
    app_path = os.path.join(script_dir, "app.py")
    icon_path = os.path.join(script_dir, "app.ico")
    ksa_ico_path = os.path.join(script_dir, "KSA.ico")
    ksa_png_path = os.path.join(script_dir, "KSA.png")
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"⚠️  Warning: spectral_classifier.pth not found!")
        print(f"   Looking in: {model_path}")
        print(f"   Current directory: {os.getcwd()}")
    else:
        print(f"✅ Found model file: {model_path}")
    
    # Check if app.py exists
    if not os.path.exists(app_path):
        print(f"❌ Error: app.py not found at {app_path}")
        return False
    
    # Check for icon files
    if os.path.exists(ksa_ico_path):
        print(f"✅ Found KSA.ico")
    else:
        print(f"⚠️  Warning: KSA.ico not found at {ksa_ico_path}")
    
    if os.path.exists(ksa_png_path):
        print(f"✅ Found KSA.png")
    else:
        print(f"⚠️  Warning: KSA.png not found at {ksa_png_path}")
    
    # Build the add-data arguments with proper paths
    add_data_args = [
        f"--add-data={model_path};.",
    ]
    
    # Add icon files if they exist
    if os.path.exists(ksa_ico_path):
        add_data_args.append(f"--add-data={ksa_ico_path};.")
    if os.path.exists(ksa_png_path):
        add_data_args.append(f"--add-data={ksa_png_path};.")
    
    # Packages to EXCLUDE (reduces executable size significantly)
    exclude_packages = [
        # Machine Learning frameworks (not needed - you only use PyTorch)
        'tensorflow',
        'tensorflow_core',
        'tensorflow.python',
        'tensorboard',
        'keras',
        'theano',
        
        # Data science (not needed for your app)
        'matplotlib',
        'pandas',
        'seaborn',
        'plotly',
        'bokeh',
        
        # Development/Testing (not needed in production)
        'IPython',
        'jupyter',
        'notebook',

        
        # Documentation
        'sphinx',
        'docutils',
        
        # Other large packages
        'PIL.ImageQt',  # Qt bindings for PIL
        'PyQt4',
        'PyQt5',
        'PySide2',
        'wx',
        
        # Unused parts of scipy (if present)
        'scipy.spatial.cKDTree',
    ]
    
    exclude_args = [f"--exclude-module={pkg}" for pkg in exclude_packages]
    
    # PyInstaller command
    cmd = [
        "pyinstaller",
        "--name=SpectralClassifier",
        "--onefile",                    # Create single executable
        "--windowed",                   # No console window (GUI only)
        "--clean",                      # Clean PyInstaller cache
        "--noconfirm",                  # Replace output directory without asking
        
        # Add icon if it exists
        *(["--icon=" + icon_path] if os.path.exists(icon_path) else []),
        
        # Add the data files (model and icons)
        *add_data_args,
        
        # EXCLUDE unnecessary packages to reduce size
        *exclude_args,
        
        # Python standard library modules (often missed by PyInstaller)
        "--hidden-import=unittest",
        "--hidden-import=unittest.mock",
        "--hidden-import=collections.abc",
        "--hidden-import=copy",
        "--hidden-import=pickle",
        
        # PyTorch hidden imports (critical for quantization and FX modules)
        "--hidden-import=torch.fx",
        "--hidden-import=torch.quantization",
        "--hidden-import=torch.ao.quantization",
        
        # Hidden imports - let rasterio bring its own GDAL dependencies
        "--hidden-import=rasterio",
        "--hidden-import=rasterio._shim",
        "--hidden-import=rasterio.control",
        "--hidden-import=rasterio.crs",
        "--hidden-import=rasterio._features",
        "--hidden-import=rasterio.sample",
        "--hidden-import=rasterio.vrt",
        "--hidden-import=rasterio.warp",
        "--hidden-import=rasterio.transform",
        "--hidden-import=rasterio.windows",
        "--hidden-import=rasterio._err",
        "--hidden-import=rasterio.enums",
        
        # Sklearn hidden imports
        "--hidden-import=sklearn.utils._weight_vector",
        "--hidden-import=sklearn.neighbors._partition_nodes",
        "--hidden-import=sklearn.tree",
        "--hidden-import=sklearn.tree._utils",
        
        # NumPy hidden imports
        "--hidden-import=numpy.core._methods",
        "--hidden-import=numpy.lib.format",
        
        # Let rasterio handle its own dependencies automatically
        "--collect-submodules=rasterio",
        
        # Main application file
        app_path
    ]
    
    print(f"\n📝 Running PyInstaller...")
    print(f"   Script directory: {script_dir}")
    print(f"   Model file: {model_path}")
    print(f"   Icon files: {ksa_ico_path}, {ksa_png_path}")
    print(f"   Excluding {len(exclude_packages)} unnecessary packages")
    print(f"   App file: {app_path}\n")
    
    # Run PyInstaller
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("\n✅ Build successful!")
        return True
    else:
        print("\n❌ Build failed!")
        return False

def create_distribution():
    """Create distribution package"""
    print("\n📦 Creating distribution package...")
    
    # Create distribution folder
    dist_folder = "SpectralClassifier_Distribution"
    if os.path.exists(dist_folder):
        shutil.rmtree(dist_folder)
    os.makedirs(dist_folder)
    
    # Copy executable
    exe_path = "dist/SpectralClassifier.exe"
    if os.path.exists(exe_path):
        shutil.copy(exe_path, dist_folder)
        print(f"   ✅ Copied executable")
    else:
        print(f"   ❌ Executable not found at {exe_path}")
        return False
    
    # Create README
    readme = """
╔═══════════════════════════════════════════════════════════════╗
║         SPECTRAL IMAGE CLASSIFIER - USER GUIDE                ║
╔═══════════════════════════════════════════════════════════════╝

📋 SYSTEM REQUIREMENTS:
   • Windows 10 or later (64-bit)
   • 4GB RAM minimum (8GB recommended for large images)
   • No Python, conda, or other dependencies needed!

🚀 HOW TO USE:
   1. Double-click SpectralClassifier.exe to launch
   2. Click "Browse" to select your input GeoTIFF image
   3. Click "Save As" to choose output location
   4. Select CPU or CUDA (if you have a compatible GPU)
   5. Click "Start Classification" and wait for processing

📊 INPUT REQUIREMENTS:
   • Format: GeoTIFF (.tif or .tiff)
   • Bands: Must have at least 14 spectral bands
   • The application will calculate 7 additional indices:
     - NDVI, SARVI, EVI, MSAVI, GNDVI, GCI, NPCRI

📁 OUTPUT:
   • Format: GeoTIFF with classified pixels
   • Preserves georeferencing from input image
   • Compressed with LZW for smaller file size

⚙️ PROCESSING SETTINGS:
   • CPU: Works on any machine (slower for large images)
   • CUDA: Requires NVIDIA GPU with CUDA support (faster)

⏱️ PROCESSING TIME:
   • Small images (< 1000x1000): Few seconds
   • Medium images (1000-5000): 1-5 minutes
   • Large images (> 5000x5000): 5-30 minutes

⚠️ TROUBLESHOOTING:
   • If app doesn't start: Try running as Administrator
   • If classification fails: Check that input has correct bands
   • For large images: Ensure sufficient RAM available
   • Processing log shows detailed progress and errors

📝 MODEL INFORMATION:
   • Neural network with 21-band input
   • Trained on spectral classification tasks
   • Model file embedded in executable

💡 TIPS:
   • Monitor the Processing Log for real-time status
   • Use CPU for testing, CUDA for production
   • Ensure write permissions for output directory

📧 SUPPORT:
   For questions or issues, contact: [your-email@example.com]

═══════════════════════════════════════════════════════════════
Version: 1.0.0
Build Date: 2026
═══════════════════════════════════════════════════════════════
"""
    
    with open(os.path.join(dist_folder, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"   ✅ Created README.txt")
    
    # Create quick start guide
    quickstart = """
QUICK START GUIDE
═════════════════

1. RUN THE APPLICATION
   → Double-click SpectralClassifier.exe

2. SELECT INPUT IMAGE
   → Click "Browse" button next to "Input Image"
   → Choose your GeoTIFF file

3. SELECT OUTPUT LOCATION
   → Click "Save As" button next to "Output Image"
   → Choose where to save the result

4. START PROCESSING
   → Click "Start Classification" button
   → Watch the Processing Log for progress

5. DONE!
   → When you see "Classification complete ✔"
   → Your classified image is saved!

That's it! 🎉
"""
    
    with open(os.path.join(dist_folder, "QUICKSTART.txt"), "w", encoding="utf-8") as f:
        f.write(quickstart)
    print(f"   ✅ Created QUICKSTART.txt")
    
    # Get file size
    exe_size = os.path.getsize(os.path.join(dist_folder, "SpectralClassifier.exe"))
    exe_size_mb = exe_size / (1024 * 1024)
    
    print(f"\n📊 Package Information:")
    print(f"   Executable size: {exe_size_mb:.1f} MB")
    print(f"   Location: {dist_folder}/")
    
    # Size comparison
    if exe_size_mb > 500:
        print(f"\n⚠️  WARNING: Executable is very large ({exe_size_mb:.1f} MB)")
        print(f"   This suggests TensorFlow or other bloat was included.")
        print(f"   Expected size: 200-400 MB")
    elif exe_size_mb < 200:
        print(f"\n✅ Executable size is optimal!")
    else:
        print(f"\n✅ Executable size looks good!")
    
    # Create ZIP archive
    print(f"\n📦 Creating ZIP archive...")
    shutil.make_archive("SpectralClassifier_v1.0", "zip", dist_folder)
    zip_size = os.path.getsize("SpectralClassifier_v1.0.zip")
    zip_size_mb = zip_size / (1024 * 1024)
    print(f"   ✅ Created SpectralClassifier_v1.0.zip ({zip_size_mb:.1f} MB)")
    
    return True

def main():
    print("╔═══════════════════════════════════════════════════════════╗")
    print("║  SPECTRAL IMAGE CLASSIFIER - OPTIMIZED BUILD SCRIPT       ║")
    print("╚═══════════════════════════════════════════════════════════╝")
    
    # Clean previous builds
    clean_build()
    
    # Check dependencies
    check_dependencies()
    
    # Check for bloat packages
    check_for_bloat()
    
    # Install PyInstaller
    install_pyinstaller()
    
    # Build executable
    if not build_executable():
        print("\n❌ Build failed. Check errors above.")
        sys.exit(1)
    
    # Create distribution package
    if not create_distribution():
        print("\n⚠️  Distribution package creation had issues.")
    
    print("\n╔═══════════════════════════════════════════════════════════╗")
    print("║                   ✅ BUILD COMPLETE!                       ║")
    print("╚═══════════════════════════════════════════════════════════╝")
    print("\n📦 DISTRIBUTION FILES:")
    print("   1. SpectralClassifier_v1.0.zip")
    print("      → Ready to share with users!")
    print("      → Contains: executable + documentation")
    print("\n   2. SpectralClassifier_Distribution/")
    print("      → Folder with all files")
    print("\n   3. dist/SpectralClassifier.exe")
    print("      → Standalone executable")
    print("\n🧪 TESTING:")
    print("   1. Test locally: cd dist && SpectralClassifier.exe")
    print("   2. Test on clean Windows machine (no Python)")
    print("   3. Try with sample GeoTIFF images")
    print("\n📤 DEPLOYMENT:")
    print("   → Share SpectralClassifier_v1.0.zip with users")
    print("   → Users extract and run .exe - no installation needed!")
    print("\n💡 SIZE OPTIMIZATION:")
    print("   → TensorFlow and other bloat excluded")
    print("   → Expected size: 200-400 MB (vs 800+ MB with TensorFlow)")
    print("   → Only essential packages included")
    
if __name__ == "__main__":
    main()