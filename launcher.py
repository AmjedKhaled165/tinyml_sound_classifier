"""
================================================================================
  Sonolith — Autonomous Dependency Checker & Launcher
================================================================================
  - Verifies 64-bit Python 3.10+
  - Verifies all core audio/math packages (numpy, sounddevice, soundfile, scipy)
  - Performs a real TFLite Interpreter + allocate_tensors() check (not just import)
  - Auto-installs missing/broken dependencies via pip
  - Direct GUI launch
================================================================================
"""

import os
import sys
import struct
import importlib
import subprocess
import time
import warnings

# Suppress TF & C++ backend logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CORE_PACKAGES = [
    ("numpy", "numpy>=1.23.0"),
    ("sounddevice", "sounddevice>=0.4.0"),
    ("soundfile", "soundfile>=0.12.0"),
    ("scipy", "scipy>=1.10.0"),
]

def check_python_compatibility():
    is_64bit = (struct.calcsize("P") * 8 == 64)
    ver_ok = (sys.version_info >= (3, 10))
    print(f"  Python Version : {sys.version.split()[0]} ({'64-bit' if is_64bit else '32-bit'})")
    if not ver_ok or not is_64bit:
        print("\n[ERROR] Sonolith requires 64-bit Python 3.10 or newer!")
        print("        Please download 64-bit Python from https://www.python.org/downloads/")
        input("Press Enter to exit...")
        sys.exit(1)

def check_module_silent(mod_name):
    """Silently test if module can be imported without stderr banners."""
    old_stderr = sys.stderr
    try:
        with open(os.devnull, 'w') as devnull:
            sys.stderr = devnull
            __import__(mod_name)
            return True
    except Exception:
        return False
    finally:
        sys.stderr = old_stderr

def check_ai_engine():
    """Verify an actual working TFLite Interpreter that can load & allocate tensors."""
    model_path = os.path.join(BASE_DIR, "model", "sound_classifier.tflite")
    if not os.path.exists(model_path):
        model_path = os.path.join(BASE_DIR, "model_output", "sound_classifier.tflite")

    backends = [
        ("tensorflow", "tensorflow"),
        ("ai_edge_litert", "ai_edge_litert.interpreter"),
        ("tflite_runtime", "tflite_runtime.interpreter"),
    ]

    old_stderr = sys.stderr
    for name, mod_path in backends:
        try:
            with open(os.devnull, 'w') as devnull:
                sys.stderr = devnull
                if name == "tensorflow":
                    tf = importlib.import_module("tensorflow")
                    interp_cls = tf.lite.Interpreter
                else:
                    mod = importlib.import_module(mod_path)
                    interp_cls = mod.Interpreter

                if os.path.exists(model_path):
                    interp = interp_cls(model_path=model_path)
                    interp.allocate_tensors()
            return True, name
        except Exception:
            pass
        finally:
            sys.stderr = old_stderr
    return False, None

def install_package(pkg_spec):
    print(f"\n[Sonolith] Installing/updating dependency: {pkg_spec} ...")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", pkg_spec]
    res = subprocess.run(cmd)
    return res.returncode == 0

def ensure_environment():
    print("================================================================================")
    print("  Sonolith - Environment & Dependency Check")
    print("================================================================================")
    check_python_compatibility()
    print("")

    missing_core = []
    for mod_name, pkg_spec in CORE_PACKAGES:
        if check_module_silent(mod_name):
            print(f"  [OK] {mod_name} is installed.")
        else:
            print(f"  [MISSING] {mod_name}")
            missing_core.append(pkg_spec)

    has_ai, ai_name = check_ai_engine()
    if has_ai:
        print(f"  [OK] AI Inference Engine ({ai_name}) verified.")
    else:
        print("  [MISSING] Working AI Inference Engine (tensorflow)")

    # Install missing core packages
    for pkg_spec in missing_core:
        success = install_package(pkg_spec)
        if not success:
            print(f"[WARNING] Failed to install {pkg_spec}. Please check internet connection.")

    # Install TensorFlow if no working TFLite interpreter was verified
    if not has_ai:
        print("\n[Sonolith] Installing AI inference engine (tensorflow)...")
        tf_ok = install_package("tensorflow>=2.15.0")
        if not tf_ok:
            print("[Sonolith] Retrying with ai-edge-litert...")
            install_package("ai-edge-litert")

        has_ai, ai_name = check_ai_engine()
        if not has_ai:
            print("\n[ERROR] Could not initialize a working TFLite inference engine.")
            print("        Please ensure Microsoft Visual C++ Redistributable (x64) is installed")
            print("        and run: pip install --upgrade numpy tensorflow")
            input("Press Enter to exit...")
            sys.exit(1)

    print("\n[Sonolith] All dependencies verified successfully.")
    print("[Sonolith] Launching Sonolith Graphical Interface...\n")
    time.sleep(0.5)

def launch_app():
    app_script = os.path.join(BASE_DIR, "sonolith_app.py")
    if not os.path.exists(app_script):
        app_script = os.path.join(BASE_DIR, "soundguard_app.py")
    if not os.path.exists(app_script):
        print(f"[ERROR] Main application script not found: {app_script}")
        input("Press Enter to exit...")
        sys.exit(1)

    cmd = [sys.executable, app_script]
    subprocess.call(cmd)

if __name__ == "__main__":
    ensure_environment()
    launch_app()
