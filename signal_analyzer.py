import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
import pandas as pd

# ==========================================
# 1. PHYSICS ENGINE: CAN SIGNAL GENERATION
# ==========================================
def generate_can_signal(
    fs=100e6,           # Base sampling rate (100 MHz for "Ground Truth")
    duration=2e-6,      # Duration of 1 bit (2us = 500kbps)
    v_diff=2.0,         # Differential voltage (Dominant)
    rise_time=100e-9,   # Rise time (10% to 90%)
    ring_freq=10e6,     # Ringing frequency (e.g., 10 MHz)
    ring_amp=0.05,      # Amplitude of ringing
    noise_std=0.015,    # Thermal/EMI noise
    seed=None
):
    """
    Synthesizes a realistic CAN dominant bit with physical imperfections.
    """
    if seed: np.random.seed(seed)
    
    t = np.arange(0, duration, 1/fs)
    
    # A. Base Trapezoidal Pulse (Sigmoid approximation for natural rise)
    center = duration / 4
    k = 2.0 / rise_time  # Steepness factor derived from rise time
    pulse = v_diff / (1 + np.exp(-k * (t - center)))
    
    # B. Ringing Artifact (Damped Sine Wave at the edge)
    # Ringing only happens *after* the switch turns on
    decay = 1e6 * 2 # Decay factor
    ringing = ring_amp * np.sin(2 * np.pi * ring_freq * (t - center)) * np.exp(-decay * (t - center))
    ringing[t < center] = 0 # No ringing before edge
    
    # C. Noise Injection
    noise = np.random.normal(0, noise_std, len(t))
    
    # Combine
    signal_out = pulse + ringing + noise
    return t, signal_out

# ==========================================
# 2. VIRTUAL ECU DEFINITIONS
# ==========================================
# We define 5 ECUs with distinct "Hardware Fingerprints" (Manufacturing Variations)
virtual_ecus = [
    # Ref ECU (Standard)
    {'id': 'ECU_A', 'v': 2.00, 'rise': 100e-9, 'ring_f': 10e6, 'ring_a': 0.05}, 
    # ECU B: Fast rise time, higher voltage (Strong driver)
    {'id': 'ECU_B', 'v': 2.05, 'rise': 80e-9,  'ring_f': 12e6, 'ring_a': 0.08},
    # ECU C: Slow rise time (Aging capacitor?)
    {'id': 'ECU_C', 'v': 1.95, 'rise': 150e-9, 'ring_f': 8e6,  'ring_a': 0.02},
    # ECU D: Heavy ringing (Impedance mismatch)
    {'id': 'ECU_D', 'v': 2.02, 'rise': 110e-9, 'ring_f': 15e6, 'ring_a': 0.15},
    # ECU E: Noisy regulator
    {'id': 'ECU_E', 'v': 1.98, 'rise': 95e-9,  'ring_f': 9e6,  'ring_a': 0.04},
]

# ==========================================
# 3. EXPERIMENT FUNCTIONS
# ==========================================

def degrade_signal(signal_in, original_fs, target_fs, bit_depth, v_range=3.3):
    """
    Simulates low-cost hardware by Downsampling and Quantizing.
    """
    # 1. Downsampling (Decimation)
    step = int(original_fs / target_fs)
    if step < 1: step = 1
    sig_ds = signal_in[::step]
    
    # 2. Quantization (ADC Resolution)
    # Map voltage (0 to v_range) to integer bins (0 to 2^bits - 1)
    levels = 2 ** bit_depth
    sig_quant = np.round((sig_ds / v_range) * levels)
    sig_quant = np.clip(sig_quant, 0, levels - 1)
    
    # Convert back to voltage for feature extraction (simulating the MCU reading voltage)
    sig_reconstructed = (sig_quant / levels) * v_range
    return sig_reconstructed

def extract_features(sig):
    """
    Extracts simple statistical features suitable for a lightweight MCU.
    """
    return [
        np.mean(sig),       # Average Voltage
        np.std(sig),        # Noise/Ringing Level
        np.max(sig),        # Peak Voltage (Overshoot)
        stats.skew(sig),    # Waveform asymmetry
        stats.kurtosis(sig) # Tail heaviness
    ]

def apply_lowpass_filter(sig, fs, cutoff=20e6, order=5):
    """
    Applies a Butterworth low-pass filter to remove high-frequency noise.
    """
    # Only meaningful if fs/2 > cutoff. If fs <= 2 * cutoff, the signal is already limited.
    nyquist = 0.5 * fs
    if cutoff >= nyquist:
        return sig
    
    normal_cutoff = cutoff / nyquist
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    filtered_sig = signal.filtfilt(b, a, sig)
    return filtered_sig

# ==========================================
# 4. MAIN EXPERIMENT LOOP
# ==========================================

# Parameters to Sweep (The "Pareto Frontier")
sampling_rates = [50e6, 20e6, 10e6, 5e6, 2e6, 1e6] # 50 MS/s down to 1 MS/s
bit_depths     = [16, 12, 10, 8, 6]               # 16-bit (Lab) to 6-bit (Toy)
samples_per_ecu = 1000                             # Dataset size

results = []

print(f"Starting Simulation with {len(virtual_ecus)} ECUs...")
print(f"Generating {samples_per_ecu * len(virtual_ecus)} total base signals...")

# A. Generate Ground Truth Data (High Res)
raw_data = []
labels = []
for ecu in virtual_ecus:
    for i in range(samples_per_ecu):
        _, sig = generate_can_signal(
            v_diff=ecu['v'], 
            rise_time=ecu['rise'], 
            ring_freq=ecu['ring_f'], 
            ring_amp=ecu['ring_a'],
            seed=i # Deterministic noise for reproducibility
        )
        raw_data.append(sig)
        labels.append(ecu['id'])

print("Starting Hardware Degradation Loop...")

# B. Nested Loop: Iterate over Hardware Constraints
for fs in sampling_rates:
    for bits in bit_depths:
        X_features = []
        
        # Process every signal in the dataset with current hardware settings
        for sig in raw_data:
            # Degrade
            sig_degraded = degrade_signal(sig, 100e6, fs, bits)
            
            # 3. Apply Low-Pass Filter (Noise Sensitivity Hypothesis)
            # If fs > 20 MS/s, we apply a software LPF to see if removing noise improves accuracy
            # to the level of the "downsampled" 20 MS/s signal.
            if fs > 20e6:
                sig_degraded = apply_lowpass_filter(sig_degraded, fs, cutoff=15e6) # Strict 15MHz filter

            # Extract Features
            feats = extract_features(sig_degraded)
            X_features.append(feats)
        
        # Robust Cross-Validation
        X_features = np.array(X_features)
        y_labels = np.array(labels)
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        
        # This runs 5 training/testing cycles, using a distinct 20% validation set each time
        scores = cross_val_score(clf, X_features, y_labels, cv=skf, scoring='accuracy')
        
        avg_acc = scores.mean()
        std_acc = scores.std()
        
        results.append({
            'Sampling_Rate_MHz': int(fs/1e6),
            'Bit_Depth': bits,
            'Accuracy': avg_acc,
            'StdDev': std_acc
        })
        print(f"-> Tested {int(fs/1e6)} MS/s @ {bits}-bit: Avg Acc = {avg_acc*100:.2f}% (+/- {std_acc*100:.2f}%)")

# ==========================================
# 5. VISUALIZATION (THE PAPER FIGURE)
# ==========================================

# Pivot data for Heatmap
df = pd.DataFrame(results)
heatmap_data = df.pivot(index='Sampling_Rate_MHz', columns='Bit_Depth', values='Accuracy')
heatmap_data = heatmap_data.sort_index(ascending=False) # High sampling rate on top

plt.figure(figsize=(10, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".1%", cmap="RdYlGn", vmin=0.8, vmax=1.0)
plt.title('Fingerprinting Accuracy vs. Hardware Cost')
plt.ylabel('Sampling Rate (MS/s)')
plt.xlabel('ADC Resolution (Bits)')
plt.tight_layout()
plt.savefig("heatmap.png")

# Optional: Show what the signals look like at low quality
t, original = generate_can_signal()
degraded = degrade_signal(original, 100e6, 2e6, 8) # 2 MS/s, 8-bit
t_deg = np.linspace(0, 2e-6, len(degraded))

plt.figure(figsize=(10, 4))
plt.plot(t*1e6, original, label="Original (100 MS/s, 64-bit)", alpha=0.7)
plt.step(t_deg*1e6, degraded, label="Cheap Hardware (2 MS/s, 8-bit)", where='mid', linewidth=2)
plt.title("Visualizing Signal Degradation")
plt.xlabel("Time (us)")
plt.ylabel("Voltage (V)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("signal_degradation.png")