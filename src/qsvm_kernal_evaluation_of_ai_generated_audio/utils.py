import librosa
import polars as pl
import numpy as np
import pyloudnorm as pyln



class Signal:

    def __init__(self, file_paths, target_sr=44100, to_mono=True):
        self.file_name = None
        self.sample_rate = None
        self.duration_sec = None
        self.df  = None
        self.T   = None
        self.F   = None
        self.N   = None

        self.ingest_audio(file_paths, target_sr, to_mono)

    def ingest_audio(self, file_paths, target_sr=44100, to_mono=True):
        if file_paths is None or len(file_paths) == 0:
            raise Exception("No audio files were provided.")

        data_buffer = []

        for file_path in file_paths:
            try:
                # 1. Decode and Resample (x(t))
                x_t, sr = librosa.load(file_path, sr=target_sr, mono=True)

                self.sample_rate = sr
                self.file_name = file_path
                self.duration_sec = len(x_t) / sr

                # 2. Append to buffer
                data_buffer.append({
                    "x_t": x_t.tolist(),
                })

            except Exception as e:
                print(f"Failed to ingest {file_path}: {e}")

        # Return None if no files were successfully processed
        if len(data_buffer) == 0:
            raise Exception("No audio files were successfully ingested.")

        # 3. Create Polars DataFrame
        self.df = pl.DataFrame(data_buffer, schema={
            "x_t": pl.List(pl.Float32),
        })


def apply_normalization(df: pl.DataFrame, target_lufs=-14.0):
    """
    Applies DC offset removal and LUFS normalization to a Polars DataFrame.

    Args:
        df (pl.DataFrame): Input DataFrame containing 'x_t' and 'sample_rate'.
        target_lufs (float): Target integrated loudness (default -14.0 LUFS).

    Returns:
        pl.DataFrame: New DataFrame with processed audio in 'x_t_norm'.
    """

    if (df is None):
        return None

    processed_waveforms = []

    # We iterate using Python lists for flexibility with 3rd party DSP libs
    for x_t, sr in zip(df["x_t"], df["sample_rate"]):

        # Convert Polars list to Numpy array if needed
        audio_data = np.array(x_t)

        # --- A. DC Offset Removal ---
        # Formula: x(t) = x(t) - mean(x(t))
        # This centers the waveform at 0 amplitude, removing low-freq drift.
        audio_data = audio_data - np.mean(audio_data)

        # --- B. LUFS Normalization ---
        try:
            # 1. Create Meter
            meter = pyln.Meter(sr)  # create BS.1770 meter

            # 2. Measure current Loudness
            current_lufs = meter.integrated_loudness(audio_data)

            # 3. Calculate Gain needed
            if not np.isinf(current_lufs):
                gain_db = target_lufs - current_lufs

                gain_linear = 10 ** (gain_db / 20.0)

                audio_data = audio_data * gain_linear

        except Exception as e:
            print(f"LUFS Warning: {e} (keeping original volume)")

        processed_waveforms.append(audio_data)

    df.drop("x_t")

    # Add the normalized column to the DataFrame
    return df.with_columns(
        pl.Series("x_t_norm", processed_waveforms).cast(pl.List(pl.Float32))
    )


def phase_feature_extraction(df):
    '''
    Applies a phase feature extraction to a Polars DataFrame. Storing both real and imaginary parts.
    :param df: Polars DataFrame with normalized audio data
    :return: Polars DataFrame with phase features
    '''

    if df is None:
        return None

    temp = []

    # Process each row individually
    for row in df.iter_rows(named=True):

        x_t_norm = np.array(row["x_t_norm"], dtype=np.float32)


        stft_complex = librosa.stft(x_t_norm, hop_length=441, win_length=2048)


        magnitude, phase_complex = librosa.magphase(stft_complex)


        phase_angle = np.angle(stft_complex)

        # CORRECTED: Real = cos(θ), Imaginary = sin(θ)
        real_comp = np.cos(phase_angle)  # Real part of e^(jθ)
        imag_comp = np.sin(phase_angle)  # Imaginary part of e^(jθ)

        temp.append({
            "filename": row["filename"],
            "sample_rate": row["sample_rate"],
            "duration_sec": row["duration_sec"],
            "magnitude": magnitude.flatten().tolist(),
            "phase_angle": phase_angle.flatten().tolist(),
            "phase_real": real_comp.flatten().tolist(),
            "phase_imag": imag_comp.flatten().tolist(),
        })

        df_new = pl.DataFrame(temp, schema={
            "filename": pl.Utf8,
            "sample_rate": pl.UInt32,
            "duration_sec": pl.Float64,
            "magnitude": pl.List(pl.Float32),
            "phase_angle": pl.List(pl.Float32),
            "phase_real": pl.List(pl.Float32),
            "phase_imag": pl.List(pl.Float32),
        })

        T = df[0, "sample_rate"] * df[0, "duration_sec"]
        F = 2048 / 2 + 1
        N = T * F

        unit_phasor = []

        for row in df.iter_rows(named=True):
            unit_phasor.append(row["phase_real"] + 1j * row["phase_imag"])


    return df_new

def reshape_signal(df):

    if df is None:
        return None








if __name__ == "__main__":
    filepaths = ["/Users/daksh/Downloads/ReelAudio-34612.mp3"]

    raw_audio = ingest_audio(filepaths, target_sr=44100, to_mono=True)
    print("Raw Audio:")
    print(raw_audio)

    normalized_audio = apply_normalization(raw_audio, target_lufs=-14.0)
    print("\nNormalized Audio:")
    print(normalized_audio)

    features = phase_feature_extraction(normalized_audio)
    print("\nExtracted Features:")
    print(features)

    # Display feature shapes
    for i in range(len(features["phase_angle"])):
        print(f"\nAudio file {i}:")
        print(f"  Magnitude shape: {len(features['magnitude'][i])}")
        print(f"  Phase angle shape: {len(features['phase_angle'][i])}")
        print(f"  Phase real shape: {len(features['phase_real'][i])}")
        print(f"  Phase imag shape: {len(features['phase_imag'][i])}")
