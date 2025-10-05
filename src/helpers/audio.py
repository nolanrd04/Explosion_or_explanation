import numpy as np
import torch
from typing import Tuple
import librosa

# MoviePy-based audio extraction
from moviepy.editor import VideoFileClip

def extract_audio_array(path: str, sr: int = 16000) -> np.ndarray:
    """Return mono audio as float32 numpy array at target sr using MoviePy."""
    try:
        clip = VideoFileClip(path)
        duration = clip.duration
        
        # MoviePy returns audio at its native sampling rate; resample with librosa
        try:
            audioclip = clip.audio
            if audioclip is None:
                print(f"Warning: No audio found in {path} Using silence instead.")
                return np.zeros(int(duration * sr), dtype=np.float32)
                
            # Get native audio parameters
            native_sr = audioclip.fps
            n_samples = int(duration * native_sr)
            
            # Get full audio array at once since chunking isn't supported in this version
            audio = audioclip.to_soundarray(fps=native_sr)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            
            # Resample if needed
            if native_sr != sr:
                audio = librosa.resample(audio, orig_sr=native_sr, target_sr=sr)            
                return audio.astype(np.float32)
            
        except (TypeError, ValueError, AttributeError) as e:
            print(f"Warning: Error processing audio in {path}: {str(e)}, using silence")
            return np.zeros(int(duration * sr), dtype=np.float32)
        finally:
            clip.close()
    except Exception as e:
        print(f"Error processing video {path}: {str(e)}")
        # Return 1 second of silence as fallback
        return np.zeros(sr, dtype=np.float32)

def log_mel_spectrogram(audio: np.ndarray, sr: int = 16000, n_mels: int = 64,
                        win_length: float = 0.025, hop_length: float = 0.010) -> torch.Tensor:
    """Compute log-mel spectrogram [1, Mels, T]."""
    n_fft = int(sr * win_length)
    hop = int(sr * hop_length)
    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, power=2.0)
    logS = librosa.power_to_db(S + 1e-10)
    logS = torch.from_numpy(logS).unsqueeze(0).float()   # [1,M,T]
    return logS
