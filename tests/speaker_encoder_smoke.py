import sys
from pathlib import Path
import numpy as np

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from speaker_encoder.voice_encoder import SpeakerEncoder
from speaker_encoder.audio import preprocess_wav


def main():
    checkpoint = PROJECT_ROOT / "speaker_encoder" / "ckpt" / "pretrained_bak_5805000.pt"

    print("=" * 60)
    print("Loading Speaker Encoder")
    print("=" * 60)

    encoder = SpeakerEncoder(
        weights_fpath=checkpoint,
        device="cpu",
        verbose=True,
    )

    print("\n✓ Model loaded successfully")

    # ------------------------------------------------------------------
    # Replace this with any speech recording (2-10 seconds is enough)
    # ------------------------------------------------------------------
    audio_path = PROJECT_ROOT / "tests" / "test.wav"

    if not audio_path.exists():
        print(f"\nPlace a speech file here:\n{audio_path}")
        return

    print(f"\nLoading audio:\n{audio_path}")

    wav = preprocess_wav(audio_path)

    print(f"Waveform shape : {wav.shape}")
    print(f"Waveform dtype : {wav.dtype}")

    embedding = encoder.embed_utterance(wav)

    print("\nEmbedding Statistics")
    print("--------------------")
    print("Shape :", embedding.shape)
    print("dtype :", embedding.dtype)
    print("L2 Norm :", np.linalg.norm(embedding))
    print("Min :", embedding.min())
    print("Max :", embedding.max())

    assert embedding.shape == (256,), \
        f"Expected (256,), got {embedding.shape}"

    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-3), \
        "Embedding is not L2-normalized."

    print("\n✅ Speaker encoder smoke test PASSED.")


if __name__ == "__main__":
    main()