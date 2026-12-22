# Third-party components

SplitAnything's own code is under the MIT license. Model weights are **not** included in this repository or
in the installer; the app downloads them from their authors' own pages on first use.

| Component | Source | License |
| --- | --- | --- |
| ACappellaSet part models (13 files) | [Hugging Face](https://huggingface.co/AcappellaSet/ACappellaSet-Models) | **CC BY-NC 4.0, no commercial use** |
| BS-Roformer ep 317 (viperx) | [TRvlvr/model_repo](https://github.com/TRvlvr/model_repo/releases) | No explicit license stated for the weights |
| Mel-Band Roformer (Kimberley Jensen) | [Hugging Face](https://huggingface.co/KimberleyJSN/melbandroformer) | See the source page |
| BS/Mel-Band Roformer architecture code | [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) | MIT |
| HTDemucs architecture code | [facebookresearch/demucs](https://github.com/facebookresearch/demucs), [pting126/ACappellaSet](https://github.com/pting126/ACappellaSet) | MIT |

`splitanything/verifier.json` was trained on scenes made from the Choral Singing Dataset:
H. Cuesta, E. Gómez, A. Martorell, F. Loáiciga, "Analysis of Intonation in Unison Choir Singing",
ICMPC 2018, [Zenodo 2649950](https://zenodo.org/records/2649950), CC BY 4.0. The recordings were mixed and
pitch-shifted; this repository contains no audio.

License texts for the architecture code are in `splitanything/nets/licenses`.
Setup installs PyTorch, NumPy, SciPy, soundfile (LGPL libsndfile), PyAV (FFmpeg), lameenc (LGPL LAME),
FastAPI and pywebview from PyPI and pytorch.org under their own licenses.
