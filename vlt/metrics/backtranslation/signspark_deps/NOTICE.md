# SignSparK BT (bundled, inference only)

This directory contains a modified subset of the inference code of **SignSparK BackTranslation**,
<https://github.com/JianHe0628/SignSparK_BT> at commit `8dd7cdf`:

    Copyright 2026 Low Jian He

It is licensed under the **Apache License 2.0** (text in
[LICENSES/Apache-2.0.txt](../../../../LICENSES/Apache-2.0.txt)). VLT's PolyForm Noncommercial
1.0.0 licence does **not** apply to the files in this directory.

SignSparK BT derives from earlier open-source code, credited in the files themselves:

- Sign Language Transformers (Camgoz et al.), Apache-2.0;
- JoeyNMT (Kreutzer et al., <https://github.com/joeynmt/joeynmt>), Apache-2.0;
- OpenNMT-py (<https://github.com/OpenNMT/OpenNMT-py>), MIT.

## Changes made for VLT

Only what translating needs is kept: training, data loading, CTC gloss recognition and scoring
were removed (VLT scores with `vlt.metrics.translation`). Files were modified by removing unused
code; the few additions are marked `VLT:`, and every modified file starts with a "Modified for
VLT" note:

- modified: `__init__.py`, `helpers.py`, `inference.py`, `data/__init__.py`,
  `data/vocabulary.py`, `model/__init__.py`, `model/model.py`;
- new: `data/text.py`, which holds three definitions copied from the removed
  `data/lmdb_dataset.py` (its jieba install hint now names VLT's `production-eval` extra);
- unchanged: `version.py`, `model/decoders.py`, `model/embeddings.py`, `model/encoders.py`,
  `model/initialization.py`, `model/search.py`, `model/transformer_layers.py`.

The full project (training, data pipeline, model downloads) is upstream.
